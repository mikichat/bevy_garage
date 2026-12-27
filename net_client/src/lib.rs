// 오픈월드 멀티플레이 클라이언트: 서버 접속, 내 상태 전송, 다른 플레이어 표시
mod npcs;
mod parked;
mod remote;
mod remote_anim;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_garage_car::{spawn_car, Car, CarRes, CarWheels, Player};
use bevy_garage_net::{
    connection_config, decode, encode, Body, ClientMessage, PlayerId, PlayerState, ServerMessage,
    PROTOCOL_ID, RELIABLE, TICK_HZ, UNRELIABLE,
};
use bevy_garage_world::{
    enter_exit_car_system, FootCharacter, HijackRequest, NpcAuthority, RoadGraph,
    SignalClockOffset, VehicleColor, VehicleKind, VehicleModels, LANE_LENGTH,
};
use bevy_rapier3d::prelude::Velocity;
use renet::RenetClient;
use renet_netcode::{
    generate_random_bytes, ClientAuthentication, NetcodeClientTransport, NetcodeError,
    NetcodeTransportError,
};
use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use remote::RemotePlayer;
use remote::{
    apply_snapshot, despawn_remote, interpolate_remote_players_system, RemotePlayers,
};

/// Spacing between consecutive spawn slots along the lane, in metres.
const SPAWN_SLOT_SPACING: f32 = 7.0;
/// Ignore clock offset changes smaller than this many seconds to avoid jitter.
const CLOCK_JITTER_SECS: f64 = 0.05;
const STATE_SEND_INTERVAL: f32 = 1.0 / TICK_HZ as f32;

/// Joins `connect` at startup when set. Without this plugin, or with
/// `connect: None`, the game starts in single player and connects or leaves later
/// through `NetCommand`.
pub struct NetClientPlugin {
    pub connect: Option<(SocketAddr, String)>,
}

impl Plugin for NetClientPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(NetConfig::default())
            .init_resource::<NetStatus>()
            .init_resource::<NetSession>()
            .init_resource::<NetInbox>()
            .init_resource::<ClockSync>()
            .init_resource::<RemotePlayers>()
            .init_resource::<SignalClockOffset>()
            .init_resource::<NpcAuthority>()
            .init_resource::<npcs::ServerNpcs>()
            .init_resource::<npcs::NpcPuppetSpawner>()
            .init_resource::<parked::ParkedCars>()
            .add_message::<NetCommand>()
            .add_message::<HijackRequest>()
            .add_systems(
                Update,
                (
                    net_command_system,
                    npcs::hijack_npc_system,
                    net_transport_system,
                    parked::reset_parked_system,
                    parked::parked_message_system.after(enter_exit_car_system),
                    net_message_system,
                    parked::spawn_remote_parked_system,
                    parked::sync_local_parked_system,
                    net_send_state_system,
                    interpolate_remote_players_system,
                    remote_anim::link_remote_glb_wheels_system,
                    remote_anim::animate_remote_cars_system,
                    remote_anim::animate_remote_feet_system,
                    npcs::interpolate_server_npcs_system,
                    npcs::expire_server_npcs_system,
                )
                    .chain(),
            )
            .add_systems(Last, net_shutdown_system);
        if let Some((server, name)) = self.connect.clone() {
            app.add_systems(Startup, move |mut commands: MessageWriter<NetCommand>| {
                commands.write(NetCommand::Connect {
                    server,
                    name: name.clone(),
                });
            });
        }
    }
}

/// Asks the client to join or leave a server while the game runs.
#[derive(Message, Clone, Debug)]
pub enum NetCommand {
    Connect { server: SocketAddr, name: String },
    Disconnect,
}

/// Connection state for the menu.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub enum NetStatus {
    /// Single player.
    #[default]
    Offline,
    Connecting,
    /// Welcomed by the server. `players` counts everyone, this player included.
    Connected { players: usize },
    /// The attempt or the connection failed; single player again. Holds a short English
    /// detail for the log.
    Lost(String),
}

#[derive(Resource)]
struct NetConfig {
    server: SocketAddr,
    name: String,
}

impl Default for NetConfig {
    fn default() -> Self {
        Self {
            server: SocketAddr::from(([127, 0, 0, 1], 0)),
            name: "Player".to_string(),
        }
    }
}

/// The renet client and its netcode UDP transport, inserted only for a live connection.
#[derive(Resource)]
pub(crate) struct NetConnection {
    client: RenetClient,
    transport: NetcodeClientTransport,
}

impl NetConnection {
    fn connect(server: SocketAddr) -> Result<Self, String> {
        let bind = match server {
            SocketAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
            SocketAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
        };
        let socket =
            UdpSocket::bind(bind).map_err(|e| format!("bind {bind} failed: {:?}", e.kind()))?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let client = RenetClient::new(connection_config());
        let mut client_id = u64::from_le_bytes(generate_random_bytes::<8>());
        if client_id == 0 {
            client_id = 1;
        }
        let authentication = ClientAuthentication::Unsecure {
            server_addr: server,
            client_id,
            user_data: None,
            protocol_id: PROTOCOL_ID,
        };
        let transport = NetcodeClientTransport::new(now, authentication, socket)
            .map_err(|e| format!("netcode transport failed: {e}"))?;
        Ok(Self { client, transport })
    }
}

#[derive(Resource, Default)]
pub(crate) struct NetSession {
    connected: bool,
    hello_sent: bool,
    my_id: Option<PlayerId>,
    welcomed: bool,
    known_players: HashSet<PlayerId>,
    slot_applied: bool,
    pending_slot: Option<u8>,
    last_tick: Option<u32>,
    state_seq: u32,
    state_acc: f32,
}

/// Server messages drained from the transport and handled in the next system.
#[derive(Resource, Default)]
pub(crate) struct NetInbox(Vec<ServerMessage>);

/// Smoothed server-minus-local clock offset before it is written to the world resource.
#[derive(Resource, Default)]
struct ClockSync {
    offset: Option<f64>,
}

impl ClockSync {
    fn observe(&mut self, world_time: f64, local_elapsed: f64) -> f64 {
        let raw = world_time - local_elapsed;
        if !raw.is_finite() {
            return self.offset.unwrap_or(0.0);
        }
        let offset = match self.offset {
            Some(current) if (raw - current).abs() <= CLOCK_JITTER_SECS => current,
            _ => raw,
        };
        self.offset = Some(offset);
        offset
    }

    fn reset(&mut self) {
        self.offset = None;
    }
}

/// Connection resources bundled for `net_message_system` to stay within Bevy's
/// system parameter limit.
#[derive(SystemParam)]
struct NetMessageState<'w> {
    inbox: ResMut<'w, NetInbox>,
    session: ResMut<'w, NetSession>,
    clock_sync: ResMut<'w, ClockSync>,
    clock: ResMut<'w, SignalClockOffset>,
    status: ResMut<'w, NetStatus>,
    remotes: ResMut<'w, RemotePlayers>,
}

/// Applies runtime `Connect` and `Disconnect` commands. `Connect` first leaves any
/// live attempt or connection, then starts a new one.
#[allow(clippy::too_many_arguments)]
fn net_command_system(
    mut commands: Commands,
    mut net_commands: MessageReader<NetCommand>,
    mut config: ResMut<NetConfig>,
    mut status: ResMut<NetStatus>,
    mut connection_res: Option<ResMut<NetConnection>>,
    mut session: ResMut<NetSession>,
    mut clock_sync: ResMut<ClockSync>,
    mut clock: ResMut<SignalClockOffset>,
    mut remotes: ResMut<RemotePlayers>,
    mut authority: ResMut<NpcAuthority>,
    mut server_npcs: ResMut<npcs::ServerNpcs>,
    mut inbox: ResMut<NetInbox>,
) {
    for command in net_commands.read() {
        match command {
            NetCommand::Connect { server, name } => {
                disconnect_connection(
                    &mut commands,
                    connection_res.as_deref_mut(),
                    &mut session,
                    &mut clock_sync,
                    &mut clock,
                    &mut remotes,
                    &mut authority,
                    &mut server_npcs,
                );
                inbox.0.clear();
                config.server = *server;
                config.name = name.clone();
                match NetConnection::connect(*server) {
                    Ok(connection) => {
                        commands.insert_resource(connection);
                        status.set_if_neq(NetStatus::Connecting);
                    }
                    Err(error) => {
                        eprintln!(
                            "net_client: cannot connect to {server}: {error}; continuing single player"
                        );
                        status.set_if_neq(NetStatus::Lost(error));
                    }
                }
            }
            NetCommand::Disconnect => {
                disconnect_connection(
                    &mut commands,
                    connection_res.as_deref_mut(),
                    &mut session,
                    &mut clock_sync,
                    &mut clock,
                    &mut remotes,
                    &mut authority,
                    &mut server_npcs,
                );
                inbox.0.clear();
                status.set_if_neq(NetStatus::Offline);
            }
        }
    }
}

/// Tells the server this client is leaving, then clears every trace of the
/// connection so a later connect starts from the single-player state.
#[allow(clippy::too_many_arguments)]
fn disconnect_connection(
    commands: &mut Commands,
    connection: Option<&mut NetConnection>,
    session: &mut NetSession,
    clock_sync: &mut ClockSync,
    clock: &mut SignalClockOffset,
    remotes: &mut RemotePlayers,
    authority: &mut NpcAuthority,
    server_npcs: &mut npcs::ServerNpcs,
) {
    if let Some(connection) = connection {
        // Netcode sends the disconnect packet at once so the server frees our slot.
        connection.transport.disconnect();
        connection.client.disconnect();
    }
    cleanup_disconnected(
        commands,
        session,
        clock_sync,
        clock,
        remotes,
        authority,
        server_npcs,
    );
}

/// Turns a transport failure into a short English explanation for `NetStatus::Lost`.
fn describe_transport_error(error: &NetcodeTransportError) -> String {
    match error {
        NetcodeTransportError::Netcode(NetcodeError::Disconnected(reason)) => reason.to_string(),
        NetcodeTransportError::Netcode(NetcodeError::IoError(error)) => {
            format!("network error ({:?})", error.kind())
        }
        NetcodeTransportError::Netcode(other) => other.to_string(),
        NetcodeTransportError::Renet(reason) => reason.to_string(),
        NetcodeTransportError::IO(error) => format!("network error ({:?})", error.kind()),
    }
}

#[allow(clippy::too_many_arguments)]
fn net_transport_system(
    mut commands: Commands,
    time: Res<Time>,
    config: Res<NetConfig>,
    mut connection_res: Option<ResMut<NetConnection>>,
    mut session: ResMut<NetSession>,
    mut clock_sync: ResMut<ClockSync>,
    mut clock: ResMut<SignalClockOffset>,
    mut inbox: ResMut<NetInbox>,
    mut remotes: ResMut<RemotePlayers>,
    mut authority: ResMut<NpcAuthority>,
    mut server_npcs: ResMut<npcs::ServerNpcs>,
    mut status: ResMut<NetStatus>,
) {
    let Some(connection) = connection_res.as_deref_mut() else {
        return;
    };
    let dt = Duration::from_secs_f32(time.delta_secs().max(0.0));
    connection.client.update(dt);
    let failure = match connection.transport.update(dt, &mut connection.client) {
        Ok(()) => connection
            .client
            .disconnect_reason()
            .map(|reason| reason.to_string()),
        Err(error) => Some(describe_transport_error(&error)),
    };
    if let Some(reason) = failure {
        eprintln!(
            "net_client: disconnected from {}: {reason}; continuing single player",
            config.server
        );
        inbox.0.clear();
        cleanup_disconnected(
            &mut commands,
            &mut session,
            &mut clock_sync,
            &mut clock,
            &mut remotes,
            &mut authority,
            &mut server_npcs,
        );
        status.set_if_neq(NetStatus::Lost(reason));
        return;
    }
    if connection.client.is_connected() {
        session.connected = true;
        if !session.hello_sent {
            let hello = ClientMessage::Hello {
                name: config.name.clone(),
            };
            connection.client.send_message(RELIABLE, encode(&hello));
            session.hello_sent = true;
        }
    }
    while let Some(bytes) = connection.client.receive_message(RELIABLE) {
        receive_server_message(&bytes, &mut inbox);
    }
    while let Some(bytes) = connection.client.receive_message(UNRELIABLE) {
        receive_server_message(&bytes, &mut inbox);
    }
    if let Err(error) = connection.transport.send_packets(&mut connection.client) {
        let reason = describe_transport_error(&error);
        eprintln!(
            "net_client: connection to {} failed: {reason}; continuing single player",
            config.server
        );
        inbox.0.clear();
        cleanup_disconnected(
            &mut commands,
            &mut session,
            &mut clock_sync,
            &mut clock,
            &mut remotes,
            &mut authority,
            &mut server_npcs,
        );
        status.set_if_neq(NetStatus::Lost(reason));
    }
}

fn receive_server_message(bytes: &[u8], inbox: &mut NetInbox) {
    match decode::<ServerMessage>(bytes) {
        Some(message) => inbox.0.push(message),
        None => eprintln!("net_client: ignoring malformed server message"),
    }
}

fn cleanup_disconnected(
    commands: &mut Commands,
    session: &mut NetSession,
    clock_sync: &mut ClockSync,
    clock: &mut SignalClockOffset,
    remotes: &mut RemotePlayers,
    authority: &mut NpcAuthority,
    server_npcs: &mut npcs::ServerNpcs,
) {
    session.connected = false;
    session.hello_sent = false;
    session.my_id = None;
    session.welcomed = false;
    session.known_players.clear();
    session.slot_applied = false;
    session.pending_slot = None;
    session.last_tick = None;
    session.state_seq = 0;
    session.state_acc = 0.0;
    clock.0 = 0.0;
    clock_sync.reset();
    for (_, entry) in remotes.map.drain() {
        despawn_remote(commands, entry.entity);
    }
    npcs::on_disconnect(commands, authority, server_npcs);
    commands.remove_resource::<NetConnection>();
}

#[allow(clippy::too_many_arguments)]
fn net_message_system(
    mut commands: Commands,
    time: Res<Time>,
    config: Res<NetConfig>,
    mut state: NetMessageState,
    car_res: Option<Res<CarRes>>,
    road_graph: Option<Res<RoadGraph>>,
    models: Option<Res<VehicleModels>>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut cars: OffsetCarQuery,
    feet: Query<(), (With<FootCharacter>, With<Player>)>,
    mut npc_state: npcs::NpcWelcomeContext,
) {
    if !state.session.connected {
        state.inbox.0.clear();
        return;
    }
    let messages = std::mem::take(&mut state.inbox.0);
    for message in messages {
        match message {
            ServerMessage::Welcome {
                id,
                slot,
                world_time,
            } => {
                println!("{}", welcome_line(config.server, slot));
                state.session.my_id = Some(id);
                state.session.welcomed = true;
                state.session.known_players.clear();
                state.session.known_players.insert(id);
                if let Some(entry) = state.remotes.map.remove(&id) {
                    despawn_remote(&mut commands, entry.entity);
                }
                let offset = state.clock_sync.observe(world_time, time.elapsed_secs_f64());
                state.clock.0 = offset;
                npcs::on_welcome(
                    &mut commands,
                    &mut npc_state.authority,
                    &mut npc_state.server_npcs,
                    npc_state.local_npcs.iter(),
                );
                if !state.session.slot_applied && state.session.pending_slot.is_none() {
                    state.session.pending_slot = Some(slot);
                }
            }
            ServerMessage::Joined { id, .. } => {
                state.session.known_players.insert(id);
            }
            ServerMessage::Npcs {
                world_time,
                cars,
                peds,
            } => {
                if *npc_state.authority == NpcAuthority::Remote {
                    npc_state.server_npcs.apply_message(
                        &mut commands,
                        world_time,
                        &cars,
                        &peds,
                        time.elapsed_secs_f64(),
                    );
                }
            }
            ServerMessage::NpcRemoved { id } => {
                if *npc_state.authority == NpcAuthority::Remote {
                    npc_state.server_npcs.remove_and_tombstone(&mut commands, id);
                }
            }
            ServerMessage::ParkedCars { .. }
            | ServerMessage::ParkedCarRegistered { .. }
            | ServerMessage::ParkCarRejected { .. }
            | ServerMessage::ParkedCarAdded { .. }
            | ServerMessage::ParkedCarRemoved { .. }
            | ServerMessage::ParkedCarEnterResult { .. } => {}
            ServerMessage::Left { id } => {
                state.session.known_players.remove(&id);
                if let Some(entry) = state.remotes.map.remove(&id) {
                    despawn_remote(&mut commands, entry.entity);
                }
            }
            ServerMessage::Snapshot {
                tick,
                world_time,
                players,
            } => {
                if !accept_tick(&mut state.session.last_tick, tick) {
                    continue;
                }
                let offset = state.clock_sync.observe(world_time, time.elapsed_secs_f64());
                state.clock.0 = offset;
                let my_id = state.session.my_id;
                apply_snapshot(
                    &mut commands,
                    my_id,
                    world_time,
                    &players,
                    &mut state.remotes,
                    car_res.as_deref(),
                    models.as_deref(),
                    &mut meshes,
                    &mut materials,
                );
            }
        }
    }
    if state.session.welcomed {
        state.status.set_if_neq(NetStatus::Connected {
            players: state.session.known_players.len().max(1),
        });
    }
    if let Some(slot) = state.session.pending_slot {
        let outcome = apply_spawn_slot(
            &mut commands,
            road_graph.as_deref(),
            car_res.as_deref(),
            &mut cars,
            &feet,
            slot,
        );
        if matches!(outcome, SlotOutcome::Applied | SlotOutcome::Abandoned) {
            state.session.pending_slot = None;
            state.session.slot_applied = true;
        }
    }
}

fn welcome_line(server: SocketAddr, slot: u8) -> String {
    format!("net_client: connected to {server} (slot {slot})")
}

/// Returns whether `tick` is newer than the last accepted snapshot tick.
fn accept_tick(last_tick: &mut Option<u32>, tick: u32) -> bool {
    match *last_tick {
        Some(previous) if tick <= previous => false,
        _ => {
            *last_tick = Some(tick);
            true
        }
    }
}

/// Forward distance for a spawn slot, wrapped so it stays within one lane.
fn slot_offset(slot: u8) -> f32 {
    let slots_per_lane = (LANE_LENGTH / SPAWN_SLOT_SPACING).floor().max(1.0) as u8;
    (slot % slots_per_lane) as f32 * SPAWN_SLOT_SPACING
}

/// Result of trying to place the local player on their assigned spawn slot.
enum SlotOutcome {
    Applied,
    Waiting,
    Abandoned,
}

/// Moves the local race car onto its spawn slot by respawning it at a clean
/// pose derived from the road graph, not from its current Transform. Slot 0 is
/// the base spawn, so a car left elsewhere by single play is still moved back.
///
/// At 144 fps the car is still settling or tilted when Welcome arrives; cloning
/// that pose can spawn wheels intersecting the ground and launch the car at
/// over 10 m/s. A clean yaw-only RoadGraph transform avoids that. Editing
/// `Transform` in place is also not reliable once the car's glTF scene adds
/// children: Rapier's manual transform propagation runs without
/// `mark_dirty_trees`, so `GlobalTransform` stays stale, change detection misses
/// the edit, and writeback restores the old position.
///
/// A player on foot or already driving a hijacked vehicle keeps their body:
/// the move is abandoned permanently instead of teleporting or replacing it.
/// Returns Waiting only while the player entity does not exist yet or the
/// road graph and scene handles are not available, so the caller retries later.
fn apply_spawn_slot(
    commands: &mut Commands,
    road_graph: Option<&RoadGraph>,
    car_res: Option<&CarRes>,
    cars: &mut OffsetCarQuery,
    feet: &Query<(), (With<FootCharacter>, With<Player>)>,
    slot: u8,
) -> SlotOutcome {
    if !feet.is_empty() {
        return SlotOutcome::Abandoned;
    }
    let Ok((entity, kind, wheels)) = cars.single_mut() else {
        return SlotOutcome::Waiting;
    };
    if kind.is_some() {
        return SlotOutcome::Abandoned;
    }
    let Some(road_graph) = road_graph else {
        return SlotOutcome::Waiting;
    };
    let Some(car_res) = car_res else {
        return SlotOutcome::Waiting;
    };
    let (Some(car_scene), Some(wheel_scene)) =
        (car_res.car_scene.as_ref(), car_res.wheel_scene.as_ref())
    else {
        return SlotOutcome::Waiting;
    };
    let offset = slot_offset(slot);
    let base = road_graph.player_spawn_transform();
    let moved = Transform {
        translation: base.translation + base.rotation * Vec3::Z * offset,
        ..base
    };
    commands.entity(entity).despawn();
    if let Some(mut wheels) = wheels {
        wheels.despawn(commands);
    }
    spawn_car(commands, car_scene, wheel_scene, true, moved);
    SlotOutcome::Applied
}

type LocalCarQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Transform,
        &'static Velocity,
        Option<&'static VehicleKind>,
        Option<&'static VehicleColor>,
    ),
    (With<Car>, With<Player>),
>;

type LocalFootQuery<'w, 's> = Query<'w, 's, &'static Transform, (With<FootCharacter>, With<Player>)>;

type OffsetCarQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Option<&'static VehicleKind>,
        Option<&'static mut CarWheels>,
    ),
    (With<Car>, With<Player>),
>;

fn net_send_state_system(
    time: Res<Time>,
    mut session: ResMut<NetSession>,
    mut connection_res: Option<ResMut<NetConnection>>,
    cars: LocalCarQuery,
    feet: LocalFootQuery,
) {
    let Some(connection) = connection_res.as_deref_mut() else {
        return;
    };
    if !session.connected || !session.hello_sent || connection.client.is_disconnected() {
        return;
    }
    session.state_acc = (session.state_acc + time.delta_secs().max(0.0))
        .min(STATE_SEND_INTERVAL * 2.0);
    if session.state_acc < STATE_SEND_INTERVAL {
        return;
    }
    session.state_acc -= STATE_SEND_INTERVAL;
    let Some(state) = local_player_state(&cars, &feet) else {
        return;
    };
    let message = state_message(session.state_seq, state);
    session.state_seq = session.state_seq.wrapping_add(1);
    connection.client.send_message(UNRELIABLE, encode(&message));
}

fn local_player_state(cars: &LocalCarQuery, feet: &LocalFootQuery) -> Option<PlayerState> {
    if let Ok((transform, velocity, kind, color)) = cars.single() {
        return Some(state_from_car(
            transform,
            velocity.linear,
            kind.copied(),
            color.copied(),
        ));
    }
    if let Ok(transform) = feet.single() {
        return Some(state_from_foot(transform));
    }
    None
}

fn state_from_car(
    transform: &Transform,
    velocity: Vec3,
    kind: Option<VehicleKind>,
    color: Option<VehicleColor>,
) -> PlayerState {
    let body = match kind {
        Some(kind) => {
            let kind = VehicleKind::ALL
                .iter()
                .position(|candidate| *candidate == kind)
                .unwrap_or(0) as u8;
            let color = color.map_or(0, |color| color.0 as u8);
            Body::Vehicle { kind, color }
        }
        None => Body::RaceCar,
    };
    PlayerState {
        position: transform.translation.to_array(),
        rotation: transform.rotation.to_array(),
        velocity: velocity.to_array(),
        body,
    }
}

fn state_from_foot(transform: &Transform) -> PlayerState {
    PlayerState {
        position: transform.translation.to_array(),
        rotation: transform.rotation.to_array(),
        velocity: [0.0; 3],
        body: Body::Foot,
    }
}

fn state_message(seq: u32, state: PlayerState) -> ClientMessage {
    ClientMessage::State { seq, state }
}

fn net_shutdown_system(
    mut exits: MessageReader<AppExit>,
    mut connection_res: Option<ResMut<NetConnection>>,
) {
    if exits.read().next().is_none() {
        return;
    }
    let Some(connection) = connection_res.as_deref_mut() else {
        return;
    };
    connection.client.disconnect();
    connection.transport.disconnect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote::PoseBuffer;
    use bevy::MinimalPlugins;
    use bevy_garage_world::{BLOCK, GRID};

    fn approx_vec(a: Vec3, b: Vec3) -> bool {
        a.abs_diff_eq(b, 1e-4)
    }

    fn graph_base_transform() -> Transform {
        RoadGraph::grid(GRID, BLOCK).player_spawn_transform()
    }

    fn expected_slot_position(slot: u8) -> Vec3 {
        let base = graph_base_transform();
        base.translation + base.rotation * Vec3::Z * slot_offset(slot)
    }

    fn remote_state(x: f32, body: Body) -> PlayerState {
        PlayerState {
            position: [x, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0; 3],
            body,
        }
    }

    #[test]
    fn clock_sync_ignores_small_jitter_and_takes_large_changes() {
        let mut sync = ClockSync::default();
        assert_eq!(sync.observe(10.0, 2.0), 8.0);
        // 10 ms change is inside the deadband, so the offset stays put.
        assert_eq!(sync.observe(10.01, 2.0), 8.0);
        assert_eq!(sync.observe(9.99, 2.0), 8.0);
        // A real jump is adopted.
        assert_eq!(sync.observe(12.5, 2.0), 10.5);
        // Non-finite values do not poison the offset.
        assert_eq!(sync.observe(f64::NAN, 2.0), 10.5);
    }

    #[test]
    fn welcome_line_mentions_server_and_slot() {
        let line = welcome_line("127.0.0.1:5000".parse().unwrap(), 3);
        assert!(line.contains("127.0.0.1:5000"));
        assert!(line.contains("slot 3"));
        assert!(!line.contains('\n'));
    }

    #[test]
    fn snapshot_ticks_must_strictly_increase() {
        let mut last = None;
        assert!(accept_tick(&mut last, 0));
        assert!(!accept_tick(&mut last, 0));
        assert!(accept_tick(&mut last, 5));
        assert!(!accept_tick(&mut last, 4));
        assert!(!accept_tick(&mut last, 5));
        assert!(accept_tick(&mut last, 6));
        assert_eq!(last, Some(6));
    }

    #[test]
    fn slot_offset_wraps_within_lane_length() {
        assert_eq!(slot_offset(0), 0.0);
        assert!((slot_offset(1) - SPAWN_SLOT_SPACING).abs() < 1e-6);
        for slot in 0..=u8::MAX {
            let offset = slot_offset(slot);
            assert!(offset >= 0.0);
            assert!(offset <= LANE_LENGTH, "slot {slot} offset {offset}");
            assert!((offset % SPAWN_SLOT_SPACING).abs() < 1e-4);
        }
        let slots = (LANE_LENGTH / SPAWN_SLOT_SPACING).floor() as u8;
        assert_eq!(slot_offset(slots), slot_offset(0));
    }

    #[test]
    fn state_from_car_maps_race_and_hijacked_bodies() {
        let transform = Transform::from_xyz(1.0, 2.0, 3.0)
            .with_rotation(Quat::from_rotation_y(0.5));
        let velocity = Vec3::new(4.0, 0.0, 5.0);

        let race = state_from_car(&transform, velocity, None, None);
        assert_eq!(race.body, Body::RaceCar);
        assert_eq!(race.position, [1.0, 2.0, 3.0]);
        assert_eq!(race.velocity, [4.0, 0.0, 5.0]);
        assert_eq!(race.rotation, transform.rotation.to_array());

        for (index, kind) in VehicleKind::ALL.iter().enumerate() {
            let state = state_from_car(&transform, velocity, Some(*kind), Some(VehicleColor(5)));
            assert_eq!(
                state.body,
                Body::Vehicle {
                    kind: index as u8,
                    color: 5,
                }
            );
        }
        // Missing VehicleColor defaults to color index 0.
        let no_color = state_from_car(&transform, velocity, Some(VehicleKind::Bus), None);
        assert_eq!(no_color.body, Body::Vehicle { kind: 4, color: 0 });
    }

    #[test]
    fn state_from_foot_is_stationary_with_foot_body() {
        let transform = Transform::from_xyz(7.0, 0.9, -2.0);
        let state = state_from_foot(&transform);
        assert_eq!(state.body, Body::Foot);
        assert_eq!(state.position, [7.0, 0.9, -2.0]);
        assert_eq!(state.velocity, [0.0; 3]);
        assert_eq!(state.rotation, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn state_message_round_trips_through_protocol_codec() {
        let state = PlayerState {
            position: [1.0, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [4.0, 0.0, 5.0],
            body: Body::Vehicle { kind: 4, color: 2 },
        };
        let message = state_message(7, state);
        assert_eq!(message, ClientMessage::State { seq: 7, state });
        assert_eq!(decode::<ClientMessage>(&encode(&message)), Some(message));
    }

    #[derive(Resource, Default)]
    struct CapturedState(Option<PlayerState>);

    fn capture_local_state(
        cars: LocalCarQuery,
        feet: LocalFootQuery,
        mut captured: ResMut<CapturedState>,
    ) {
        captured.0 = local_player_state(&cars, &feet);
    }

    #[test]
    fn local_player_state_query_prefers_car_then_foot() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<CapturedState>()
            .add_systems(Update, capture_local_state);
        app.update();
        assert!(app.world().resource::<CapturedState>().0.is_none());

        let car = app
            .world_mut()
            .spawn((
                Player,
                Car::default(),
                Transform::from_xyz(1.0, 2.0, 3.0),
                Velocity {
                    linear: Vec3::new(4.0, 0.0, 5.0),
                    angular: Vec3::ZERO,
                },
                VehicleKind::Bus,
                VehicleColor(5),
            ))
            .id();
        app.update();
        let state = app
            .world()
            .resource::<CapturedState>()
            .0
            .expect("car state");
        assert_eq!(state.body, Body::Vehicle { kind: 4, color: 5 });
        assert_eq!(state.velocity, [4.0, 0.0, 5.0]);

        app.world_mut()
            .entity_mut(car)
            .remove::<VehicleKind>()
            .remove::<VehicleColor>();
        app.update();
        assert_eq!(
            app.world().resource::<CapturedState>().0.unwrap().body,
            Body::RaceCar
        );

        app.world_mut().entity_mut(car).despawn();
        app.world_mut().spawn((
            Player,
            FootCharacter,
            Transform::from_xyz(7.0, 0.9, -2.0),
        ));
        app.update();
        let state = app
            .world()
            .resource::<CapturedState>()
            .0
            .expect("foot state");
        assert_eq!(state.body, Body::Foot);
        assert_eq!(state.position, [7.0, 0.9, -2.0]);
    }

    fn remote_test_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>();
        let models = app.world_mut().resource_scope(
            |world, mut meshes: Mut<Assets<Mesh>>| {
                let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
                VehicleModels::build(&mut meshes, &mut materials)
            },
        );
        app.insert_resource(models)
            .insert_resource(RoadGraph::grid(GRID, BLOCK))
            .insert_resource(NetConfig {
                server: "127.0.0.1:5000".parse().expect("test server address"),
                name: "tester".to_string(),
            })
            .insert_resource(CarRes {
                car_scene: Some(Handle::default()),
                wheel_scene: Some(Handle::default()),
                show_rays: false,
            })
            .insert_resource(NetSession {
                connected: true,
                my_id: Some(1),
                ..default()
            })
            .init_resource::<NetStatus>()
            .init_resource::<NetInbox>()
            .init_resource::<ClockSync>()
            .init_resource::<SignalClockOffset>()
            .init_resource::<RemotePlayers>()
            .init_resource::<NpcAuthority>()
            .init_resource::<npcs::ServerNpcs>()
            .add_systems(
                Update,
                (net_message_system, interpolate_remote_players_system).chain(),
            );
        app
    }

    fn push_snapshot(app: &mut App, tick: u32, world_time: f64, players: Vec<(PlayerId, PlayerState)>) {
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Snapshot {
                tick,
                world_time,
                players,
            });
        app.update();
    }

    #[test]
    fn snapshot_spawns_only_other_players_without_gameplay_components() {
        let mut app = remote_test_app();
        push_snapshot(
            &mut app,
            1,
            10.0,
            vec![
                (1, remote_state(100.0, Body::RaceCar)),
                (2, remote_state(5.0, Body::RaceCar)),
                (3, remote_state(7.0, Body::Foot)),
                (
                    4,
                    remote_state(9.0, Body::Vehicle { kind: 2, color: 3 }),
                ),
            ],
        );

        let world = app.world();
        let remotes = world.resource::<RemotePlayers>();
        assert_eq!(remotes.map.len(), 3);
        assert!(!remotes.map.contains_key(&1));

        let race = remotes.map[&2].entity;
        assert_eq!(world.entity(race).get::<RemotePlayer>().unwrap().body, Body::RaceCar);
        assert!(world.entity(race).get::<WorldAssetRoot>().is_some());
        assert!(approx_vec(
            world.entity(race).get::<Transform>().unwrap().translation,
            Vec3::new(5.0, 0.0, 0.0)
        ));
        // Car scene root plus four wheel children.
        assert!(world.entity(race).get::<Children>().is_some());

        let foot = remotes.map[&3].entity;
        assert_eq!(world.entity(foot).get::<RemotePlayer>().unwrap().body, Body::Foot);
        assert!(world.entity(foot).get::<Children>().is_some());

        let vehicle = remotes.map[&4].entity;
        assert_eq!(
            world.entity(vehicle).get::<RemotePlayer>().unwrap().body,
            Body::Vehicle { kind: 2, color: 3 }
        );
        assert!(world.entity(vehicle).get::<Children>().is_some());

        for entity in [race, foot, vehicle] {
            let entity_ref = world.entity(entity);
            assert!(entity_ref.get::<Car>().is_none());
            assert!(entity_ref.get::<Player>().is_none());
            assert!(entity_ref.get::<FootCharacter>().is_none());
            assert!(entity_ref.get::<bevy_garage_world::NpcCar>().is_none());
            assert!(entity_ref
                .get::<bevy_rapier3d::prelude::RigidBody>()
                .is_none());
            assert!(entity_ref
                .get::<bevy_rapier3d::prelude::Collider>()
                .is_none());
        }
    }

    #[test]
    fn remote_race_car_wheels_align_their_axle_with_car_x_axis() {
        let mut app = remote_test_app();
        push_snapshot(&mut app, 1, 10.0, vec![(2, remote_state(5.0, Body::RaceCar))]);
        let race = app.world().resource::<RemotePlayers>().map[&2].entity;
        let mut query = app.world_mut().query::<(&Transform, &ChildOf)>();
        let world = app.world();
        let wheels: Vec<(Transform, bool)> = query
            .iter(world)
            .filter(|(_, child)| child.parent() == race)
            .map(|(transform, _)| (*transform, transform.translation.x < 0.0))
            .collect();
        assert_eq!(wheels.len(), 4);
        let mut left = 0;
        let mut right = 0;
        for (transform, is_left) in &wheels {
            // joint.rs aligns the left wheel's -Y and the right wheel's +Y with car +X.
            let joint_axis = if *is_left { -Vec3::Y } else { Vec3::Y };
            let aligned = transform.rotation * joint_axis;
            assert!(
                aligned.abs_diff_eq(Vec3::X, 1e-4),
                "left={is_left} wheel axis {aligned:?} is not along car X"
            );
            let local_y = transform.rotation * Vec3::Y;
            assert!((local_y.x.abs() - 1.0).abs() < 1e-4, "local Y not along X: {local_y:?}");
            assert!(local_y.y.abs() < 1e-4 && local_y.z.abs() < 1e-4);
            if *is_left {
                left += 1;
            } else {
                right += 1;
            }
        }
        assert_eq!((left, right), (2, 2));
    }

    #[test]
    fn body_change_rebuilds_visual_and_snapshot_removal_despawns() {
        let mut app = remote_test_app();
        push_snapshot(
            &mut app,
            1,
            10.0,
            vec![
                (2, remote_state(5.0, Body::RaceCar)),
                (3, remote_state(7.0, Body::Foot)),
            ],
        );
        let old_race = app.world().resource::<RemotePlayers>().map[&2].entity;
        let old_foot = app.world().resource::<RemotePlayers>().map[&3].entity;

        push_snapshot(
            &mut app,
            2,
            10.1,
            vec![(2, remote_state(6.0, Body::Foot))],
        );
        {
            let world = app.world();
            let remotes = world.resource::<RemotePlayers>();
            assert_eq!(remotes.map.len(), 1);
            assert!(!remotes.map.contains_key(&3));
            let new_race = remotes.map[&2].entity;
            assert_ne!(new_race, old_race);
            assert_eq!(remotes.map[&2].body, Body::Foot);
            assert_eq!(
                world.entity(new_race).get::<RemotePlayer>().unwrap().body,
                Body::Foot
            );
            assert!(world.get_entity(old_race).is_err());
            assert!(world.get_entity(old_foot).is_err());
            assert!(approx_vec(
                world.entity(new_race).get::<Transform>().unwrap().translation,
                Vec3::new(6.0, 0.0, 0.0)
            ));
        }

        // Left removes immediately.
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Left { id: 2 });
        app.update();
        assert!(app.world().resource::<RemotePlayers>().map.is_empty());
        assert!(app.world().get_entity(old_race).is_err());
    }

    #[test]
    fn stale_snapshot_tick_is_discarded_before_changes_or_clock_update() {
        let mut app = remote_test_app();
        push_snapshot(&mut app, 5, 10.0, vec![(2, remote_state(5.0, Body::RaceCar))]);
        let entity = app.world().resource::<RemotePlayers>().map[&2].entity;
        let clock_after_good = app.world().resource::<SignalClockOffset>().0;

        // Older tick carries a moved pose, a new player and a different world_time.
        push_snapshot(
            &mut app,
            4,
            20.0,
            vec![
                (2, remote_state(50.0, Body::RaceCar)),
                (3, remote_state(9.0, Body::Foot)),
            ],
        );
        let world = app.world();
        let remotes = world.resource::<RemotePlayers>();
        assert_eq!(remotes.map.len(), 1);
        assert_eq!(remotes.map[&2].entity, entity);
        assert!(approx_vec(
            world.entity(entity).get::<Transform>().unwrap().translation,
            Vec3::new(5.0, 0.0, 0.0)
        ));
        assert_eq!(world.resource::<SignalClockOffset>().0, clock_after_good);
    }

    #[derive(Clone, Copy, Debug)]
    struct CarPose {
        body: Vec3,
        wheels: [Vec3; 4],
    }

    fn spawn_test_car(app: &mut App, translation: Vec3) -> Entity {
        let scene = Handle::<WorldAsset>::default();
        let car = {
            let mut commands = app.world_mut().commands();
            bevy_garage_car::spawn_car_with_spec(
                &mut commands,
                Some(&scene),
                &scene,
                true,
                Transform::from_translation(translation),
                bevy_garage_car::CarSpec::default(),
                1000.0,
            )
        };
        app.world_mut().flush();
        car
    }

    /// Returns the current player car pose and asserts a single `Player` marker.
    fn current_car_pose(app: &mut App) -> CarPose {
        let world = app.world_mut();
        let mut cars_query = world.query_filtered::<(
            Entity,
            &Transform,
            &CarWheels,
        ), (With<Car>, With<Player>)>();
        let cars: Vec<(Entity, Transform, [Entity; 4])> = cars_query
            .iter(world)
            .map(|(entity, transform, wheels)| (entity, *transform, wheels.entities))
            .collect();
        assert_eq!(cars.len(), 1, "expected exactly one player car");
        let (_, body, wheels) = cars[0];
        let mut players = world.query_filtered::<Entity, With<Player>>();
        assert_eq!(
            players.iter(world).count(),
            1,
            "expected exactly one Player entity"
        );
        let mut wheel_query = world.query::<&Transform>();
        let wheels = wheels.map(|wheel| {
            wheel_query
                .get(world, wheel)
                .expect("wheel entity is alive")
                .translation
        });
        CarPose {
            body: body.translation,
            wheels,
        }
    }

    fn welcome_offset_probe_app() -> App {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use bevy::transform::TransformPlugin;
        use bevy_garage_car::{CarSpec, STATIC_GROUP};
        use bevy_rapier3d::prelude::{
            Collider, ColliderScale, CollisionGroups, Friction, Group, NoUserData,
            RapierPhysicsPlugin, Restitution, RigidBody, TimestepMode,
        };

        let mut app = App::new();
        app.add_plugins((
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1.0 / 144.0),
        ));
        app.insert_resource(TimestepMode::Interpolated {
            dt: 1.0 / 60.0,
            time_scale: 1.0,
            substeps: 20,
        });
        let graph = RoadGraph::grid(GRID, BLOCK);
        let spawn_transform = graph.player_spawn_transform();
        app.insert_resource(graph)
            .insert_resource(NetConfig {
                server: "127.0.0.1:5000".parse().expect("test server"),
                name: "tester".to_string(),
            })
            .insert_resource(NetSession {
                connected: true,
                ..default()
            })
            .init_resource::<NetStatus>()
            .insert_resource(NetInbox::default())
            .insert_resource(ClockSync::default())
            .insert_resource(SignalClockOffset::default())
            .insert_resource(RemotePlayers::default())
            .insert_resource(NpcAuthority::default())
            .init_resource::<npcs::ServerNpcs>()
            .insert_resource(CarRes {
                car_scene: Some(Handle::default()),
                wheel_scene: Some(Handle::default()),
                show_rays: false,
            })
            .add_systems(Update, net_message_system);

        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(1000.0, 0.5, 1000.0),
            ColliderScale::Absolute(Vec3::ONE),
            Friction::coefficient(3.0),
            Restitution::coefficient(0.0),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));

        let car_scene = Handle::<WorldAsset>::default();
        let wheel_scene = Handle::<WorldAsset>::default();
        let car = {
            let mut commands = app.world_mut().commands();
            bevy_garage_car::spawn_car_with_spec(
                &mut commands,
                Some(&car_scene),
                &wheel_scene,
                true,
                spawn_transform,
                CarSpec::default(),
                1000.0,
            )
        };
        app.world_mut().flush();
        app.finish();
        let wheels = app
            .world()
            .entity(car)
            .get::<CarWheels>()
            .expect("spawned car has wheels")
            .entities;
        // A loaded glTF scene instance parents its root under the body and each
        // wheel. That child hierarchy triggers the parallel transform propagation
        // path where in-place Transform edits were being reverted by writeback.
        for parent in std::iter::once(car).chain(wheels) {
            let child = app
                .world_mut()
                .spawn((Transform::default(), Visibility::Inherited))
                .id();
            app.world_mut().entity_mut(parent).add_child(child);
        }
        app
    }

    fn run_welcome_probe(welcome_frame: Option<usize>, total_frames: usize) -> CarPose {
        let mut app = welcome_offset_probe_app();
        for frame in 0..total_frames {
            if Some(frame) == welcome_frame {
                app.world_mut()
                    .resource_mut::<NetInbox>()
                    .0
                    .push(ServerMessage::Welcome {
                        id: 1,
                        slot: 1,
                        world_time: 0.0,
                    });
            }
            app.update();
        }
        current_car_pose(&mut app)
    }

    #[test]
    fn welcome_spawn_offset_survives_every_receive_frame_at_144_fps() {
        let mut failures = Vec::new();
        for welcome_frame in 0..=20 {
            let total_frames = welcome_frame + 31;
            let baseline = run_welcome_probe(None, total_frames);
            let shifted = run_welcome_probe(Some(welcome_frame), total_frames);
            let body_delta = shifted.body - baseline.body;
            let base = graph_base_transform();
            let expected = base.rotation * Vec3::Z * slot_offset(1);
            // Allow suspension settling and straight-line creep differences.
            let tolerance = 0.5;
            if !body_delta.abs_diff_eq(expected, tolerance) {
                failures.push(format!(
                    "frame {welcome_frame}: body delta {body_delta:?} != {expected:?}"
                ));
            }
            for (index, (wheel, base_wheel)) in shifted
                .wheels
                .iter()
                .zip(baseline.wheels.iter())
                .enumerate()
            {
                let delta = *wheel - *base_wheel;
                if !delta.abs_diff_eq(expected, tolerance) {
                    failures.push(format!(
                        "frame {welcome_frame}: wheel {index} delta {delta:?} != {expected:?}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "slot offset lost at 144 fps:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn welcome_slot_zero_moves_car_from_single_play_to_base_spawn() {
        let mut app = remote_test_app();
        spawn_test_car(&mut app, Vec3::new(42.0, 0.41, -17.0));
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 0,
                world_time: 5.0,
            });
        app.update();

        let shifted = current_car_pose(&mut app);
        let expected = expected_slot_position(0);
        assert!(approx_vec(shifted.body, expected));
        let spec = bevy_garage_car::CarSpec::default();
        let base = graph_base_transform();
        for (index, wheel) in shifted.wheels.iter().enumerate() {
            let expected_wheel = expected + base.rotation * spec.wheel_mount[index].anchor;
            assert!(approx_vec(*wheel, expected_wheel));
        }
        let session = app.world().resource::<NetSession>();
        assert!(session.slot_applied);
        assert_eq!(session.pending_slot, None);
        assert_eq!(
            app.world().resource::<NetStatus>(),
            &NetStatus::Connected { players: 1 }
        );
    }

    #[test]
    fn welcome_slot_zero_is_abandoned_when_player_is_on_foot() {
        let mut app = remote_test_app();
        let foot = app
            .world_mut()
            .spawn((
                Player,
                FootCharacter,
                Transform::from_xyz(2.0, 0.9, 3.0),
            ))
            .id();
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 0,
                world_time: 5.0,
            });
        app.update();

        assert!(app.world().get_entity(foot).is_ok());
        let mut car_query = app
            .world_mut()
            .query_filtered::<Entity, (With<Car>, With<Player>)>();
        assert_eq!(car_query.iter(app.world()).count(), 0);
        let session = app.world().resource::<NetSession>();
        assert!(session.slot_applied);
        assert_eq!(session.pending_slot, None);
    }

    #[test]
    fn joined_and_left_messages_update_connected_player_count() {
        let mut app = remote_test_app();
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 0,
                world_time: 5.0,
            });
        app.update();
        assert_eq!(
            app.world().resource::<NetStatus>(),
            &NetStatus::Connected { players: 1 }
        );
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Joined {
                id: 2,
                name: "Bob".to_string(),
            });
        app.update();
        assert_eq!(
            app.world().resource::<NetStatus>(),
            &NetStatus::Connected { players: 2 }
        );
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Left { id: 2 });
        app.update();
        assert_eq!(
            app.world().resource::<NetStatus>(),
            &NetStatus::Connected { players: 1 }
        );
    }

    #[test]
    fn welcome_moves_car_and_all_four_wheels_once() {
        let mut app = remote_test_app();
        let old_car = spawn_test_car(&mut app, Vec3::new(0.0, 0.41, 0.0));
        let old_wheels = app
            .world()
            .entity(old_car)
            .get::<CarWheels>()
            .expect("spawned car has wheels")
            .entities;

        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 2,
                world_time: 5.0,
            });
        app.update();

        assert!(app.world().get_entity(old_car).is_err());
        for old_wheel in old_wheels {
            assert!(app.world().get_entity(old_wheel).is_err());
        }
        let base = graph_base_transform();
        let expected = expected_slot_position(2);
        let shifted = current_car_pose(&mut app);
        assert!(approx_vec(shifted.body, expected));
        let spec = bevy_garage_car::CarSpec::default();
        for (index, wheel) in shifted.wheels.iter().enumerate() {
            let expected_wheel = expected + base.rotation * spec.wheel_mount[index].anchor;
            assert!(approx_vec(*wheel, expected_wheel));
        }
        assert!((app.world().resource::<SignalClockOffset>().0 - 5.0).abs() < 0.5);

        // A repeated Welcome does not shift the car again.
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 3,
                world_time: 5.1,
            });
        app.update();
        let again = current_car_pose(&mut app);
        assert!(approx_vec(again.body, expected));
    }

    #[test]
    fn welcome_before_car_exists_applies_offset_when_car_spawns() {
        let mut app = remote_test_app();
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 1,
                world_time: 5.0,
            });
        app.update();
        {
            let session = app.world().resource::<NetSession>();
            assert!(!session.slot_applied);
            assert_eq!(session.pending_slot, Some(1));
        }

        spawn_test_car(&mut app, Vec3::new(0.0, 0.41, 0.0));
        app.update();
        let shifted = current_car_pose(&mut app);
        assert!(approx_vec(shifted.body, expected_slot_position(1)));
        let session = app.world().resource::<NetSession>();
        assert!(session.slot_applied);
        assert_eq!(session.pending_slot, None);
    }

    #[test]
    fn welcome_slot_is_abandoned_when_player_is_on_foot() {
        let mut app = remote_test_app();
        let foot = app
            .world_mut()
            .spawn((
                Player,
                FootCharacter,
                Transform::from_xyz(2.0, 0.9, 3.0),
            ))
            .id();
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 1,
                world_time: 5.0,
            });
        app.update();
        {
            let session = app.world().resource::<NetSession>();
            assert!(session.slot_applied);
            assert_eq!(session.pending_slot, None);
        }
        assert!(app.world().get_entity(foot).is_ok());
        let mut car_query = app.world_mut().query_filtered::<Entity, (With<Car>, With<Player>)>();
        assert_eq!(car_query.iter(app.world()).count(), 0);

        // The player later gets a car; the abandoned slot must not move or
        // replace it, even if another Welcome arrives.
        app.world_mut().entity_mut(foot).despawn();
        let car = spawn_test_car(&mut app, Vec3::new(1.0, 0.41, 2.0));
        app.update();
        let pose = current_car_pose(&mut app);
        assert!(approx_vec(pose.body, Vec3::new(1.0, 0.41, 2.0)));
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 2,
                world_time: 5.1,
            });
        app.update();
        assert!(app.world().get_entity(car).is_ok());
        let pose = current_car_pose(&mut app);
        assert!(approx_vec(pose.body, Vec3::new(1.0, 0.41, 2.0)));
    }

    #[test]
    fn welcome_slot_is_abandoned_for_hijacked_vehicle() {
        let mut app = remote_test_app();
        let car = spawn_test_car(&mut app, Vec3::new(3.0, 0.6, 4.0));
        app.world_mut()
            .entity_mut(car)
            .insert((VehicleKind::Bus, VehicleColor(2)));
        let before = current_car_pose(&mut app);
        let wheels = app
            .world()
            .entity(car)
            .get::<CarWheels>()
            .expect("spawned car has wheels")
            .entities;

        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 1,
                world_time: 5.0,
            });
        app.update();
        {
            let session = app.world().resource::<NetSession>();
            assert!(session.slot_applied);
            assert_eq!(session.pending_slot, None);
        }
        assert!(app.world().get_entity(car).is_ok());
        assert_eq!(app.world().entity(car).get::<VehicleKind>(), Some(&VehicleKind::Bus));
        for wheel in wheels {
            assert!(app.world().get_entity(wheel).is_ok());
        }
        let after = current_car_pose(&mut app);
        assert!(approx_vec(after.body, before.body));
        for (wheel, old) in after.wheels.iter().zip(before.wheels) {
            assert!(approx_vec(*wheel, old));
        }

        // Repeating Welcome must not replace the hijacked car either.
        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 2,
                world_time: 5.1,
            });
        app.update();
        assert!(app.world().get_entity(car).is_ok());
        let again = current_car_pose(&mut app);
        assert!(approx_vec(again.body, before.body));
    }

    fn configure_test_rapier(mut c: bevy_rapier3d::plugin::WriteRapierContext) {
        let Ok(mut ctx) = c.single_mut() else {
            return;
        };
        ctx.simulation.integration_parameters.num_solver_iterations = 6;
        ctx.simulation.integration_parameters.warmstart_coefficient = 0.;
        ctx.simulation
            .integration_parameters
            .contact_softness
            .natural_frequency = 50.;
        ctx.simulation
            .integration_parameters
            .contact_softness
            .damping_ratio = 50.;
    }

    fn welcome_stability_probe_app() -> (App, Vec3, Vec3) {
        use bevy::gizmos::prelude::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use bevy::transform::TransformPlugin;
        use bevy_garage_car::{aero_system, esp_system, CarSpec, STATIC_GROUP};
        use bevy_rapier3d::prelude::{
            Collider, ColliderScale, CollisionGroups, Friction, Group, NoUserData,
            RapierPhysicsPlugin, Restitution, RigidBody, TimestepMode,
        };

        let mut app = App::new();
        app.add_plugins((
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1.0 / 144.0),
        ));
        app.insert_resource(TimestepMode::Interpolated {
            dt: 1.0 / 60.0,
            time_scale: 1.0,
            substeps: 20,
        });
        let mut gizmos = GizmoConfigStore::default();
        gizmos.insert::<DefaultGizmoConfigGroup>(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.insert_resource(gizmos);
        let graph = RoadGraph::grid(GRID, BLOCK);
        let base = graph.player_spawn_transform();
        app.insert_resource(graph)
            .insert_resource(NetConfig {
                server: "127.0.0.1:5000".parse().expect("test server"),
                name: "tester".to_string(),
            })
            .insert_resource(NetSession {
                connected: true,
                ..default()
            })
            .init_resource::<NetStatus>()
            .insert_resource(NetInbox::default())
            .insert_resource(ClockSync::default())
            .insert_resource(SignalClockOffset::default())
            .insert_resource(RemotePlayers::default())
            .insert_resource(NpcAuthority::default())
            .init_resource::<npcs::ServerNpcs>()
            .insert_resource(CarRes {
                car_scene: Some(Handle::default()),
                wheel_scene: Some(Handle::default()),
                show_rays: false,
            })
            .add_systems(Startup, configure_test_rapier)
            .add_systems(Update, (aero_system, esp_system, net_message_system));

        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(1000.0, 0.5, 1000.0),
            ColliderScale::Absolute(Vec3::ONE),
            Friction::coefficient(3.0),
            Restitution::coefficient(0.0),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));

        let car_scene = Handle::<WorldAsset>::default();
        let wheel_scene = Handle::<WorldAsset>::default();
        let car = {
            let mut commands = app.world_mut().commands();
            bevy_garage_car::spawn_car_with_spec(
                &mut commands,
                Some(&car_scene),
                &wheel_scene,
                true,
                base,
                CarSpec::default(),
                1000.0,
            )
        };
        app.world_mut().flush();
        app.finish();
        let wheels = app
            .world()
            .entity(car)
            .get::<CarWheels>()
            .expect("spawned car has wheels")
            .entities;
        for parent in std::iter::once(car).chain(wheels) {
            let child = app
                .world_mut()
                .spawn((Transform::default(), Visibility::Inherited))
                .id();
            app.world_mut().entity_mut(parent).add_child(child);
        }
        let expected = base.translation + base.rotation * Vec3::Z * slot_offset(1);
        (app, base.translation, expected)
    }

    fn car_stability_sample(app: &mut App) -> (Vec3, Vec3, f32) {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(&Transform, &Velocity), (With<Car>, With<Player>)>();
        let samples: Vec<(Transform, Vec3)> = query
            .iter(world)
            .map(|(transform, velocity)| (*transform, velocity.linear))
            .collect();
        assert_eq!(samples.len(), 1, "expected exactly one player car");
        let (transform, linear) = samples[0];
        (
            transform.translation,
            transform.rotation * Vec3::Y,
            linear.length(),
        )
    }

    #[test]
    fn welcome_spawn_slot_stays_upright_and_still_for_three_seconds_at_144_fps() {
        const CHECK_FRAMES: usize = 432;
        let mut failures = Vec::new();
        for welcome_frame in 0..=20usize {
            let (mut app, spawn_pos, expected) = welcome_stability_probe_app();
            for _ in 0..welcome_frame {
                app.update();
            }
            app.world_mut()
                .resource_mut::<NetInbox>()
                .0
                .push(ServerMessage::Welcome {
                    id: 1,
                    slot: 1,
                    world_time: 0.0,
                });
            let mut reported = 0usize;
            let mut frame_failures = Vec::new();
            for check in 0..=CHECK_FRAMES {
                app.update();
                let (position, up, speed) = car_stability_sample(&mut app);
                let mut problems = Vec::new();
                if up.y < 0.98 {
                    problems.push(format!("up.y {:.4}", up.y));
                }
                if speed > 2.5 {
                    problems.push(format!("speed {:.3}", speed));
                }
                let dist = position.distance(expected);
                if dist > 0.5 {
                    problems.push(format!(
                        "position {:?} (expected {:?}, dist {:.3}, spawn {:?})",
                        position, expected, dist, spawn_pos
                    ));
                }
                if !problems.is_empty() {
                    if reported < 5 {
                        frame_failures.push(format!(
                            "frame {welcome_frame} check {check}: {}",
                            problems.join(", ")
                        ));
                    }
                    reported += 1;
                }
            }
            if reported > 0 {
                failures.push(format!(
                    "frame {welcome_frame}: {reported} failing frames; first: {}",
                    frame_failures.join(" | ")
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "slot 1 unstable at 144 fps:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn snapshot_pushes_samples_into_existing_remote_buffers() {
        let mut app = remote_test_app();
        push_snapshot(&mut app, 1, 10.0, vec![(2, remote_state(0.0, Body::RaceCar))]);
        push_snapshot(&mut app, 2, 10.5, vec![(2, remote_state(4.0, Body::RaceCar))]);
        let entry = &app.world().resource::<RemotePlayers>().map[&2];
        let mut buffer = PoseBuffer::default();
        buffer.push(crate::remote::PoseSample::from_state(
            10.0,
            &remote_state(0.0, Body::RaceCar),
        ));
        buffer.push(crate::remote::PoseSample::from_state(
            10.5,
            &remote_state(4.0, Body::RaceCar),
        ));
        let mid = entry.buffer.sample(10.25).expect("mid");
        assert!(approx_vec(mid.position, Vec3::new(2.0, 0.0, 0.0)));
    }
}
