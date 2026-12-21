// 오픈월드 멀티플레이 클라이언트: 서버 접속, 내 상태 전송, 다른 플레이어 표시
mod remote;

use bevy::prelude::*;
use bevy_garage_car::{Car, CarRes, CarWheels, Player};
use bevy_garage_net::{
    connection_config, decode, encode, Body, ClientMessage, PlayerId, PlayerState, ServerMessage,
    PROTOCOL_ID, RELIABLE, TICK_HZ, UNRELIABLE,
};
use bevy_garage_world::{
    FootCharacter, SignalClockOffset, VehicleColor, VehicleKind, VehicleModels, LANE_LENGTH,
};
use bevy_rapier3d::prelude::Velocity;
use renet::RenetClient;
use renet_netcode::{generate_random_bytes, ClientAuthentication, NetcodeClientTransport};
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

/// Connects to `server` at startup. Without this plugin the game is single player.
pub struct NetClientPlugin {
    pub server: SocketAddr,
    pub name: String,
}

impl Plugin for NetClientPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(NetConfig {
            server: self.server,
            name: self.name.clone(),
        })
        .init_resource::<NetSession>()
        .init_resource::<NetInbox>()
        .init_resource::<ClockSync>()
        .init_resource::<RemotePlayers>()
        .init_resource::<SignalClockOffset>()
        .add_systems(Startup, net_start_system)
        .add_systems(
            Update,
            (
                net_transport_system,
                net_message_system,
                net_send_state_system,
                interpolate_remote_players_system,
            )
                .chain(),
        )
        .add_systems(Last, net_shutdown_system);
    }
}

#[derive(Resource)]
struct NetConfig {
    server: SocketAddr,
    name: String,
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
        let socket = UdpSocket::bind(bind).map_err(|e| format!("bind {bind}: {e}"))?;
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
            .map_err(|e| format!("netcode transport: {e}"))?;
        Ok(Self { client, transport })
    }
}

#[derive(Resource, Default)]
pub(crate) struct NetSession {
    connected: bool,
    hello_sent: bool,
    my_id: Option<PlayerId>,
    slot_applied: bool,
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

fn net_start_system(mut commands: Commands, config: Res<NetConfig>) {
    match NetConnection::connect(config.server) {
        Ok(connection) => commands.insert_resource(connection),
        Err(error) => eprintln!(
            "net_client: cannot connect to {}: {error}; continuing single player",
            config.server
        ),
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
            .map(|reason| format!("{reason:?}")),
        Err(error) => Some(error.to_string()),
    };
    if let Some(reason) = failure {
        eprintln!(
            "net_client: disconnected from {}: {reason}; continuing single player",
            config.server
        );
        cleanup_disconnected(
            &mut commands,
            &mut session,
            &mut clock_sync,
            &mut clock,
            &mut remotes,
        );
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
        eprintln!(
            "net_client: connection to {} failed: {error}; continuing single player",
            config.server
        );
        cleanup_disconnected(
            &mut commands,
            &mut session,
            &mut clock_sync,
            &mut clock,
            &mut remotes,
        );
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
) {
    session.connected = false;
    session.hello_sent = false;
    session.my_id = None;
    session.slot_applied = false;
    session.last_tick = None;
    session.state_seq = 0;
    session.state_acc = 0.0;
    clock.0 = 0.0;
    clock_sync.reset();
    for (_, entry) in remotes.map.drain() {
        despawn_remote(commands, entry.entity);
    }
    commands.remove_resource::<NetConnection>();
}

#[allow(clippy::too_many_arguments)]
fn net_message_system(
    mut commands: Commands,
    time: Res<Time>,
    config: Res<NetConfig>,
    mut inbox: ResMut<NetInbox>,
    mut session: ResMut<NetSession>,
    mut clock_sync: ResMut<ClockSync>,
    mut clock: ResMut<SignalClockOffset>,
    mut remotes: ResMut<RemotePlayers>,
    car_res: Option<Res<CarRes>>,
    models: Option<Res<VehicleModels>>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut cars: OffsetCarQuery,
    mut other_transforms: Query<&mut Transform, Without<Car>>,
) {
    if !session.connected {
        inbox.0.clear();
        return;
    }
    let messages = std::mem::take(&mut inbox.0);
    for message in messages {
        match message {
            ServerMessage::Welcome {
                id,
                slot,
                world_time,
            } => {
                println!("{}", welcome_line(config.server, slot));
                session.my_id = Some(id);
                if let Some(entry) = remotes.map.remove(&id) {
                    despawn_remote(&mut commands, entry.entity);
                }
                let offset = clock_sync.observe(world_time, time.elapsed_secs_f64());
                clock.0 = offset;
                if !session.slot_applied {
                    session.slot_applied = true;
                    if slot > 0 {
                        apply_spawn_slot(&mut cars, &mut other_transforms, slot);
                    }
                }
            }
            ServerMessage::Joined { .. } => {}
            ServerMessage::Left { id } => {
                if let Some(entry) = remotes.map.remove(&id) {
                    despawn_remote(&mut commands, entry.entity);
                }
            }
            ServerMessage::Snapshot {
                tick,
                world_time,
                players,
            } => {
                if !accept_tick(&mut session.last_tick, tick) {
                    continue;
                }
                let offset = clock_sync.observe(world_time, time.elapsed_secs_f64());
                clock.0 = offset;
                let my_id = session.my_id;
                apply_snapshot(
                    &mut commands,
                    my_id,
                    world_time,
                    &players,
                    &mut remotes,
                    car_res.as_deref(),
                    models.as_deref(),
                    &mut meshes,
                    &mut materials,
                );
            }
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

fn apply_spawn_slot(
    cars: &mut OffsetCarQuery,
    other_transforms: &mut Query<&mut Transform, Without<Car>>,
    slot: u8,
) {
    let offset = slot_offset(slot);
    if offset == 0.0 {
        return;
    }
    let Ok((mut transform, wheels)) = cars.single_mut() else {
        return;
    };
    let displacement = transform.rotation * Vec3::Z * offset;
    transform.translation += displacement;
    if let Some(wheels) = wheels {
        for &wheel in &wheels.entities {
            if let Ok(mut wheel_transform) = other_transforms.get_mut(wheel) {
                wheel_transform.translation += displacement;
            }
        }
    }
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
    (&'static mut Transform, Option<&'static CarWheels>),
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

    fn approx_vec(a: Vec3, b: Vec3) -> bool {
        a.abs_diff_eq(b, 1e-4)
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
            .init_resource::<NetInbox>()
            .init_resource::<ClockSync>()
            .init_resource::<SignalClockOffset>()
            .init_resource::<RemotePlayers>()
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

    #[test]
    fn welcome_moves_car_and_all_four_wheels_once() {
        let mut app = remote_test_app();
        let wheel_entities: Vec<Entity> = (0..4)
            .map(|i| {
                app.world_mut()
                    .spawn(Transform::from_xyz(i as f32, 0.4, 0.0))
                    .id()
            })
            .collect();
        let wheel_transforms: Vec<Transform> = wheel_entities
            .iter()
            .map(|e| *app.world().entity(*e).get::<Transform>().unwrap())
            .collect();
        let car = app
            .world_mut()
            .spawn((
                Player,
                Car::default(),
                CarWheels::new([
                    wheel_entities[0],
                    wheel_entities[1],
                    wheel_entities[2],
                    wheel_entities[3],
                ]),
                Transform::from_xyz(0.0, 0.41, 0.0),
            ))
            .id();

        app.world_mut()
            .resource_mut::<NetInbox>()
            .0
            .push(ServerMessage::Welcome {
                id: 1,
                slot: 2,
                world_time: 5.0,
            });
        app.update();

        let expected = Vec3::new(0.0, 0.0, 14.0);
        assert!(approx_vec(
            app.world().entity(car).get::<Transform>().unwrap().translation,
            Vec3::new(0.0, 0.41, 0.0) + expected
        ));
        for (entity, before) in wheel_entities.iter().zip(wheel_transforms.iter()) {
            assert!(approx_vec(
                app.world().entity(*entity).get::<Transform>().unwrap().translation,
                before.translation + expected
            ));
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
        assert!(approx_vec(
            app.world().entity(car).get::<Transform>().unwrap().translation,
            Vec3::new(0.0, 0.41, 14.0)
        ));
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
