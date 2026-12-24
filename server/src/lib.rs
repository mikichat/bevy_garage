// 오픈월드 멀티플레이 전용 서버: 접속 관리, 상태 검증, 스냅샷 방송
use std::{
    collections::HashMap,
    error::Error,
    net::{SocketAddr, UdpSocket},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bevy::math::{Quat, Vec3};
use bevy_garage_net::{
    connection_config, decode, encode, Body, ClientMessage, NpcId, ParkedCarId, PlayerId,
    PlayerState, ServerMessage, MAX_NAME_CHARS, NPC_HZ, PARKED_CAR_KINDS, PROTOCOL_ID,
    RACE_CAR_KIND, RELIABLE, TICK_HZ, UNRELIABLE, VEHICLE_COLORS, VEHICLE_KINDS,
};
use bevy_garage_world::{NpcSim, NpcSimPlayer};
use renet::{ClientId, RenetServer, ServerEvent};

pub mod local;
pub mod npc;
pub mod parked;
pub use local::LocalServer;
use renet_netcode::{NetcodeServerTransport, ServerAuthentication, ServerConfig as NetcodeConfig};

pub const MAX_PLAYERS: usize = 64;
const MAX_BAD_MESSAGES: u32 = 100;
const MAX_MESSAGES_PER_CLIENT_PER_TICK: usize = 32;
const MAX_TRANSPORT_RETRIES: usize = 64;
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SPEED_MPS: f32 = 120.0;
const MOVE_MARGIN_M: f32 = 10.0;
const WORLD_LIMIT_XZ: f32 = 1700.0;
const WORLD_MIN_Y: f32 = -50.0;
const WORLD_MAX_Y: f32 = 200.0;
const QUAT_NORM_TOLERANCE: f32 = 0.05;
/// A park request must be horizontally within this distance of the player's
/// latest approved state, covering one state interval's driving plus latency.
pub const PARK_CAR_MOVE_MARGIN_M: f32 = 12.0;

pub struct ServerConfig {
    /// Port 0 picks a free port; read it back with `GameServer::local_addr`.
    pub bind: SocketAddr,
    pub max_players: usize,
}

/// Entry/exit notices for the binary to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Activity {
    Joined { id: PlayerId, slot: u8, name: String },
    Left { id: PlayerId },
}

pub struct GameServer {
    renet: RenetServer,
    transport: NetcodeServerTransport,
    local_addr: SocketAddr,
    world_time: Duration,
    snapshot_timer: f64,
    snapshot_tick: u32,
    clients: HashMap<ClientId, Client>,
    activity: Vec<Activity>,
    npc_sim: NpcSim,
    npc_timer: f64,
    parked: parked::ParkedStore,
}

struct Client {
    player: Option<Player>,
    bad_messages: u32,
    connected_at: Duration,
}

struct Player {
    id: PlayerId,
    name: String,
    slot: u8,
    last_seq: Option<u32>,
    last_state: Option<PlayerState>,
    last_state_time: Duration,
}

impl GameServer {
    pub fn new(config: ServerConfig) -> Result<Self, Box<dyn Error>> {
        if config.max_players == 0 || config.max_players > MAX_PLAYERS {
            return Err(format!("max_players must be in 1..={MAX_PLAYERS}").into());
        }

        let socket = UdpSocket::bind(config.bind)?;
        let local_addr = socket.local_addr()?;
        let current_time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
        let netcode_config = NetcodeConfig {
            current_time,
            max_clients: config.max_players,
            protocol_id: PROTOCOL_ID,
            public_addresses: vec![local_addr],
            authentication: ServerAuthentication::Unsecure,
        };
        let transport = NetcodeServerTransport::new(netcode_config, socket)?;
        let renet = RenetServer::new(connection_config());

        Ok(Self {
            renet,
            transport,
            local_addr,
            world_time: Duration::ZERO,
            snapshot_timer: 0.0,
            snapshot_tick: 0,
            clients: HashMap::new(),
            activity: Vec::new(),
            npc_sim: NpcSim::new(),
            npc_timer: 0.0,
            parked: parked::ParkedStore::new(),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Players that completed `Hello`.
    pub fn player_count(&self) -> usize {
        self.clients.values().filter(|client| client.player.is_some()).count()
    }

    /// Drains join/leave notices accumulated since the last call.
    pub fn take_activity(&mut self) -> Vec<Activity> {
        std::mem::take(&mut self.activity)
    }

    /// Advances the server by `dt`: receives, validates, broadcasts, sends.
    pub fn tick(&mut self, dt: Duration) -> Result<(), Box<dyn Error>> {
        self.world_time = self.world_time.saturating_add(dt);
        self.renet.update(dt);
        self.update_transport(dt);

        self.handle_events();

        for client_id in self.renet.clients_id() {
            if self.clients.contains_key(&client_id) {
                self.process_client_messages(client_id);
            }
        }
        self.expire_pending_clients();
        self.step_npcs(dt);

        const EPSILON_SECS: f64 = 1e-9;
        let interval = 1.0 / f64::from(TICK_HZ);
        self.snapshot_timer += dt.as_secs_f64();
        if self.snapshot_timer + EPSILON_SECS >= interval {
            self.snapshot_timer = (self.snapshot_timer - interval).max(0.0);
            if self.snapshot_timer + EPSILON_SECS >= interval {
                // Do not burst snapshots after a long stall.
                self.snapshot_timer = 0.0;
            }
            self.send_snapshot();
        }

        let npc_interval = 1.0 / f64::from(NPC_HZ);
        self.npc_timer += dt.as_secs_f64();
        if self.npc_timer + EPSILON_SECS >= npc_interval {
            self.npc_timer = (self.npc_timer - npc_interval).max(0.0);
            if self.npc_timer + EPSILON_SECS >= npc_interval {
                // Do not burst NPC updates after a long stall.
                self.npc_timer = 0.0;
            }
            self.send_npcs();
        }

        self.transport.send_packets(&mut self.renet);
        Ok(())
    }

    /// Drains transport work even when one datagram fails to receive (Windows rejects
    /// datagrams larger than the 1400-byte buffer). Retries use a zero duration so the
    /// netcode clock, timeouts, keepalives and duplicate disconnects are not advanced
    /// again, and the log stays at most one line per tick.
    fn update_transport(&mut self, dt: Duration) {
        let mut first_error: Option<String> = None;
        let mut step = dt;
        let mut retries = 0;
        loop {
            match self.transport.update(step, &mut self.renet) {
                Ok(()) => break,
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err.to_string());
                    }
                    if retries >= MAX_TRANSPORT_RETRIES {
                        break;
                    }
                    retries += 1;
                    step = Duration::ZERO;
                }
            }
        }
        if let Some(error) = first_error {
            eprintln!("transport error: {error} (retries: {retries})");
        }
    }

    fn handle_events(&mut self) {
        while let Some(event) = self.renet.get_event() {
            match event {
                ServerEvent::ClientConnected { client_id } => {
                    self.clients.insert(
                        client_id,
                        Client {
                            player: None,
                            bad_messages: 0,
                            connected_at: self.world_time,
                        },
                    );
                }
                ServerEvent::ClientDisconnected { client_id, .. } => {
                    if let Some(client) = self.clients.remove(&client_id) {
                        if let Some(player) = client.player {
                            let message = encode(&ServerMessage::Left { id: player.id });
                            self.send_to_joined_except(client_id, RELIABLE.into(), message);
                            self.activity.push(Activity::Left { id: player.id });
                        }
                    }
                }
            }
        }
    }

    fn expire_pending_clients(&mut self) {
        let expired: Vec<ClientId> = self
            .clients
            .iter()
            .filter(|(_, client)| {
                client.player.is_none()
                    && self.world_time.saturating_sub(client.connected_at) >= HELLO_TIMEOUT
            })
            .map(|(client_id, _)| *client_id)
            .collect();
        for client_id in expired {
            if self.renet.is_connected(client_id) {
                self.renet.disconnect(client_id);
            }
        }
    }

    fn process_client_messages(&mut self, client_id: ClientId) {
        let mut messages = Vec::new();
        let channels: [u8; 2] = [RELIABLE.into(), UNRELIABLE.into()];
        for channel in channels {
            while messages.len() < MAX_MESSAGES_PER_CLIENT_PER_TICK {
                match self.renet.receive_message(client_id, channel) {
                    Some(bytes) => messages.push(bytes),
                    None => break,
                }
            }
        }

        let mut newest_state: Option<(u32, PlayerState)> = None;
        for bytes in messages {
            if !self.renet.is_connected(client_id) {
                break;
            }
            match decode::<ClientMessage>(&bytes) {
                Some(ClientMessage::Hello { name }) => self.handle_hello(client_id, &name),
                Some(ClientMessage::State { seq, state }) => {
                    self.stage_state(client_id, seq, &state, &mut newest_state);
                }
                Some(ClientMessage::HijackNpc { id }) => self.handle_hijack(client_id, id),
                Some(ClientMessage::ParkCar {
                    request_id,
                    kind,
                    color,
                    position,
                    rotation,
                }) => self.handle_park_car(
                    client_id,
                    request_id,
                    kind,
                    color,
                    position,
                    rotation,
                ),
                Some(ClientMessage::EnterParkedCar { id }) => {
                    self.handle_enter_parked_car(client_id, id);
                }
                None => self.record_bad_message(client_id),
            }
        }
        if let Some((seq, state)) = newest_state {
            if self.renet.is_connected(client_id) {
                self.apply_state(client_id, seq, state);
            }
        }
    }

    fn record_bad_message(&mut self, client_id: ClientId) {
        let Some(client) = self.clients.get_mut(&client_id) else {
            return;
        };
        client.bad_messages += 1;
        if client.bad_messages >= MAX_BAD_MESSAGES {
            self.renet.disconnect(client_id);
        }
    }

    fn handle_hello(&mut self, client_id: ClientId, raw_name: &str) {
        let Some(client) = self.clients.get(&client_id) else {
            return;
        };
        if client.player.is_some() {
            return;
        }

        let id: PlayerId = client_id;
        let name = sanitize_name(raw_name);
        let slot = self.lowest_free_slot();
        let world_time = self.world_time.as_secs_f64();

        let mut existing: Vec<(PlayerId, String, u8)> = self
            .clients
            .values()
            .filter_map(|client| {
                client
                    .player
                    .as_ref()
                    .map(|player| (player.id, player.name.clone(), player.slot))
            })
            .collect();
        existing.sort_by_key(|(_, _, slot)| *slot);

        let welcome = encode(&ServerMessage::Welcome { id, slot, world_time });
        self.renet.send_message(client_id, RELIABLE, welcome);
        for (existing_id, existing_name, _) in existing {
            let joined = encode(&ServerMessage::Joined {
                id: existing_id,
                name: existing_name,
            });
            self.renet.send_message(client_id, RELIABLE, joined);
        }

        for message in parked::encode_parked_messages(&self.parked.states()) {
            self.renet.send_message(client_id, RELIABLE, message);
        }

        let client = self.clients.get_mut(&client_id).expect("client exists");
        client.player = Some(Player {
            id,
            name: name.clone(),
            slot,
            last_seq: None,
            last_state: None,
            last_state_time: self.world_time,
        });

        let joined = encode(&ServerMessage::Joined {
            id,
            name: name.clone(),
        });
        self.send_to_joined_except(client_id, RELIABLE.into(), joined);
        self.activity.push(Activity::Joined { id, slot, name });
    }

    /// Keeps only the newest state that validates against the previous tick's anchor.
    fn stage_state(
        &self,
        client_id: ClientId,
        seq: u32,
        state: &PlayerState,
        newest: &mut Option<(u32, PlayerState)>,
    ) {
        if let Some((staged_seq, _)) = newest {
            if !is_fresh_seq(seq, Some(*staged_seq)) {
                return;
            }
        }
        let Some(client) = self.clients.get(&client_id) else {
            return;
        };
        let Some(player) = client.player.as_ref() else {
            return;
        };
        let last_approved = player
            .last_state
            .as_ref()
            .map(|state| (state.position, player.last_state_time));
        let Some(normalized) = validate_state(state, seq, player.last_seq, last_approved, self.world_time) else {
            return;
        };
        *newest = Some((seq, normalized));
    }

    fn apply_state(&mut self, client_id: ClientId, seq: u32, state: PlayerState) {
        let Some(client) = self.clients.get_mut(&client_id) else {
            return;
        };
        let Some(player) = client.player.as_mut() else {
            return;
        };
        player.last_seq = Some(seq);
        player.last_state = Some(state);
        player.last_state_time = self.world_time;
    }

    /// NPCs are simulated for every tick, so players' latest states drive traffic.
    /// A long stall is split into at most MAX_NPC_STEPS_PER_TICK substeps ending at
    /// the current `world_time`: signals inside the simulation then line up with
    /// the `world_time` clients receive in Snapshot, and beyond the cap the oldest
    /// time is dropped instead of jumping the simulation in one huge step.
    fn step_npcs(&mut self, dt: Duration) {
        let mut players: Vec<(u64, NpcSimPlayer)> = self
            .clients
            .values()
            .filter_map(|client| {
                let player = client.player.as_ref()?;
                let state = player.last_state?;
                Some((player.id, npc::sim_player(&state)))
            })
            .collect();
        players.sort_by_key(|(id, _)| *id);

        let (steps, step_dt) = npc::step_plan(dt);
        let span_secs = f64::from(step_dt) * steps as f64;
        let end_time = self.world_time.as_secs_f64();
        let start_time = (end_time - span_secs).max(0.0);
        for step in 1..=steps {
            let world_time = if step == steps {
                end_time
            } else {
                start_time + span_secs * (step as f64 / steps as f64)
            };
            self.npc_sim.step(step_dt, world_time, &players);
        }
    }

    /// Sends each joined, positioned player the NPCs within the view radius at
    /// NPC_HZ. Messages stay under NPC_MESSAGE_MAX_BYTES and ride UNRELIABLE
    /// after snapshots, so a busy NPC scene cannot crowd out Snapshot delivery.
    fn send_npcs(&mut self) {
        let world_time = self.world_time.as_secs_f64();
        let cars = self.npc_sim.cars();
        let peds = self.npc_sim.peds();
        if cars.is_empty() && peds.is_empty() {
            return;
        }
        let targets: Vec<(ClientId, [f32; 3])> = self
            .clients
            .iter()
            .filter_map(|(client_id, client)| {
                let player = client.player.as_ref()?;
                let state = player.last_state?;
                Some((*client_id, state.position))
            })
            .collect();
        for (client_id, position) in targets {
            for message in npc::npc_messages_for_player(world_time, position, &cars, &peds) {
                self.renet.send_message(client_id, UNRELIABLE, message);
            }
        }
    }

    /// Removes a hijacked NPC car and tells everyone. Every rejection is silent
    /// to the client but counts toward its bad-message budget.
    fn handle_hijack(&mut self, client_id: ClientId, id: NpcId) {
        let Some(state) = self
            .clients
            .get(&client_id)
            .and_then(|client| client.player.as_ref())
            .and_then(|player| player.last_state)
        else {
            self.record_bad_message(client_id);
            return;
        };
        let Some(pose) = self.npc_sim.car(id) else {
            self.record_bad_message(client_id);
            return;
        };
        // The client checks ENTER_RANGE to the car body; the server allows the
        // same body distance plus room for a slightly stale player state, and
        // still accepts the moment right after hijacking when the client's
        // position has already moved onto the car center.
        if !npc::hijack_in_range(state.position, &pose) {
            self.record_bad_message(client_id);
            return;
        }
        if !self.npc_sim.remove_car(id) {
            self.record_bad_message(client_id);
            return;
        }
        let message = encode(&ServerMessage::NpcRemoved { id });
        let targets: Vec<ClientId> = self
            .clients
            .iter()
            .filter_map(|(id, client)| client.player.is_some().then_some(*id))
            .collect();
        for target in targets {
            self.renet.send_message(target, RELIABLE, message.clone());
        }
    }

    /// Registers a car the sender left parked. Validation failures count toward
    /// the client's bad-message budget and are answered with ParkCarRejected.
    /// Capacity limits evict the oldest evictable cars (never one with a player
    /// nearby) and broadcast ParkedCarRemoved before the new car is announced.
    fn handle_park_car(
        &mut self,
        client_id: ClientId,
        request_id: u32,
        kind: u8,
        color: u8,
        position: [f32; 3],
        rotation: [f32; 4],
    ) {
        let Some((owner, player_position)) = self
            .clients
            .get(&client_id)
            .and_then(|client| client.player.as_ref())
            .and_then(|player| player.last_state.map(|state| (player.id, state.position)))
        else {
            self.record_bad_message(client_id);
            self.send_reliable_to(client_id, ServerMessage::ParkCarRejected { request_id });
            return;
        };
        let Some(pose) =
            validate_parked_car(kind, color, position, rotation, player_position)
        else {
            self.record_bad_message(client_id);
            self.send_reliable_to(client_id, ServerMessage::ParkCarRejected { request_id });
            return;
        };
        let players = self.players_positions();
        let Ok(insert) = self.parked.insert(owner, pose, &players) else {
            self.send_reliable_to(client_id, ServerMessage::ParkCarRejected { request_id });
            return;
        };
        for id in insert.evicted {
            self.npc_sim.remove_parked_car(id);
            self.broadcast_reliable(ServerMessage::ParkedCarRemoved { id });
        }
        self.npc_sim
            .add_parked_car(insert.car.id, npc::sim_parked_car(&insert.car));
        self.send_reliable_to(
            client_id,
            ServerMessage::ParkedCarRegistered {
                request_id,
                car: insert.car,
            },
        );
        let added = encode(&ServerMessage::ParkedCarAdded { car: insert.car });
        self.send_to_joined_except(client_id, RELIABLE.into(), added);
    }

    /// First valid enter request wins: the car leaves the parked list at once
    /// and the requester gets the accepted result. Other joined clients get
    /// ParkedCarRemoved. Every rejection leaves the player without a car so the
    /// client returns it to the walking state.
    fn handle_enter_parked_car(&mut self, client_id: ClientId, id: ParkedCarId) {
        let Some(player_position) = self
            .clients
            .get(&client_id)
            .and_then(|client| client.player.as_ref())
            .and_then(|player| player.last_state.map(|state| state.position))
        else {
            self.record_bad_message(client_id);
            self.send_reliable_to(
                client_id,
                ServerMessage::ParkedCarEnterResult {
                    id,
                    accepted: false,
                },
            );
            return;
        };
        let Some(car) = self.parked.get(id).map(|car| car.state) else {
            self.record_bad_message(client_id);
            self.send_reliable_to(
                client_id,
                ServerMessage::ParkedCarEnterResult {
                    id,
                    accepted: false,
                },
            );
            return;
        };
        if !npc::parked_enter_in_range(player_position, &car) {
            self.record_bad_message(client_id);
            self.send_reliable_to(
                client_id,
                ServerMessage::ParkedCarEnterResult {
                    id,
                    accepted: false,
                },
            );
            return;
        }
        self.parked.remove(id);
        self.npc_sim.remove_parked_car(id);
        self.send_reliable_to(
            client_id,
            ServerMessage::ParkedCarEnterResult {
                id,
                accepted: true,
            },
        );
        let removed = encode(&ServerMessage::ParkedCarRemoved { id });
        self.send_to_joined_except(client_id, RELIABLE.into(), removed);
    }

    fn players_positions(&self) -> Vec<[f32; 3]> {
        self.clients
            .values()
            .filter_map(|client| {
                let player = client.player.as_ref()?;
                player.last_state.map(|state| state.position)
            })
            .collect()
    }

    fn send_reliable_to(&mut self, client_id: ClientId, message: ServerMessage) {
        self.renet
            .send_message(client_id, RELIABLE, encode(&message));
    }

    fn broadcast_reliable(&mut self, message: ServerMessage) {
        let bytes = encode(&message);
        let targets: Vec<ClientId> = self
            .clients
            .iter()
            .filter_map(|(id, client)| client.player.is_some().then_some(*id))
            .collect();
        for target in targets {
            self.renet.send_message(target, RELIABLE, bytes.clone());
        }
    }

    fn send_snapshot(&mut self) {
        let mut players: Vec<(PlayerId, PlayerState)> = self
            .clients
            .values()
            .filter_map(|client| {
                let player = client.player.as_ref()?;
                Some((player.id, player.last_state?))
            })
            .collect();
        players.sort_by_key(|(id, _)| *id);

        self.snapshot_tick = self.snapshot_tick.wrapping_add(1);
        let message = encode(&ServerMessage::Snapshot {
            tick: self.snapshot_tick,
            world_time: self.world_time.as_secs_f64(),
            players,
        });

        let joined: Vec<ClientId> = self
            .clients
            .iter()
            .filter_map(|(id, client)| client.player.is_some().then_some(*id))
            .collect();
        for client_id in joined {
            self.renet.send_message(client_id, UNRELIABLE, message.clone());
        }
    }

    fn send_to_joined_except(&mut self, except: ClientId, channel: u8, message: Vec<u8>) {
        let targets: Vec<ClientId> = self
            .clients
            .iter()
            .filter(|(id, client)| **id != except && client.player.is_some())
            .map(|(id, _)| *id)
            .collect();
        for client_id in targets {
            self.renet.send_message(client_id, channel, message.clone());
        }
    }

    fn lowest_free_slot(&self) -> u8 {
        for slot in 0..=u8::MAX {
            let taken = self
                .clients
                .values()
                .any(|client| client.player.as_ref().is_some_and(|player| player.slot == slot));
            if !taken {
                return slot;
            }
        }
        u8::MAX
    }
}

/// Runs the fixed-tick server loop shared by the standalone binary and
/// `LocalServer`. Returns once `stop` is true. Join and leave notices go to
/// `on_activity`, and `on_tick` runs after every tick with the updated server.
pub fn run_tick_loop(
    server: &mut GameServer,
    stop: impl Fn() -> bool,
    mut on_activity: impl FnMut(Activity),
    mut on_tick: impl FnMut(&GameServer),
) {
    let tick = Duration::from_secs_f64(1.0 / f64::from(TICK_HZ));
    let mut last_tick = Instant::now();
    let mut next_tick = last_tick + tick;
    loop {
        if stop() {
            return;
        }
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(last_tick);
        last_tick = now;
        if let Err(err) = server.tick(elapsed) {
            eprintln!("tick error: {err}");
        }
        for activity in server.take_activity() {
            on_activity(activity);
        }
        on_tick(server);
        loop {
            if stop() {
                return;
            }
            let now = Instant::now();
            if now >= next_tick {
                break;
            }
            let remaining = next_tick - now;
            thread::sleep(remaining.min(Duration::from_millis(5)));
        }
        let after_sleep = Instant::now();
        next_tick += tick;
        if next_tick <= after_sleep {
            // Skip missed ticks after a long stall instead of bursting them.
            next_tick = after_sleep + tick;
        }
    }
}

/// Strips control characters, trims outer whitespace, and truncates to `MAX_NAME_CHARS`.
pub fn sanitize_name(raw: &str) -> String {
    let cleaned: String = raw.chars().filter(|c| !c.is_control()).collect();
    let name: String = cleaned.trim().chars().take(MAX_NAME_CHARS).collect();
    if name.is_empty() {
        "Player".to_string()
    } else {
        name
    }
}

/// Rejects equal or older sequence numbers, accounting for wraparound.
pub fn is_fresh_seq(seq: u32, last_seq: Option<u32>) -> bool {
    match last_seq {
        None => true,
        Some(last) => {
            let diff = seq.wrapping_sub(last);
            diff != 0 && diff < u32::MAX / 2
        }
    }
}

/// Stateless state checks; returns the state with its rotation normalized.
pub fn validate_and_normalize(state: &PlayerState) -> Option<PlayerState> {
    let position = state.position;
    let rotation = state.rotation;
    let velocity = state.velocity;
    if !position.iter().all(|v| v.is_finite())
        || !rotation.iter().all(|v| v.is_finite())
        || !velocity.iter().all(|v| v.is_finite())
    {
        return None;
    }
    if position[0].abs() > WORLD_LIMIT_XZ
        || position[2].abs() > WORLD_LIMIT_XZ
        || !(WORLD_MIN_Y..=WORLD_MAX_Y).contains(&position[1])
    {
        return None;
    }
    let norm = rotation.iter().map(|v| v * v).sum::<f32>().sqrt();
    if (norm - 1.0).abs() > QUAT_NORM_TOLERANCE {
        return None;
    }
    let normalized_rotation = [
        rotation[0] / norm,
        rotation[1] / norm,
        rotation[2] / norm,
        rotation[3] / norm,
    ];
    let speed = velocity.iter().map(|v| v * v).sum::<f32>().sqrt();
    if speed > MAX_SPEED_MPS {
        return None;
    }
    if let Body::Vehicle { kind, .. } = state.body {
        if kind >= VEHICLE_KINDS {
            return None;
        }
    }
    Some(PlayerState {
        position,
        rotation: normalized_rotation,
        velocity,
        body: state.body,
    })
}

/// Validates a client's ParkCar request: finite bounded position, unit-ish
/// rotation, valid parked kind/color indices, and a position near the player's
/// latest server state. Returns the quantized server pose.
pub fn validate_parked_car(
    kind: u8,
    color: u8,
    position: [f32; 3],
    rotation: [f32; 4],
    near_position: [f32; 3],
) -> Option<parked::ParkedPose> {
    if kind >= PARKED_CAR_KINDS || color >= VEHICLE_COLORS {
        return None;
    }
    if !position.iter().all(|value| value.is_finite())
        || !rotation.iter().all(|value| value.is_finite())
        || !near_position.iter().all(|value| value.is_finite())
    {
        return None;
    }
    if position[0].abs() > WORLD_LIMIT_XZ
        || position[2].abs() > WORLD_LIMIT_XZ
        || !(WORLD_MIN_Y..=WORLD_MAX_Y).contains(&position[1])
    {
        return None;
    }
    let norm = rotation.iter().map(|value| value * value).sum::<f32>().sqrt();
    if (norm - 1.0).abs() > QUAT_NORM_TOLERANCE {
        return None;
    }
    let rotation = Quat::from_xyzw(
        rotation[0] / norm,
        rotation[1] / norm,
        rotation[2] / norm,
        rotation[3] / norm,
    );
    let forward = rotation * Vec3::Z;
    let yaw = forward.x.atan2(forward.z);
    let dx = f64::from(position[0]) - f64::from(near_position[0]);
    let dz = f64::from(position[2]) - f64::from(near_position[2]);
    if (dx * dx + dz * dz).sqrt() > f64::from(PARK_CAR_MOVE_MARGIN_M) {
        return None;
    }
    Some(parked::ParkedPose {
        kind,
        color: if kind == RACE_CAR_KIND { 0 } else { color },
        xz_cm: [npc::quantize_cm(position[0]), npc::quantize_cm(position[2])],
        yaw: npc::quantize_yaw(yaw),
    })
}

/// Checks movement from the last approved position against elapsed server time.
pub fn travel_allowed(last: [f32; 3], next: [f32; 3], elapsed: Duration) -> bool {
    let dx = f64::from(next[0]) - f64::from(last[0]);
    let dy = f64::from(next[1]) - f64::from(last[1]);
    let dz = f64::from(next[2]) - f64::from(last[2]);
    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
    let allowed = elapsed.as_secs_f64() * f64::from(MAX_SPEED_MPS) + f64::from(MOVE_MARGIN_M);
    distance <= allowed
}

/// Full rule check: fresh sequence, valid state, and plausible movement.
pub fn validate_state(
    state: &PlayerState,
    seq: u32,
    last_seq: Option<u32>,
    last_approved: Option<([f32; 3], Duration)>,
    now: Duration,
) -> Option<PlayerState> {
    if !is_fresh_seq(seq, last_seq) {
        return None;
    }
    let normalized = validate_and_normalize(state)?;
    if let Some((last_position, last_time)) = last_approved {
        let elapsed = now.saturating_sub(last_time);
        if !travel_allowed(last_position, normalized.position, elapsed) {
            return None;
        }
    }
    Some(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use renet::{DefaultChannel, RenetClient};
    use renet_netcode::{ClientAuthentication, NetcodeClientTransport};
    use std::{
        thread,
        time::Instant,
    };

    fn state_at(position: [f32; 3]) -> PlayerState {
        PlayerState {
            position,
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0, 0.0, 0.0],
            body: Body::Foot,
        }
    }

    struct TestClient {
        renet: RenetClient,
        transport: NetcodeClientTransport,
        messages: Vec<ServerMessage>,
    }

    impl TestClient {
        fn new(server_addr: SocketAddr, client_id: u64) -> Self {
            let renet = RenetClient::new(connection_config());
            let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
            let current_time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            let authentication = ClientAuthentication::Unsecure {
                protocol_id: PROTOCOL_ID,
                client_id,
                server_addr,
                user_data: None,
            };
            let transport = NetcodeClientTransport::new(current_time, authentication, socket).unwrap();
            Self {
                renet,
                transport,
                messages: Vec::new(),
            }
        }

        fn pump(&mut self, dt: Duration) {
            self.renet.update(dt);
            let _ = self.transport.update(dt, &mut self.renet);
            self.collect();
            self.flush();
        }

        fn collect(&mut self) {
            let channels: [u8; 2] = [RELIABLE.into(), UNRELIABLE.into()];
            for channel in channels {
                while let Some(bytes) = self.renet.receive_message(channel) {
                    if let Some(message) = decode::<ServerMessage>(&bytes) {
                        self.messages.push(message);
                    }
                }
            }
        }

        fn send(&mut self, channel: DefaultChannel, message: &ClientMessage) {
            self.renet.send_message(channel, encode(message));
        }

        fn flush(&mut self) {
            let _ = self.transport.send_packets(&mut self.renet);
        }

        fn welcome(&self) -> Option<(PlayerId, u8)> {
            self.messages.iter().find_map(|message| match message {
                ServerMessage::Welcome { id, slot, .. } => Some((*id, *slot)),
                _ => None,
            })
        }
    }

    fn wait_until(
        server: &mut GameServer,
        clients: &mut [TestClient],
        timeout: Duration,
        mut condition: impl FnMut(&GameServer, &[TestClient]) -> bool,
    ) {
        let deadline = Instant::now() + timeout;
        let dt = Duration::from_millis(2);
        loop {
            server.tick(dt).unwrap();
            for client in clients.iter_mut() {
                client.pump(dt);
            }
            if condition(server, clients) {
                return;
            }
            if Instant::now() >= deadline {
                panic!("timed out waiting for condition");
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn has_snapshot_with(client: &TestClient, id: PlayerId, state: PlayerState) -> bool {
        client.messages.iter().any(|message| match message {
            ServerMessage::Snapshot { players, .. } => players
                .iter()
                .any(|(player_id, player_state)| *player_id == id && *player_state == state),
            _ => false,
        })
    }

    #[test]
    fn sanitize_name_cleans_and_limits_input() {
        assert_eq!(sanitize_name("  Alice\t "), "Alice");
        assert_eq!(sanitize_name("A\u{0}\u{1}B"), "AB");
        assert_eq!(sanitize_name("   \u{7}"), "Player");
        assert_eq!(sanitize_name(""), "Player");
        let long = "x".repeat(MAX_NAME_CHARS + 10);
        assert_eq!(sanitize_name(&long).chars().count(), MAX_NAME_CHARS);
        let multibyte = "가".repeat(MAX_NAME_CHARS + 5);
        assert_eq!(sanitize_name(&multibyte).chars().count(), MAX_NAME_CHARS);
        assert_eq!(sanitize_name("  홍길동  "), "홍길동");
    }

    fn korean_name_of_max_length() -> String {
        (0..MAX_NAME_CHARS)
            .map(|index| char::from_u32(0xAC00 + index as u32).expect("hangul syllable"))
            .collect()
    }

    #[test]
    fn korean_name_at_max_length_passes_sanitize_name_unchanged() {
        let name = korean_name_of_max_length();
        assert_eq!(name.chars().count(), MAX_NAME_CHARS);
        assert_eq!(sanitize_name(&name), name);
        assert_eq!(sanitize_name(&format!("  {name}  ")), name);
        let longer = format!("{name}가나다");
        assert_eq!(sanitize_name(&longer), name);
    }

    #[test]
    fn korean_name_survives_hello_and_joined_broadcast() {
        let name = korean_name_of_max_length();
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 501), TestClient::new(addr, 502)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| client.renet.is_connected())
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: name.clone() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        let expected_joined = ServerMessage::Joined {
            id: 501,
            name: name.clone(),
        };
        clients[1].send(RELIABLE, &ClientMessage::Hello { name: "Second".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2
                && clients[1].welcome().is_some()
                && clients[1].messages.contains(&expected_joined)
        });
        let activity = server.take_activity();
        assert!(activity.iter().any(|entry| matches!(
            entry,
            Activity::Joined { id: 501, name: joined, .. } if *joined == name
        )));
        assert!(clients[0].messages.iter().any(|message| matches!(
            message,
            ServerMessage::Joined { id: 502, name: joined } if joined == "Second"
        )));
    }

    #[test]
    fn stale_and_equal_seqs_are_ignored() {
        assert!(is_fresh_seq(0, None));
        assert!(is_fresh_seq(2, Some(1)));
        assert!(!is_fresh_seq(1, Some(1)));
        assert!(!is_fresh_seq(0, Some(1)));
        assert!(is_fresh_seq(0, Some(u32::MAX)));

        let state = state_at([0.0, 0.0, 0.0]);
        let now = Duration::from_secs(1);
        assert!(validate_state(&state, 1, Some(1), None, now).is_none());
        assert!(validate_state(&state, 0, Some(1), None, now).is_none());
        assert!(validate_state(&state, 2, Some(1), None, now).is_some());
    }

    #[test]
    fn stateless_rules_reject_bad_states() {
        let valid = state_at([1.0, 2.0, 3.0]);
        assert_eq!(validate_and_normalize(&valid), Some(valid));

        let mut nan_pos = valid;
        nan_pos.position[0] = f32::NAN;
        assert!(validate_and_normalize(&nan_pos).is_none());

        let mut inf_vel = valid;
        inf_vel.velocity[1] = f32::INFINITY;
        assert!(validate_and_normalize(&inf_vel).is_none());

        let mut nan_rot = valid;
        nan_rot.rotation[3] = f32::NAN;
        assert!(validate_and_normalize(&nan_rot).is_none());

        for position in [
            [1700.1, 0.0, 0.0],
            [-1700.1, 0.0, 0.0],
            [0.0, 0.0, 1700.1],
            [0.0, 0.0, -1700.1],
            [0.0, -50.1, 0.0],
            [0.0, 200.1, 0.0],
        ] {
            let mut state = valid;
            state.position = position;
            assert!(validate_and_normalize(&state).is_none(), "position {position:?}");
        }
        let mut edge = valid;
        edge.position = [1700.0, 200.0, -1700.0];
        assert!(validate_and_normalize(&edge).is_some());
        edge.position = [0.0, -50.0, 0.0];
        assert!(validate_and_normalize(&edge).is_some());

        let mut fast = valid;
        fast.velocity = [120.0, 0.0, 0.0];
        assert!(validate_and_normalize(&fast).is_some());
        fast.velocity = [121.0, 0.0, 0.0];
        assert!(validate_and_normalize(&fast).is_none());

        let mut checked = valid;
        checked.body = Body::Vehicle {
            kind: VEHICLE_KINDS - 1,
            color: 0,
        };
        assert!(validate_and_normalize(&checked).is_some());
        checked.body = Body::Vehicle {
            kind: VEHICLE_KINDS,
            color: 0,
        };
        assert!(validate_and_normalize(&checked).is_none());
    }

    #[test]
    fn rotation_tolerates_small_error_and_is_normalized() {
        let mut state = state_at([0.0, 0.0, 0.0]);
        state.rotation = [0.0, 0.0, 0.0, 1.02];
        let normalized = validate_and_normalize(&state).unwrap();
        let norm = normalized.rotation.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((normalized.rotation[3] - 1.0).abs() < 1e-4);

        state.rotation = [0.0, 0.0, 0.0, 0.0];
        assert!(validate_and_normalize(&state).is_none());
        state.rotation = [0.0, 0.0, 0.0, 2.0];
        assert!(validate_and_normalize(&state).is_none());
    }

    #[test]
    fn travel_limit_grows_with_elapsed_time() {
        let last = [0.0, 0.0, 0.0];
        assert!(travel_allowed(last, [10.0, 0.0, 0.0], Duration::ZERO));
        assert!(!travel_allowed(last, [10.1, 0.0, 0.0], Duration::ZERO));
        assert!(travel_allowed(last, [130.0, 0.0, 0.0], Duration::from_secs(1)));
        assert!(!travel_allowed(last, [130.1, 0.0, 0.0], Duration::from_secs(1)));

        let teleport = state_at([900.0, 0.0, 900.0]);
        let start = Duration::from_secs(2);
        assert!(validate_state(&teleport, 2, Some(1), Some(([0.0, 0.0, 0.0], start)), start + Duration::from_secs(1)).is_none());
        let later = start + Duration::from_secs(20);
        assert!(validate_state(&teleport, 2, Some(1), Some(([0.0, 0.0, 0.0], start)), later).is_some());
    }

    #[test]
    fn join_snapshot_and_leave_flow() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        assert_ne!(server.local_addr().port(), 0);
        let addr = server.local_addr();

        let mut clients = vec![TestClient::new(addr, 101), TestClient::new(addr, 202)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| client.renet.is_connected())
        });
        assert_eq!(server.player_count(), 0);

        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "  Alice\t ".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        let (id_a, slot_a) = clients[0].welcome().unwrap();
        assert_eq!(id_a, 101);
        assert_eq!(slot_a, 0);
        let welcome = clients[0].messages.iter().find_map(|message| match message {
            ServerMessage::Welcome { world_time, .. } => Some(*world_time),
            _ => None,
        });
        assert!(welcome.is_some_and(|t| t.is_finite() && t >= 0.0));

        clients[1].send(RELIABLE, &ClientMessage::Hello { name: "Bob".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2 && clients[1].welcome().is_some()
        });
        assert_eq!(clients[1].welcome(), Some((202, 1)));
        assert!(clients[1].messages.contains(&ServerMessage::Joined {
            id: 101,
            name: "Alice".to_string(),
        }));
        assert!(clients[0].messages.contains(&ServerMessage::Joined {
            id: 202,
            name: "Bob".to_string(),
        }));
        assert!(!clients[1].messages.contains(&ServerMessage::Joined {
            id: 202,
            name: "Bob".to_string(),
        }));
        let activity = server.take_activity();
        assert_eq!(activity.len(), 2);
        assert!(activity.contains(&Activity::Joined {
            id: 101,
            slot: 0,
            name: "Alice".to_string(),
        }));
        assert!(activity.contains(&Activity::Joined {
            id: 202,
            slot: 1,
            name: "Bob".to_string(),
        }));

        let dt = Duration::from_millis(2);
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Mallory".to_string() });
        for _ in 0..20 {
            server.tick(dt).unwrap();
            for client in clients.iter_mut() {
                client.pump(dt);
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(server.player_count(), 2);
        assert!(server.take_activity().is_empty());
        let welcomes = clients[0]
            .messages
            .iter()
            .filter(|message| matches!(message, ServerMessage::Welcome { .. }))
            .count();
        assert_eq!(welcomes, 1);
        assert!(clients[1]
            .messages
            .iter()
            .all(|message| !matches!(message, ServerMessage::Joined { name, .. } if name.as_str() == "Mallory")));

        let state = state_at([10.0, 1.0, 10.0]);
        clients[0].send(UNRELIABLE, &ClientMessage::State { seq: 1, state });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| has_snapshot_with(client, 101, state))
        });
        assert!(clients[0].messages.iter().any(|message| match message {
            ServerMessage::Snapshot { players, .. } => players
                .iter()
                .any(|(id, player)| *id == 101 && *player == state),
            _ => false,
        }));

        clients[0].flush();
        clients[0].transport.disconnect();
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1
                && clients[1].messages.contains(&ServerMessage::Left { id: 101 })
        });
        assert_eq!(server.take_activity(), vec![Activity::Left { id: 101 }]);

        clients.push(TestClient::new(addr, 303));
        let newcomer = clients.len() - 1;
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[newcomer].renet.is_connected()
        });
        clients[newcomer].send(RELIABLE, &ClientMessage::Hello { name: "Cara".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2 && clients[newcomer].welcome().is_some()
        });
        assert_eq!(clients[newcomer].welcome(), Some((303, 0)));
        assert!(clients[1].messages.contains(&ServerMessage::Joined {
            id: 303,
            name: "Cara".to_string(),
        }));
    }

    #[test]
    fn snapshot_respects_tick_rate_for_short_dt() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 404)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Dana".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        clients[0].messages.clear();

        let dt = Duration::from_millis(5);
        for _ in 0..60 {
            server.tick(dt).unwrap();
            clients[0].pump(dt);
            thread::sleep(Duration::from_millis(1));
        }
        for _ in 0..5 {
            clients[0].pump(Duration::from_millis(0));
            thread::sleep(Duration::from_millis(1));
        }
        let snapshots = clients[0]
            .messages
            .iter()
            .filter(|message| matches!(message, ServerMessage::Snapshot { .. }))
            .count();
        assert!((6..=11).contains(&snapshots), "expected about 9 snapshots at {TICK_HZ} Hz, got {snapshots}");
    }

    #[test]
    fn malformed_messages_are_capped_per_tick_and_disconnect() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 77)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            clients[0].renet.is_connected() && server.clients.contains_key(&77)
        });

        let dt = Duration::from_millis(2);
        clients[0].send(UNRELIABLE, &ClientMessage::State {
            seq: 1,
            state: state_at([0.0, 0.0, 0.0]),
        });
        for _ in 0..10 {
            server.tick(dt).unwrap();
            clients[0].pump(dt);
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(server.player_count(), 0);

        let junk = UdpSocket::bind("127.0.0.1:0").unwrap();
        for _ in 0..5 {
            junk.send_to(&[0xab; 32], addr).unwrap();
        }

        for _ in 0..MAX_BAD_MESSAGES {
            clients[0].renet.send_message(RELIABLE, vec![0xff_u8; 2]);
        }
        clients[0].flush();
        thread::sleep(Duration::from_millis(10));

        server.tick(dt).unwrap();
        let client = server.clients.get(&77).expect("client still tracked");
        assert_eq!(client.bad_messages, MAX_MESSAGES_PER_CLIENT_PER_TICK as u32);
        assert!(server.renet.is_connected(77));

        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            !server.clients.contains_key(&77)
        });
        assert!(!server.clients.contains_key(&77));
        assert_eq!(server.player_count(), 0);
    }

    #[test]
    fn multiple_states_in_one_tick_accept_only_newest_valid() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 505)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Eve".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });

        let start = state_at([20.0, 0.47, 2.5]);
        clients[0].send(UNRELIABLE, &ClientMessage::State { seq: 1, state: start });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .get(&505)
                .and_then(|client| client.player.as_ref())
                .and_then(|player| player.last_state)
                == Some(start)
        });

        for step in 1..=20u32 {
            let state = state_at([20.0 + step as f32 * 10.0, 0.47, 2.5]);
            clients[0].send(UNRELIABLE, &ClientMessage::State { seq: 1 + step, state });
        }
        clients[0].flush();
        thread::sleep(Duration::from_millis(10));

        server.tick(Duration::from_millis(1)).unwrap();
        let player = server
            .clients
            .get(&505)
            .and_then(|client| client.player.as_ref())
            .expect("player still joined");
        let accepted = player.last_state.expect("state accepted");
        assert_eq!(player.last_seq, Some(2));
        assert_eq!(accepted.position, [30.0, 0.47, 2.5]);
    }

    #[test]
    fn oversized_datagrams_do_not_block_same_tick_messages() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 606)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Frank".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });

        let raw = UdpSocket::bind("127.0.0.1:0").unwrap();
        for _ in 0..5 {
            raw.send_to(&[0x5a; 2000], addr).unwrap();
        }
        thread::sleep(Duration::from_millis(2));
        let state = state_at([21.0, 0.47, 2.5]);
        clients[0].send(UNRELIABLE, &ClientMessage::State { seq: 1, state });
        clients[0].flush();
        thread::sleep(Duration::from_millis(10));

        server.tick(Duration::from_millis(2)).unwrap();
        let player = server
            .clients
            .get(&606)
            .and_then(|client| client.player.as_ref())
            .expect("player still joined");
        assert_eq!(player.last_seq, Some(1));
        assert_eq!(player.last_state, Some(state));
    }

    #[test]
    fn hello_timeout_frees_slot_for_new_client() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 1,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 701)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            clients[0].renet.is_connected() && server.clients.contains_key(&701)
        });

        server.tick(Duration::from_secs(5)).unwrap();
        assert!(!server.renet.is_connected(701));
        for _ in 0..3 {
            server.tick(Duration::from_millis(2)).unwrap();
        }
        assert!(!server.clients.contains_key(&701));
        drop(clients);

        let mut newcomer = [TestClient::new(addr, 702)];
        wait_until(&mut server, &mut newcomer, Duration::from_secs(5), |server, clients| {
            clients[0].renet.is_connected() && server.clients.contains_key(&702)
        });
        newcomer[0].send(RELIABLE, &ClientMessage::Hello { name: "Grace".to_string() });
        wait_until(&mut server, &mut newcomer, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        assert_eq!(newcomer[0].welcome(), Some((702, 0)));
    }

    #[test]
    fn hello_player_survives_timeout() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 703)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Heidi".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });

        server.tick(Duration::from_secs(5)).unwrap();
        assert_eq!(server.player_count(), 1);
        assert!(server.clients.contains_key(&703));
        assert!(server.renet.is_connected(703));
    }

    #[test]
    fn rejected_hijack_counts_as_bad_message() {
        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 808)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Ines".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        clients[0].send(
            UNRELIABLE,
            &ClientMessage::State {
                seq: 1,
                state: state_at([2.5, 0.47, -20.0]),
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .get(&808)
                .and_then(|client| client.player.as_ref())
                .and_then(|player| player.last_state)
                .is_some()
        });

        for _ in 0..3 {
            clients[0].send(RELIABLE, &ClientMessage::HijackNpc { id: 999_999 });
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .get(&808)
                .is_some_and(|client| client.bad_messages >= 3)
        });
        let client = server.clients.get(&808).expect("client still tracked");
        assert_eq!(client.bad_messages, 3);
        assert_eq!(server.player_count(), 1);
        assert!(server.renet.is_connected(808));
        assert!(clients[0]
            .messages
            .iter()
            .all(|message| !matches!(message, ServerMessage::NpcRemoved { .. })));
    }

    /// NpcSim이 실제 교통을 돌리면 활성화한다. 두 클라이언트가 같은 NPC 차를
    /// 같은 자세로 받고, 한 명이 탈취하면 둘 다 NpcRemoved를 받아야 한다.
    #[test]
    fn two_clients_see_same_npc_and_both_get_removed_on_hijack() {
        use bevy_garage_net::NpcCarState;

        fn latest_npcs_cars(client: &TestClient) -> Option<(f64, HashMap<NpcId, NpcCarState>)> {
            let latest_time = client
                .messages
                .iter()
                .filter_map(|message| match message {
                    ServerMessage::Npcs { world_time, .. } => Some(*world_time),
                    _ => None,
                })
                .fold(None, |acc: Option<f64>, time| {
                    Some(acc.map_or(time, |current| current.max(time)))
                })?;
            let mut cars = HashMap::new();
            for message in &client.messages {
                if let ServerMessage::Npcs {
                    world_time,
                    cars: batch,
                    ..
                } = message
                {
                    if *world_time == latest_time {
                        for car in batch {
                            cars.insert(car.id, *car);
                        }
                    }
                }
            }
            Some((latest_time, cars))
        }

        fn common_car(clients: &[TestClient]) -> Option<NpcCarState> {
            let (time_a, cars_a) = latest_npcs_cars(&clients[0])?;
            let (time_b, cars_b) = latest_npcs_cars(&clients[1])?;
            if time_a != time_b {
                return None;
            }
            cars_a.iter().find_map(|(id, car_a)| {
                cars_b
                    .get(id)
                    .filter(|car_b| *car_b == car_a)
                    .map(|_| *car_a)
            })
        }

        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 811), TestClient::new(addr, 812)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| client.renet.is_connected())
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Hana".to_string() });
        clients[1].send(RELIABLE, &ClientMessage::Hello { name: "Doha".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2
                && clients.iter().all(|client| client.welcome().is_some())
        });

        let spawn = state_at([2.5, 0.47, -20.0]);
        for client in clients.iter_mut() {
            client.send(
                UNRELIABLE,
                &ClientMessage::State {
                    seq: 1,
                    state: spawn,
                },
            );
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .values()
                .filter(|client| {
                    client
                        .player
                        .as_ref()
                        .and_then(|player| player.last_state)
                        .is_some()
                })
                .count()
                == 2
        });

        let dt = Duration::from_millis(2);
        let deadline = Instant::now() + Duration::from_secs(10);
        let shared = loop {
            server.tick(dt).unwrap();
            for client in clients.iter_mut() {
                client.pump(dt);
            }
            if let Some(car) = common_car(&clients) {
                break car;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for a shared NPC car"
            );
            thread::sleep(Duration::from_millis(1));
        };
        assert!(server.npc_sim.car(shared.id).is_some());

        // Move both players onto the NPC car. Wait until the server considers the
        // move plausible from their previous states, then send the new states.
        let target = loop {
            server.tick(dt).unwrap();
            for client in clients.iter_mut() {
                client.pump(dt);
            }
            let Some(pose) = server.npc_sim.car(shared.id) else {
                panic!("shared car disappeared before hijack");
            };
            let position = [pose.ground.x, 0.9, pose.ground.z];
            let allowed = server
                .clients
                .values()
                .filter_map(|client| client.player.as_ref())
                .all(|player| {
                    travel_allowed(
                        player.last_state.expect("state").position,
                        position,
                        server.world_time.saturating_sub(player.last_state_time),
                    )
                });
            if allowed {
                break position;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting to reach the car"
            );
            thread::sleep(Duration::from_millis(1));
        };
        for client in clients.iter_mut() {
            let state = PlayerState {
                position: target,
                rotation: [0.0, 0.0, 0.0, 1.0],
                velocity: [0.0, 0.0, 0.0],
                body: Body::Foot,
            };
            client.send(
                UNRELIABLE,
                &ClientMessage::State { seq: 2, state },
            );
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            let states: Vec<PlayerState> = server
                .clients
                .values()
                .filter_map(|client| client.player.as_ref()?.last_state)
                .collect();
            states.len() == 2
                && states.iter().all(|state| {
                    (state.position[0] - target[0]).abs() < 1e-3
                        && (state.position[2] - target[2]).abs() < 1e-3
                })
        });

        clients[0].send(RELIABLE, &ClientMessage::HijackNpc { id: shared.id });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.npc_sim.car(shared.id).is_none()
                && clients.iter().all(|client| {
                    client.messages.contains(&ServerMessage::NpcRemoved { id: shared.id })
                })
        });
    }

    #[test]
    fn parked_car_validation_rejects_bad_input_and_normalizes_pose() {
        use bevy_garage_net::ParkedCarState;
        let near = [0.0, 0.47, 0.0];
        let identity = [0.0, 0.0, 0.0, 1.0];
        let valid = validate_parked_car(1, 3, [5.0, 0.47, -2.0], identity, near)
            .expect("valid parked car");
        assert_eq!(valid.kind, 1);
        assert_eq!(valid.color, 3);
        assert_eq!(valid.xz_cm, [500, -200]);
        assert_eq!(valid.yaw, 0);

        let turned = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let pose = validate_parked_car(0, 0, [5.0, 0.47, 0.0], turned, near).unwrap();
        assert_eq!(pose.yaw, 16384);

        // Race car kind is valid and its color is normalized to 0.
        let race = validate_parked_car(RACE_CAR_KIND, 5, [5.0, 0.47, 0.0], identity, near)
            .expect("race car kind");
        assert_eq!(race.kind, RACE_CAR_KIND);
        assert_eq!(race.color, 0);

        assert!(validate_parked_car(PARKED_CAR_KINDS, 0, [5.0, 0.47, 0.0], identity, near).is_none());
        assert!(validate_parked_car(0, VEHICLE_COLORS, [5.0, 0.47, 0.0], identity, near).is_none());
        assert!(validate_parked_car(0, 0, [f32::NAN, 0.47, 0.0], identity, near).is_none());
        assert!(validate_parked_car(0, 0, [5.0, 0.47, f32::INFINITY], identity, near).is_none());
        assert!(validate_parked_car(0, 0, [5.0, 0.47, 0.0], [f32::NAN, 0.0, 0.0, 1.0], near).is_none());
        assert!(validate_parked_car(0, 0, [5.0, 0.47, 0.0], [0.0, 0.0, 0.0, 0.0], near).is_none());
        assert!(validate_parked_car(0, 0, [13.0, 0.47, 0.0], identity, near).is_none());
        assert!(validate_parked_car(0, 0, [11.9, 0.47, 0.0], identity, near).is_some());

        let car = ParkedCarState {
            id: 1,
            kind: 0,
            color: 0,
            xz_cm: [500, 0],
            yaw: 0,
        };
        assert!(npc::parked_enter_in_range([5.0, 0.9, 1.8], &car));
        assert!(!npc::parked_enter_in_range([5.0, 0.9, 20.0], &car));
        assert!(!npc::parked_enter_in_range([f32::NAN, 0.9, 1.8], &car));
    }

    #[test]
    fn parked_car_registers_broadcasts_survives_disconnect_and_late_join_sees_it() {
        use bevy_garage_net::ParkedCarState;

        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 101), TestClient::new(addr, 202)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| client.renet.is_connected())
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Alice".to_string() });
        clients[1].send(RELIABLE, &ClientMessage::Hello { name: "Bob".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2 && clients.iter().all(|client| client.welcome().is_some())
        });

        let state_a = state_at([10.0, 0.47, 10.0]);
        let state_b = state_at([10.8, 0.9, 10.8]);
        clients[0].send(
            UNRELIABLE,
            &ClientMessage::State {
                seq: 1,
                state: state_a,
            },
        );
        clients[1].send(
            UNRELIABLE,
            &ClientMessage::State {
                seq: 1,
                state: state_b,
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .values()
                .filter(|client| {
                    client
                        .player
                        .as_ref()
                        .and_then(|player| player.last_state)
                        .is_some()
                })
                .count()
                == 2
        });

        clients[0].send(
            RELIABLE,
            &ClientMessage::ParkCar {
                request_id: 5,
                kind: 1,
                color: 3,
                position: [10.0, 0.47, 10.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.parked.len() == 1
                && clients[0].messages.iter().any(|message| {
                    matches!(
                        message,
                        ServerMessage::ParkedCarRegistered {
                            request_id: 5,
                            ..
                        }
                    )
                })
                && clients[1]
                    .messages
                    .iter()
                    .any(|message| matches!(message, ServerMessage::ParkedCarAdded { .. }))
        });
        let car: ParkedCarState = clients[0]
            .messages
            .iter()
            .find_map(|message| match message {
                ServerMessage::ParkedCarRegistered {
                    request_id: 5,
                    car,
                } => Some(*car),
                _ => None,
            })
            .expect("registered car");
        assert_eq!(car.kind, 1);
        assert_eq!(car.color, 3);
        assert_eq!(car.xz_cm, [1000, 1000]);
        assert_eq!(car.yaw, 0);
        assert_eq!(
            clients[1].messages.iter().filter(|message| matches!(message, ServerMessage::ParkedCarAdded { car: added } if *added == car)).count(),
            1
        );
        assert!(clients[0]
            .messages
            .iter()
            .all(|message| !matches!(message, ServerMessage::ParkedCarAdded { .. })));
        assert!(server.npc_sim.has_parked_car(car.id));

        // The owner disconnects; the parked car stays registered and simulated.
        clients[0].flush();
        clients[0].transport.disconnect();
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1
                && clients[1].messages.contains(&ServerMessage::Left { id: 101 })
        });
        assert!(server.parked.get(car.id).is_some());
        assert!(server.npc_sim.has_parked_car(car.id));
        assert!(clients[1]
            .messages
            .iter()
            .all(|message| !matches!(message, ServerMessage::ParkedCarRemoved { .. })));

        // A late joiner receives the parked list and can enter the car.
        clients.push(TestClient::new(addr, 303));
        let newcomer = clients.len() - 1;
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[newcomer].renet.is_connected()
        });
        clients[newcomer].send(RELIABLE, &ClientMessage::Hello { name: "Cara".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2
                && clients[newcomer].welcome().is_some()
                && clients[newcomer]
                    .messages
                    .iter()
                    .any(|message| matches!(message, ServerMessage::ParkedCars { .. }))
        });
        let listed: Vec<ParkedCarState> = clients[newcomer]
            .messages
            .iter()
            .filter_map(|message| match message {
                ServerMessage::ParkedCars { cars } => Some(cars.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(listed, vec![car]);

        clients[1].send(RELIABLE, &ClientMessage::EnterParkedCar { id: car.id });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.parked.get(car.id).is_none()
                && !server.npc_sim.has_parked_car(car.id)
                && clients[1].messages.iter().any(|message| {
                    matches!(
                        message,
                        ServerMessage::ParkedCarEnterResult {
                            id,
                            accepted: true
                        } if *id == car.id
                    )
                })
                && clients[newcomer]
                    .messages
                    .contains(&ServerMessage::ParkedCarRemoved { id: car.id })
        });
        assert!(clients[1]
            .messages
            .iter()
            .all(|message| !matches!(
                message,
                ServerMessage::ParkedCarEnterResult {
                    accepted: false,
                    ..
                }
            )));
    }

    #[test]
    fn simultaneous_enter_accepts_exactly_one_and_rejects_the_other() {
        use bevy_garage_net::ParkedCarState;

        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 401), TestClient::new(addr, 402)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| client.renet.is_connected())
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "One".to_string() });
        clients[1].send(RELIABLE, &ClientMessage::Hello { name: "Two".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 2 && clients.iter().all(|client| client.welcome().is_some())
        });
        let near = state_at([20.8, 0.9, 20.8]);
        for client in clients.iter_mut() {
            client.send(
                UNRELIABLE,
                &ClientMessage::State {
                    seq: 1,
                    state: near,
                },
            );
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .values()
                .all(|client| {
                    client
                        .player
                        .as_ref()
                        .is_some_and(|player| player.last_state.is_some())
                })
        });

        clients[0].send(
            RELIABLE,
            &ClientMessage::ParkCar {
                request_id: 1,
                kind: 0,
                color: 0,
                position: [20.0, 0.47, 20.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.parked.len() == 1
                && clients[0].messages.iter().any(|message| matches!(message, ServerMessage::ParkedCarRegistered { .. }))
                && clients[1].messages.iter().any(|message| matches!(message, ServerMessage::ParkedCarAdded { .. }))
        });
        let car: ParkedCarState = server.parked.states()[0];
        assert!(server.npc_sim.has_parked_car(car.id));

        for client in clients.iter_mut() {
            client.send(RELIABLE, &ClientMessage::EnterParkedCar { id: car.id });
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients.iter().all(|client| {
                client.messages.iter().any(|message| {
                    matches!(
                        message,
                        ServerMessage::ParkedCarEnterResult { id, .. } if *id == car.id
                    )
                })
            })
        });
        let results: Vec<bool> = clients
            .iter()
            .filter_map(|client| {
                client.messages.iter().find_map(|message| match message {
                    ServerMessage::ParkedCarEnterResult { id, accepted } if *id == car.id => {
                        Some(*accepted)
                    }
                    _ => None,
                })
            })
            .collect();
        assert_eq!(results.len(), 2);
        assert_eq!(results.iter().filter(|accepted| **accepted).count(), 1);
        assert_eq!(results.iter().filter(|accepted| !**accepted).count(), 1);
        assert!(server.parked.get(car.id).is_none());
        assert!(!server.npc_sim.has_parked_car(car.id));
        let removed_broadcasts: usize = clients
            .iter()
            .map(|client| {
                client
                    .messages
                    .iter()
                    .filter(|message| {
                        matches!(message, ServerMessage::ParkedCarRemoved { id } if *id == car.id)
                    })
                    .count()
            })
            .sum();
        assert_eq!(removed_broadcasts, 1);
    }

    #[test]
    fn invalid_park_and_enter_requests_are_rejected_without_side_effects() {
        use bevy_garage_net::ParkedCarState;

        let mut server = GameServer::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_players: 4,
        })
        .unwrap();
        let addr = server.local_addr();
        let mut clients = vec![TestClient::new(addr, 909)];
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0].renet.is_connected()
        });
        clients[0].send(RELIABLE, &ClientMessage::Hello { name: "Mallory".to_string() });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server.player_count() == 1 && clients[0].welcome().is_some()
        });
        clients[0].send(
            UNRELIABLE,
            &ClientMessage::State {
                seq: 1,
                state: state_at([0.0, 0.47, 0.0]),
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .get(&909)
                .and_then(|client| client.player.as_ref())
                .and_then(|player| player.last_state)
                .is_some()
        });

        let identity = [0.0, 0.0, 0.0, 1.0];
        let bad_requests = [
            ClientMessage::ParkCar {
                request_id: 1,
                kind: 0,
                color: 0,
                position: [f32::NAN, 0.47, 0.0],
                rotation: identity,
            },
            ClientMessage::ParkCar {
                request_id: 2,
                kind: PARKED_CAR_KINDS,
                color: 0,
                position: [1.0, 0.47, 0.0],
                rotation: identity,
            },
            ClientMessage::ParkCar {
                request_id: 3,
                kind: 0,
                color: VEHICLE_COLORS,
                position: [1.0, 0.47, 0.0],
                rotation: identity,
            },
            ClientMessage::ParkCar {
                request_id: 4,
                kind: 0,
                color: 0,
                position: [500.0, 0.47, 500.0],
                rotation: identity,
            },
            ClientMessage::ParkCar {
                request_id: 5,
                kind: 0,
                color: 0,
                position: [1.0, 0.47, 0.0],
                rotation: [f32::NAN, 0.0, 0.0, 1.0],
            },
        ];
        for message in &bad_requests {
            clients[0].send(RELIABLE, message);
        }
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, clients| {
            server
                .clients
                .get(&909)
                .is_some_and(|client| client.bad_messages >= 5)
                && clients[0]
                    .messages
                    .iter()
                    .filter(|message| matches!(message, ServerMessage::ParkCarRejected { .. }))
                    .count()
                    == 5
        });
        assert!(server.parked.is_empty());
        assert!(clients[0].messages.iter().all(|message| !matches!(
            message,
            ServerMessage::ParkedCarRegistered { .. } | ServerMessage::ParkedCarAdded { .. }
        )));

        // Park one valid car, then reject an enter from very far away.
        clients[0].send(
            RELIABLE,
            &ClientMessage::ParkCar {
                request_id: 6,
                kind: 0,
                color: 0,
                position: [1.0, 0.47, 0.0],
                rotation: identity,
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server.parked.len() == 1
        });
        let car: ParkedCarState = server.parked.states()[0];

        server.tick(Duration::from_secs(1)).unwrap();
        clients[0].pump(Duration::from_millis(2));
        clients[0].send(
            UNRELIABLE,
            &ClientMessage::State {
                seq: 2,
                state: state_at([100.0, 0.47, 0.0]),
            },
        );
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |server, _| {
            server
                .clients
                .get(&909)
                .and_then(|client| client.player.as_ref())
                .and_then(|player| player.last_state)
                .is_some_and(|state| state.position[0] > 90.0)
        });
        clients[0].send(RELIABLE, &ClientMessage::EnterParkedCar { id: car.id });
        clients[0].send(RELIABLE, &ClientMessage::EnterParkedCar { id: 999_999 });
        wait_until(&mut server, &mut clients, Duration::from_secs(5), |_, clients| {
            clients[0]
                .messages
                .iter()
                .filter(|message| {
                    matches!(
                        message,
                        ServerMessage::ParkedCarEnterResult {
                            accepted: false,
                            ..
                        }
                    )
                })
                .count()
                == 2
        });
        assert!(server.parked.get(car.id).is_some());
        assert!(server.npc_sim.has_parked_car(car.id));
        assert_eq!(server.player_count(), 1);
    }
}
