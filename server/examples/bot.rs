// 멀티플레이 서버를 GUI 없이 시험하는 봇 클라이언트 예제
use std::{
    collections::HashSet,
    error::Error,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket},
    process::ExitCode,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bevy_garage_net::{
    connection_config, decode, encode, Body, ClientMessage, PlayerState, ServerMessage,
    DEFAULT_PORT, PROTOCOL_ID, RELIABLE, TICK_HZ, UNRELIABLE,
};
use renet::RenetClient;
use renet_netcode::{ClientAuthentication, NetcodeClientTransport};

const MAX_BOTS: usize = 64;
// Road coordinates copied from world/src/lib.rs. RoadGraph::grid(GRID = 25,
// BLOCK = 120) centers the grid on the origin, so node 312 sits at (0, 0, 0).
// Edges are appended row by row while scanning nodes: node 287 at (0, 0, -120)
// adds its +Z edge to node 312 before node 311 at (-120, 0, 0) adds its +X edge,
// so node_edges[312][0] is the 287 -> 312 edge. player_spawn_transform() calls
// lane(edge, 312): dir = -Z, right = +X, lane from (2.5, 0, -10) to
// (2.5, 0, -110), spawn = start + dir * 10 + y 0.47 = (2.5, 0.47, -20) facing -Z.
// The opposite lane, lane(edge, 287), runs from (-2.5, 0, -110) to
// (-2.5, 0, -10) along +Z; bots patrol it ahead of the spawn, z = -45..-95.
const OPPOSITE_LANE_X: f32 = -2.5;
const PATROL_NEAR_Z: f32 = -45.0;
const PATROL_FAR_Z: f32 = -95.0;
const PATROL_LENGTH: f32 = PATROL_NEAR_Z - PATROL_FAR_Z;
const BOT_SPACING_M: f32 = 7.0;
const BOT_SPEED_MPS: f32 = 8.0;
// Body origin heights above the road (ground y = 0) that net_client's remote
// visuals expect. RaceCar: CarSpec::default().ground_offset() = 0.35 + 0.06.
// Foot: character capsule center = GROUND_Y + (CHARACTER_HALF_HEIGHT 0.6 +
// CHARACTER_RADIUS 0.3) = 0.9. Vehicle: net_client/src/remote.rs
// vehicle_ground_offset(kind) = 0.35 * dims.height / Sedan.height(1.45) + 0.06,
// with VehicleKind::dims().height from world/src/vehicle.rs.
const RACECAR_ORIGIN_Y: f32 = 0.41;
const FOOT_ORIGIN_Y: f32 = 0.9;
const SEDAN_HEIGHT: f32 = 1.45;
const BODY_HALF_HEIGHT_RATIO: f32 = 0.35;
const RIDE_HEIGHT: f32 = 0.06;
const VEHICLE_HEIGHTS: [f32; 6] = [1.45, 1.50, 1.80, 2.30, 3.20, 3.00];
// Local forward is +Z: identity faces +Z, yaw 180 degrees faces -Z.
const ROT_POS_Z: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const ROT_NEG_Z: [f32; 4] = [0.0, 1.0, 0.0, 0.0];

const USAGE: &str =
    "Usage: bot [--connect <ip:port>] [--count <1..=64>] [--seconds <n>]\n  --seconds 0 runs until stopped\n";

struct Config {
    connect: SocketAddr,
    count: usize,
    seconds: f64,
}

enum Command {
    Run(Config),
    Help,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut connect = SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT));
    let mut count = 1usize;
    let mut seconds = 0.0f64;
    let mut iter = args.into_iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--connect" => {
                let value = iter.next().ok_or_else(|| "--connect requires <ip:port>".to_string())?;
                connect = value
                    .parse()
                    .map_err(|_| format!("invalid connect address: {value}"))?;
            }
            "--count" => {
                let value = iter.next().ok_or_else(|| "--count requires a number".to_string())?;
                let parsed: usize = value.parse().map_err(|_| format!("invalid count: {value}"))?;
                if !(1..=MAX_BOTS).contains(&parsed) {
                    return Err(format!("count must be in 1..={MAX_BOTS}: {value}"));
                }
                count = parsed;
            }
            "--seconds" => {
                let value = iter.next().ok_or_else(|| "--seconds requires a number".to_string())?;
                let parsed: f64 = value.parse().map_err(|_| format!("invalid seconds: {value}"))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!("seconds must be >= 0: {value}"));
                }
                seconds = parsed;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Command::Run(Config {
        connect,
        count,
        seconds,
    }))
}

fn body_for(bot_index: usize) -> Body {
    match bot_index % 8 {
        0 => Body::RaceCar,
        1..=6 => Body::Vehicle {
            kind: (bot_index % 8 - 1) as u8,
            color: (bot_index % 6) as u8,
        },
        _ => Body::Foot,
    }
}

fn body_origin_y(body: Body) -> f32 {
    match body {
        Body::RaceCar => RACECAR_ORIGIN_Y,
        Body::Foot => FOOT_ORIGIN_Y,
        Body::Vehicle { kind, .. } => {
            let height = *VEHICLE_HEIGHTS.get(kind as usize).unwrap_or(&SEDAN_HEIGHT);
            BODY_HALF_HEIGHT_RATIO * height / SEDAN_HEIGHT + RIDE_HEIGHT
        }
    }
}

fn bot_state(bot_index: usize, elapsed: f32) -> PlayerState {
    let cycle = 2.0 * PATROL_LENGTH;
    let path = (elapsed * BOT_SPEED_MPS + bot_index as f32 * BOT_SPACING_M).rem_euclid(cycle);
    let (z, moving_far) = if path < PATROL_LENGTH {
        (PATROL_NEAR_Z - path, true)
    } else {
        (PATROL_FAR_Z + (path - PATROL_LENGTH), false)
    };
    let body = body_for(bot_index);
    let direction_z = if moving_far { -1.0 } else { 1.0 };
    PlayerState {
        position: [OPPOSITE_LANE_X, body_origin_y(body), z],
        rotation: if moving_far { ROT_NEG_Z } else { ROT_POS_Z },
        velocity: [0.0, 0.0, BOT_SPEED_MPS * direction_z],
        body,
    }
}

struct Bot {
    name: String,
    renet: RenetClient,
    transport: NetcodeClientTransport,
    hello_sent: bool,
    ready: bool,
    seq: u32,
    snapshots: u64,
    last_players: usize,
    npc_cars: HashSet<u32>,
    npc_peds: HashSet<u32>,
    npcs_max_bytes: usize,
    received_bytes: u64,
    first_snapshot: Option<(f64, Instant)>,
    last_snapshot: Option<(f64, Instant)>,
    error_reported: bool,
}

impl Bot {
    fn new(server_addr: SocketAddr, client_id: u64, index: usize) -> Result<Self, Box<dyn Error>> {
        let renet = RenetClient::new(connection_config());
        let bind_addr = match server_addr {
            SocketAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
            SocketAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
        };
        let socket = UdpSocket::bind(bind_addr)?;
        let current_time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
        let authentication = ClientAuthentication::Unsecure {
            protocol_id: PROTOCOL_ID,
            client_id,
            server_addr,
            user_data: None,
        };
        let transport = NetcodeClientTransport::new(current_time, authentication, socket)?;
        Ok(Self {
            name: format!("Bot{index}"),
            renet,
            transport,
            hello_sent: false,
            ready: false,
            seq: 0,
            snapshots: 0,
            last_players: 0,
            npc_cars: HashSet::new(),
            npc_peds: HashSet::new(),
            npcs_max_bytes: 0,
            received_bytes: 0,
            first_snapshot: None,
            last_snapshot: None,
            error_reported: false,
        })
    }

    fn report_error_once(&mut self, context: &str, error: &impl std::fmt::Display) {
        if !self.error_reported {
            self.error_reported = true;
            eprintln!("{} {context} error: {error}", self.name);
        }
    }

    fn update(&mut self, dt: Duration, elapsed: f32, index: usize) {
        self.renet.update(dt);
        let update_result = self.transport.update(dt, &mut self.renet);
        if let Err(err) = update_result {
            self.report_error_once("receive", &err);
        }
        self.collect();

        if self.renet.is_connected() && !self.hello_sent {
            self.renet.send_message(
                RELIABLE,
                encode(&ClientMessage::Hello {
                    name: self.name.clone(),
                }),
            );
            self.hello_sent = true;
        }
        if self.ready && self.renet.is_connected() {
            self.seq = self.seq.wrapping_add(1);
            self.renet.send_message(
                UNRELIABLE,
                encode(&ClientMessage::State {
                    seq: self.seq,
                    state: bot_state(index, elapsed),
                }),
            );
        }
        let send_result = self.transport.send_packets(&mut self.renet);
        if let Err(err) = send_result {
            self.report_error_once("send", &err);
        }
    }

    fn collect(&mut self) {
        let channels: [u8; 2] = [RELIABLE.into(), UNRELIABLE.into()];
        for channel in channels {
            while let Some(bytes) = self.renet.receive_message(channel) {
                self.received_bytes += bytes.len() as u64;
                match decode::<ServerMessage>(&bytes) {
                    Some(ServerMessage::Welcome { .. }) => self.ready = true,
                    Some(ServerMessage::Npcs { cars, peds, .. }) => {
                        self.npcs_max_bytes = self.npcs_max_bytes.max(bytes.len());
                        for car in cars {
                            self.npc_cars.insert(car.id);
                        }
                        for ped in peds {
                            self.npc_peds.insert(ped.id);
                        }
                    }
                    Some(ServerMessage::Snapshot {
                        world_time,
                        players,
                        ..
                    }) => {
                        let now = Instant::now();
                        self.snapshots += 1;
                        self.last_players = players.len();
                        if self.first_snapshot.is_none() {
                            self.first_snapshot = Some((world_time, now));
                        }
                        self.last_snapshot = Some((world_time, now));
                    }
                    _ => {}
                }
            }
        }
    }
}

fn run(config: Config) -> ExitCode {
    let current_time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let id_base = current_time.as_millis() as u64;
    let mut bots = Vec::with_capacity(config.count);
    for index in 0..config.count {
        let client_id = id_base.wrapping_mul(32).wrapping_add(index as u64);
        match Bot::new(config.connect, client_id, index) {
            Ok(bot) => bots.push(bot),
            Err(err) => {
                eprintln!("failed to create bot {index}: {err}");
                return ExitCode::from(1);
            }
        }
    }

    let tick = Duration::from_secs_f64(1.0 / f64::from(TICK_HZ));
    let start = Instant::now();
    let mut last = start;
    let mut next_tick = start + tick;
    let deadline = (config.seconds > 0.0).then(|| start + Duration::from_secs_f64(config.seconds));
    loop {
        let now = Instant::now();
        if deadline.is_some_and(|deadline| now >= deadline) {
            break;
        }
        let dt = now.saturating_duration_since(last);
        last = now;
        let elapsed = now.duration_since(start).as_secs_f32();
        for (index, bot) in bots.iter_mut().enumerate() {
            bot.update(dt, elapsed, index);
        }

        let now = Instant::now();
        if now < next_tick {
            thread::sleep(next_tick - now);
        }
        let after_sleep = Instant::now();
        next_tick += tick;
        if next_tick <= after_sleep {
            next_tick = after_sleep + tick;
        }
    }

    for (index, bot) in bots.iter().enumerate() {
        let (world_time_progress, elapsed) = match (bot.first_snapshot, bot.last_snapshot) {
            (Some((first_time, first_at)), Some((last_time, last_at))) => {
                (last_time - first_time, last_at.saturating_duration_since(first_at).as_secs_f64())
            }
            _ => (0.0, 0.0),
        };
        let rate = if elapsed > 0.0 {
            bot.snapshots.saturating_sub(1) as f64 / elapsed
        } else {
            0.0
        };
        let rx_seconds = start.elapsed().as_secs_f64();
        let rx_rate = if rx_seconds > 0.0 {
            bot.received_bytes as f64 / rx_seconds
        } else {
            0.0
        };
        println!(
            "bot {index}: snapshots={} players={} world_time={:.3}s elapsed={:.3}s rate={:.2}Hz npc_cars={} npc_peds={} npcs_max_bytes={} rx_bytes_per_sec={rx_rate:.0}",
            bot.snapshots,
            bot.last_players,
            world_time_progress,
            elapsed,
            rate,
            bot.npc_cars.len(),
            bot.npc_peds.len(),
            bot.npcs_max_bytes,
        );
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(args) {
        Ok(Command::Help) => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Command::Run(config)) => run(config),
        Err(message) => {
            eprintln!("error: {message}");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_follows_bot_number_fixed() {
        assert_eq!(body_for(0), Body::RaceCar);
        for kind in 0..6u8 {
            assert_eq!(
                body_for(1 + kind as usize),
                Body::Vehicle {
                    kind,
                    color: ((1 + kind as usize) % 6) as u8,
                }
            );
        }
        assert_eq!(body_for(7), Body::Foot);
        assert_eq!(body_for(8), Body::RaceCar);
        assert_eq!(body_for(15), Body::Foot);
        assert_eq!(body_for(16), Body::RaceCar);
    }

    #[test]
    fn body_heights_match_remote_visual_offsets() {
        assert_eq!(body_origin_y(Body::RaceCar), 0.41);
        assert_eq!(body_origin_y(Body::Foot), 0.9);
        let sedan = body_origin_y(Body::Vehicle { kind: 0, color: 0 });
        assert!((sedan - 0.41).abs() < 1e-6);
        let bus = body_origin_y(Body::Vehicle { kind: 4, color: 0 });
        assert!((bus - 0.832_413_8).abs() < 1e-5);
        let truck = body_origin_y(Body::Vehicle { kind: 5, color: 0 });
        assert!((truck - 0.784_137_9).abs() < 1e-5);
        for kind in 0..6u8 {
            let y = body_origin_y(Body::Vehicle { kind, color: 0 });
            assert!(y > 0.4 && y < 0.9, "kind {kind} y {y}");
        }
    }

    #[test]
    fn bots_patrol_opposite_lane_ahead_of_spawn() {
        for index in 0..32usize {
            let body = body_for(index);
            let y = body_origin_y(body);
            let mut saw_neg_z = false;
            let mut saw_pos_z = false;
            for step in 0..=2000 {
                let t = step as f32 * 0.01;
                let state = bot_state(index, t);
                assert_eq!(state.position[0], -2.5);
                assert_eq!(state.position[1], y);
                let z = state.position[2];
                assert!((-95.001..=-44.999).contains(&z), "z {z}");
                assert!(z < -20.0);
                assert_eq!(state.body, body);
                let vz = state.velocity[2];
                assert_eq!(vz.abs(), 8.0);
                if vz < 0.0 {
                    saw_neg_z = true;
                    assert_eq!(state.rotation, [0.0, 1.0, 0.0, 0.0]);
                } else {
                    saw_pos_z = true;
                    assert_eq!(state.rotation, [0.0, 0.0, 0.0, 1.0]);
                }
                let next = bot_state(index, t + 0.0005);
                let dz = next.position[2] - z;
                if dz.abs() > 1e-3 {
                    assert_eq!(dz.signum(), vz.signum(), "index {index} t {t}");
                }
            }
            assert!(saw_neg_z && saw_pos_z);
        }
    }
}
