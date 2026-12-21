// 멀티플레이 서버를 GUI 없이 시험하는 봇 클라이언트 예제
use std::{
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
// BLOCK = 120) centers the grid on the origin; player_spawn_transform() takes the
// center node's first edge, whose right-hand lane runs from (10, 0, 2.5) to
// (110, 0, 2.5) along +X, and places the spawn 10 m along it at y = 0.47.
const LANE_START_X: f32 = 10.0;
const LANE_END_X: f32 = 110.0;
const LANE_LENGTH: f32 = LANE_END_X - LANE_START_X;
const LANE_DIR_X: f32 = 1.0;
const SPAWN_X: f32 = LANE_START_X + 10.0;
const SPAWN_Y: f32 = 0.47;
const LANE_Z: f32 = 2.5;
const BOT_SPACING_M: f32 = 7.0;
const BOT_SPEED_MPS: f32 = 8.0;
const PING_PONG_HALF_DISTANCE_M: f32 = LANE_LENGTH * 0.2;
const BODY_HOLD_SECS: f32 = 2.0;
const ROT_POS_X: [f32; 4] = [0.0, 0.707_106_77, 0.0, 0.707_106_77];
const ROT_NEG_X: [f32; 4] = [0.0, -0.707_106_77, 0.0, 0.707_106_77];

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

fn body_for(bot_index: usize, elapsed: f32) -> Body {
    let step = (bot_index + (elapsed / BODY_HOLD_SECS) as usize) % 8;
    match step {
        0 => Body::RaceCar,
        1..=6 => Body::Vehicle {
            kind: (step - 1) as u8,
            color: (bot_index % 6) as u8,
        },
        _ => Body::Foot,
    }
}

fn bot_state(bot_index: usize, elapsed: f32) -> PlayerState {
    let phase = (elapsed * BOT_SPEED_MPS).rem_euclid(4.0 * PING_PONG_HALF_DISTANCE_M);
    let (offset, moving_positive) = if phase < PING_PONG_HALF_DISTANCE_M {
        (phase, true)
    } else if phase < 3.0 * PING_PONG_HALF_DISTANCE_M {
        (2.0 * PING_PONG_HALF_DISTANCE_M - phase, false)
    } else {
        (phase - 4.0 * PING_PONG_HALF_DISTANCE_M, true)
    };
    let x = SPAWN_X + BOT_SPACING_M * bot_index as f32 + offset * LANE_DIR_X;
    let direction = if moving_positive { 1.0 } else { -1.0 };
    PlayerState {
        position: [x, SPAWN_Y, LANE_Z],
        rotation: if moving_positive { ROT_POS_X } else { ROT_NEG_X },
        velocity: [BOT_SPEED_MPS * direction * LANE_DIR_X, 0.0, 0.0],
        body: body_for(bot_index, elapsed),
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
                match decode::<ServerMessage>(&bytes) {
                    Some(ServerMessage::Welcome { .. }) => self.ready = true,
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
        println!(
            "bot {index}: snapshots={} players={} world_time={:.3}s elapsed={:.3}s rate={:.2}Hz",
            bot.snapshots, bot.last_players, world_time_progress, elapsed, rate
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
