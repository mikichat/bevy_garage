// 오픈월드에서 플레이어 차량을 자동 주행시켜 청크 경계 통과·차량 높이/기울기·NPC 신호 정지를 검사하는 예제
//! Automated open-world drive check: drives the player car straight along its
//! spawn lane, verifies chunk streaming at chunk boundaries, and checks that
//! NPC cars obey signals at intersections.
//!
//! Run with:
//!
//!     cargo run --example open_world_check
//!
//! Outputs one BOUNDARY line per player chunk crossing, saves
//! world_check_boundary_1.png .. world_check_boundary_3.png about 0.5 s after
//! the first three crossings, and prints a final WORLD_CHECK summary line.
//! AppExit::Success on PASS, AppExit::error() on FAIL.
//!
//! Time base: matches the traffic systems, which use Res<Time> (virtual time,
//! elapsed_secs()).

use std::collections::{HashMap, HashSet};

use bevy::{
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::open_world_app;
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::Player;
use bevy_garage_world::{chunk_of, ActiveChunks, ChunkMember, NpcCar, RoadGraph, Signal};
use bevy_rapier3d::prelude::Velocity;

const BRAKE_SPEED: f32 = 17.0;
const NPC_BRAKE_DISTANCE: f32 = 20.0;
const NPC_BRAKE_HALF_WIDTH: f32 = 2.0;
const STEER_K_LATERAL: f32 = 0.10;
const STEER_K_HEADING: f32 = 1.5;
const STEER_MAX_CMD: f32 = 0.35;
const STEER_PWM_PERIOD: u32 = 10;

const MIN_RUN_TIME: f32 = 60.0;
const TIMEOUT: f32 = 120.0;
const GRACE_TIME: f32 = 2.0;
const MIN_CAR_Y: f32 = 0.1;
const MAX_CAR_Y: f32 = 2.0;
const MAX_TILT_DEG: f32 = 30.0;
const STOP_SPEED: f32 = 0.2;
const STOP_LINE_RANGE: f32 = 4.0;
const RED_RUN_LOOKBACK: f32 = 1.5;
const SCREENSHOT_DELAY: f32 = 0.5;
const SCREENSHOT_QUIET: f32 = 0.3;

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Open World Check".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    open_world_app(&mut app)
        .add_systems(PreUpdate, drive_player.after(InputSystems))
        .add_systems(Last, observe_world);
    app.run();
}

/// Lane reference for the player spawn: the straight lane starting at the
/// spawn node, extended along its direction through following intersections.
/// Returns (lane start on the ground, forward unit dir, right unit dir).
fn spawn_lane(graph: &RoadGraph) -> (Vec3, Vec3, Vec3) {
    let from = graph.nearest_node(Vec3::ZERO);
    let edge = graph.node_edges[from][0];
    let (start, end) = graph.lane(edge, from);
    let dir = Vec3::new(end.x - start.x, 0.0, end.z - start.z).normalize();
    let right = dir.cross(Vec3::Y);
    (start, dir, right)
}

fn set_key(keys: &mut ButtonInput<KeyCode>, key: KeyCode, pressed: bool) {
    if pressed {
        keys.press(key);
    } else {
        keys.release(key);
    }
}

/// P controller pressing the car's keyboard inputs: hold the spawn lane with
/// ArrowLeft/ArrowRight, cruise with ArrowUp, brake with ArrowDown.
fn drive_player(
    graph: Res<RoadGraph>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    player: Query<(&Transform, &Velocity), With<Player>>,
    npcs: Query<&Transform, With<NpcCar>>,
    mut pwm_tick: Local<u32>,
) {
    let Ok((tf, velocity)) = player.single() else {
        // Do not press keys before the car exists; release anything stale.
        set_key(&mut keys, KeyCode::ArrowUp, false);
        set_key(&mut keys, KeyCode::ArrowDown, false);
        set_key(&mut keys, KeyCode::ArrowLeft, false);
        set_key(&mut keys, KeyCode::ArrowRight, false);
        *pwm_tick = 0;
        return;
    };

    let (start, dir, right) = spawn_lane(&graph);
    let pos = tf.translation;

    // Lateral offset (+ = right of lane centre) and heading error (+ = nose
    // pointing right of the lane direction).
    let lateral = (pos - start).dot(right);
    let fwd = tf.rotation.mul_vec3(Vec3::Z);
    let fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
    let fwd = if fwd == Vec3::ZERO { dir } else { fwd };
    let heading_right = fwd.dot(right).atan2(fwd.dot(dir));

    // P control: positive cmd steers right (ArrowRight), negative steers left.
    let cmd = (-(STEER_K_LATERAL * lateral + STEER_K_HEADING * heading_right))
        .clamp(-STEER_MAX_CMD, STEER_MAX_CMD);

    // PWM the digital steering keys so the effective steer angle is proportional.
    let on_frames = (cmd.abs() * STEER_PWM_PERIOD as f32).round() as u32;
    let tick = *pwm_tick;
    *pwm_tick = (tick + 1) % STEER_PWM_PERIOD;
    let steering_active = tick < on_frames;
    set_key(&mut keys, KeyCode::ArrowRight, steering_active && cmd > 0.0);
    set_key(&mut keys, KeyCode::ArrowLeft, steering_active && cmd < 0.0);

    // Brake when an NPC car is within 20 m ahead in the player's lane.
    let mut npc_ahead = false;
    for npc_tf in &npcs {
        let rel = npc_tf.translation - pos;
        let rel = Vec3::new(rel.x, 0.0, rel.z);
        let ahead = rel.dot(dir);
        let lat = rel.dot(right).abs();
        if ahead > 0.0 && ahead < NPC_BRAKE_DISTANCE && lat < NPC_BRAKE_HALF_WIDTH {
            npc_ahead = true;
            break;
        }
    }

    let forward_speed = velocity.linear.dot(dir);
    let brake = forward_speed > BRAKE_SPEED || npc_ahead;
    set_key(&mut keys, KeyCode::ArrowUp, !brake);
    set_key(&mut keys, KeyCode::ArrowDown, brake);
}

struct CarTrack {
    edge: usize,
    from: usize,
    stop_counted: bool,
    turn_was_some: bool,
}

struct CheckState {
    last_chunk: Option<IVec2>,
    boundaries: u32,
    min_y: f32,
    max_y: f32,
    max_tilt_deg: f32,
    pending_shots: Vec<(f32, String)>,
    screenshot_quiet_until: f32,
    tracks: HashMap<Entity, CarTrack>,
    stops_red: u32,
    stops_yellow: u32,
    stops_green: u32,
    red_runs: u32,
}

impl Default for CheckState {
    fn default() -> Self {
        Self {
            last_chunk: None,
            boundaries: 0,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            max_tilt_deg: 0.0,
            pending_shots: Vec::new(),
            screenshot_quiet_until: 0.0,
            tracks: HashMap::new(),
            stops_red: 0,
            stops_yellow: 0,
            stops_green: 0,
            red_runs: 0,
        }
    }
}

/// Samples the world after all Update systems: tracks chunk crossings, car
/// attitude and NPC signal stops/red runs, then decides when to stop the run.
fn observe_world(
    mut commands: Commands,
    time: Res<Time>,
    graph: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    players: Query<(&Transform, &Velocity), With<Player>>,
    members: Query<(), With<ChunkMember>>,
    npcs: Query<(Entity, &NpcCar, &Transform)>,
    mut state: Local<CheckState>,
    mut exit: MessageWriter<AppExit>,
) {
    let t = time.elapsed_secs();
    let Ok((tf, velocity)) = players.single() else {
        return;
    };
    let pos = tf.translation;
    let speed = velocity.linear.length();
    let car_y = pos.y;
    let up = tf.rotation.mul_vec3(Vec3::Y);
    let tilt_deg = up.angle_between(Vec3::Y).to_degrees();

    // Track car height and tilt after the initial grace period.
    if t >= GRACE_TIME {
        state.min_y = state.min_y.min(car_y);
        state.max_y = state.max_y.max(car_y);
        state.max_tilt_deg = state.max_tilt_deg.max(tilt_deg);
    }

    // Chunk boundary check.
    let chunk = chunk_of(pos);
    match state.last_chunk {
        None => state.last_chunk = Some(chunk),
        Some(old) if old != chunk => {
            state.last_chunk = Some(chunk);
            state.boundaries += 1;
            let member_count = members.iter().count();
            println!(
                "BOUNDARY n={} t={:.2} pos=({:.2}, {:.2}, {:.2}) chunk=({},{}) old=({},{}) -> new=({},{}) active_chunks={} chunk_members={} car_y={:.3} speed={:.2}",
                state.boundaries,
                t,
                pos.x,
                pos.y,
                pos.z,
                old.x,
                old.y,
                old.x,
                old.y,
                chunk.x,
                chunk.y,
                active.0.len(),
                member_count,
                car_y,
                speed,
            );
            if state.boundaries <= 3 {
                let name = format!("world_check_boundary_{}.png", state.boundaries);
                state.pending_shots.push((t + SCREENSHOT_DELAY, name));
            }
        }
        _ => {}
    }

    // Screenshots due about 0.5 s after a boundary crossing.
    let mut due = Vec::new();
    let pending = std::mem::take(&mut state.pending_shots);
    for (due_t, name) in pending {
        if t >= due_t {
            due.push(name);
        } else {
            state.pending_shots.push((due_t, name));
        }
    }
    for name in due {
        println!("SCREENSHOT {name}");
        state.screenshot_quiet_until = state.screenshot_quiet_until.max(t + SCREENSHOT_QUIET);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(name));
    }

    // NPC stop and red-run checks.
    let mut live: HashSet<Entity> = HashSet::new();
    for (entity, car, npc_tf) in &npcs {
        live.insert(entity);
        let to_node = graph.other(car.edge, car.from);
        let axis = graph.edges[car.edge].axis;
        let mut stop_signal: Option<Signal> = None;
        let mut red_run = false;
        {
            let track = state.tracks.entry(entity).or_insert(CarTrack {
                edge: car.edge,
                from: car.from,
                stop_counted: false,
                turn_was_some: car.turn.is_some(),
            });
            if track.edge != car.edge || track.from != car.from {
                track.edge = car.edge;
                track.from = car.from;
                track.stop_counted = false;
            }

            if car.turn.is_none() && car.speed < STOP_SPEED && !track.stop_counted {
                let (_, lane_end) = graph.lane(car.edge, car.from);
                let dx = npc_tf.translation.x - lane_end.x;
                let dz = npc_tf.translation.z - lane_end.z;
                if (dx * dx + dz * dz).sqrt() < STOP_LINE_RANGE {
                    track.stop_counted = true;
                    stop_signal = Some(graph.signal(to_node, axis, t));
                }
            }

            let turn_now_some = car.turn.is_some();
            if !track.turn_was_some && turn_now_some {
                let now_signal = graph.signal(to_node, axis, t);
                let earlier_signal = graph.signal(to_node, axis, t - RED_RUN_LOOKBACK);
                red_run = now_signal == Signal::Red && earlier_signal == Signal::Red;
            }
            track.turn_was_some = turn_now_some;
        }
        match stop_signal {
            Some(Signal::Red) => state.stops_red += 1,
            Some(Signal::Yellow) => state.stops_yellow += 1,
            Some(Signal::Green) => state.stops_green += 1,
            None => {}
        }
        if red_run {
            state.red_runs += 1;
            println!(
                "RED_RUN t={:.2} entity={:?} edge={} from={} to={} axis={:?}",
                t, entity, car.edge, car.from, to_node, axis
            );
        }
    }
    state.tracks.retain(|entity, _| live.contains(entity));

    // End condition: 3 boundaries and 60 s, or the 120 s timeout.
    let done = (state.boundaries >= 3
        && t >= MIN_RUN_TIME
        && state.pending_shots.is_empty()
        && t >= state.screenshot_quiet_until)
        || t >= TIMEOUT;
    if done {
        let pass = state.boundaries >= 3
            && state.min_y >= MIN_CAR_Y
            && state.max_y <= MAX_CAR_Y
            && state.max_tilt_deg <= MAX_TILT_DEG
            && state.red_runs == 0
            && state.stops_red > 0;
        println!(
            "WORLD_CHECK boundaries={} min_y={:.3} max_y={:.3} max_tilt_deg={:.2} npc_stops_red={} npc_stops_yellow={} npc_stops_green={} red_runs={} result={}",
            state.boundaries,
            state.min_y,
            state.max_y,
            state.max_tilt_deg,
            state.stops_red,
            state.stops_yellow,
            state.stops_green,
            state.red_runs,
            if pass { "PASS" } else { "FAIL" },
        );
        if pass {
            exit.write(AppExit::Success);
        } else {
            exit.write(AppExit::error());
        }
    }
}
