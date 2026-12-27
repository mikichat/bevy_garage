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
    window::{Window, WindowFocused, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::Player;
use bevy_garage_world::{
    chunk_of, ActiveChunks, ChunkMember, CornerGraph, NpcCar, PedLinkKind, PedWalker, Pedestrian,
    RoadGraph, Signal, VehicleKind, CROSSWALK_WIDTH, PED_CROSS_SPEED, ROAD_HALF_WIDTH,
    SIDEWALK_CENTER,
};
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
/// Average pedestrian count is measured from this run time onward.
const PED_AVG_START_TIME: f32 = 5.0;
/// A pedestrian inside the NPC body footprint expanded by this margin counts as
/// a conflict event. Kept below the traffic system's 0.4 m bumper stop clearance
/// so a car that stops legally short of a pedestrian is not flagged.
const NPC_PED_CONFLICT_MARGIN: f32 = 0.2;
/// Gap between a stopped NPC's front bumper and the stop line.
const STOP_LINE_BUMPER_GAP: f32 = 0.5;
/// Lookback window for a legal crossing start when a pedestrian first enters the
/// asphalt: walking time from the sidewalk corner to the road edge plus 0.5 s.
const PED_START_LOOKBACK: f32 =
    (SIDEWALK_CENTER - ROAD_HALF_WIDTH) / PED_CROSS_SPEED + 0.5;
/// Sampling step used to scan the lookback window for an allowed start.
const PED_LOOKBACK_STEP: f32 = 0.1;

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
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    open_world_app(&mut app)
        .add_systems(PreUpdate, (ignore_focus, drive_player.after(InputSystems)))
        .add_systems(Last, observe_world);
    app.run();
}

/// The game releases the pedals when its window loses focus. This check drives by
/// itself, so another window in front must not stop the car.
fn ignore_focus(mut events: ResMut<Messages<WindowFocused>>) {
    events.clear();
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

/// Identifies a zebra crosswalk: the intersection node it belongs to and the
/// road edge whose arm it crosses.
type CrosswalkId = (usize, usize);

/// The crosswalk whose area contains `p`, if any. Each road arm has a
/// crosswalk centered SIDEWALK_CENTER from the intersection center, within
/// +/-CROSSWALK_WIDTH/2 along the road and across the road width.
fn crosswalk_at(graph: &RoadGraph, p: Vec3) -> Option<CrosswalkId> {
    let node = graph.nearest_node(p);
    let center = graph.nodes[node];
    let rel = Vec3::new(p.x - center.x, 0.0, p.z - center.z);
    for &edge in &graph.node_edges[node] {
        let other = graph.other(edge, node);
        let arm = Vec3::new(
            graph.nodes[other].x - center.x,
            0.0,
            graph.nodes[other].z - center.z,
        )
        .normalize_or_zero();
        if arm == Vec3::ZERO {
            continue;
        }
        let along = rel.dot(arm);
        if (along - SIDEWALK_CENTER).abs() > CROSSWALK_WIDTH * 0.5 {
            continue;
        }
        let lateral = (rel.x * arm.z - rel.z * arm.x).abs();
        if lateral <= ROAD_HALF_WIDTH {
            return Some((node, edge));
        }
    }
    None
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

/// Per-frame NPC state kept for conflict diagnostics.
struct NpcDiag {
    entity: Entity,
    transform: Transform,
    kind: VehicleKind,
    speed: f32,
    cruise: f32,
    progress: f32,
    turn: bool,
    edge: usize,
    from: usize,
    next_edge: Option<usize>,
    signal: Signal,
}

/// Per-frame pedestrian state kept for conflict diagnostics.
struct PedDiag {
    entity: Entity,
    pos: Vec3,
    state: &'static str,
    waiting: bool,
    link: usize,
    next: Option<usize>,
    progress: f32,
    speed: f32,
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
    /// Crosswalk currently occupied by each live pedestrian (None = on none).
    ped_crosswalk: HashMap<Entity, Option<CrosswalkId>>,
    ped_count_sum: f64,
    ped_count_samples: u64,
    ped_crossings: u32,
    ped_illegal_starts: u32,
    ped_on_green_road: u32,
    /// Pedestrians already counted for ped_on_green_road in the current crossing.
    ped_green_counted: HashSet<Entity>,
    npc_ped_conflicts: u32,
    /// NPC/pedestrian pairs currently within the conflict distance.
    conflict_pairs: HashSet<(Entity, Entity)>,
    /// NPC cars already counted in `spawned_kinds`.
    seen_npcs: HashSet<Entity>,
    /// Cumulative number of NPC cars spawned per vehicle kind.
    spawned_kinds: HashMap<VehicleKind, u32>,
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
            ped_crosswalk: HashMap::new(),
            ped_count_sum: 0.0,
            ped_count_samples: 0,
            ped_crossings: 0,
            ped_illegal_starts: 0,
            ped_on_green_road: 0,
            ped_green_counted: HashSet::new(),
            npc_ped_conflicts: 0,
            conflict_pairs: HashSet::new(),
            seen_npcs: HashSet::new(),
            spawned_kinds: HashMap::new(),
        }
    }
}

/// Horizontal footprint test for an NPC car of `kind` centered at `npc_pos` and
/// rotated by `rotation`: a pedestrian within the body plus
/// `NPC_PED_CONFLICT_MARGIN` is a conflict. Larger kinds therefore reach farther
/// than the old fixed centre-distance circle.
fn npc_ped_conflict(npc_pos: Vec3, rotation: Quat, kind: VehicleKind, ped_pos: Vec3) -> bool {
    let dims = kind.dims();
    let rel = ped_pos - npc_pos;
    let local = rotation.inverse() * Vec3::new(rel.x, 0.0, rel.z);
    local.x.abs() <= dims.width * 0.5 + NPC_PED_CONFLICT_MARGIN
        && local.z.abs() <= dims.half_length() + NPC_PED_CONFLICT_MARGIN
}

/// Metric label for `kind` in the `kinds=` summary field.
fn kind_label(kind: VehicleKind) -> &'static str {
    match kind {
        VehicleKind::Sedan => "sedan",
        VehicleKind::Hatchback => "hatchback",
        VehicleKind::Suv => "suv",
        VehicleKind::Van => "van",
        VehicleKind::Bus => "bus",
        VehicleKind::Truck => "truck",
    }
}

/// Samples the world after all Update systems: tracks chunk crossings, car
/// attitude and NPC signal stops/red runs, then decides when to stop the run.
#[allow(clippy::too_many_arguments)]
fn observe_world(
    mut commands: Commands,
    time: Res<Time>,
    graph: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    players: Query<(&Transform, &Velocity), With<Player>>,
    members: Query<(), With<ChunkMember>>,
    npcs: Query<(Entity, &NpcCar, &Transform, Option<&VehicleKind>)>,
    peds: Query<(Entity, &Transform, Option<&PedWalker>), With<Pedestrian>>,
    corner_graph: Option<Res<CornerGraph>>,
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
    let mut npc_positions: Vec<NpcDiag> = Vec::new();
    for (entity, car, npc_tf, kind) in &npcs {
        let kind = kind.copied().unwrap_or(VehicleKind::Sedan);
        let half_length = kind.dims().half_length();
        live.insert(entity);
        if state.seen_npcs.insert(entity) {
            *state.spawned_kinds.entry(kind).or_insert(0) += 1;
        }
        let to_node = graph.other(car.edge, car.from);
        let axis = graph.edges[car.edge].axis;
        npc_positions.push(NpcDiag {
            entity,
            transform: *npc_tf,
            kind,
            speed: car.speed,
            cruise: car.cruise,
            progress: car.progress,
            turn: car.turn.is_some(),
            edge: car.edge,
            from: car.from,
            next_edge: car.next_edge,
            signal: graph.signal(to_node, axis, t),
        });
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
                // The centre stops half a body length plus the bumper gap before
                // the lane end, so the stop zone must follow the vehicle kind.
                let dist = (dx * dx + dz * dz).sqrt();
                if dist < half_length + STOP_LINE_BUMPER_GAP + STOP_LINE_RANGE {
                    track.stop_counted = true;
                    stop_signal = Some(graph.signal(to_node, axis, t));
                }
            }

            let turn_now_some = car.turn.is_some();
            if !track.turn_was_some && turn_now_some {
                // Long vehicles cross the stop line with the front bumper half a
                // body length before their centre reaches the lane end (turn
                // start); judge the light at the moment the bumper actually crossed.
                let cross_time = t - half_length / car.speed.max(0.1);
                let cross_signal = graph.signal(to_node, axis, cross_time);
                let earlier_signal =
                    graph.signal(to_node, axis, cross_time - RED_RUN_LOOKBACK);
                red_run = cross_signal == Signal::Red && earlier_signal == Signal::Red;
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

    // Pedestrian metrics: crosswalk entries and illegal starts.
    let mut ped_positions: Vec<PedDiag> = Vec::new();
    for (entity, ped_tf, walker) in &peds {
        let pos = ped_tf.translation;
        let state_label = match walker {
            Some(w) if w.waiting => "waiting",
            Some(w) => match corner_graph
                .as_ref()
                .and_then(|cg| cg.links.get(w.link))
                .map(|link| link.kind)
            {
                Some(PedLinkKind::Crossing { .. }) => "crossing",
                _ => "sidewalk",
            },
            None => "unknown",
        };
        ped_positions.push(PedDiag {
            entity,
            pos,
            state: state_label,
            waiting: walker.is_some_and(|w| w.waiting),
            link: walker.map_or(usize::MAX, |w| w.link),
            next: walker.and_then(|w| w.next),
            progress: walker.map_or(0.0, |w| w.progress),
            speed: walker.map_or(0.0, |w| w.speed),
        });
        let crosswalk = crosswalk_at(&graph, pos);
        let previous = state.ped_crosswalk.insert(entity, crosswalk).flatten();
        if let Some((node, edge)) = crosswalk {
            let axis = graph.edges[edge].axis;
            if previous != Some((node, edge)) {
                state.ped_crossings += 1;
                state.ped_green_counted.remove(&entity);
                // The crossing began at the sidewalk corner, up to PED_START_LOOKBACK
                // before entering the asphalt, so scan the whole window for an
                // allowed start instead of only its endpoints.
                let samples = (PED_START_LOOKBACK / PED_LOOKBACK_STEP).ceil() as usize;
                let allowed_in_lookback = (0..=samples).any(|i| {
                    graph.crossing_allowed(node, axis, t - i as f32 * PED_LOOKBACK_STEP)
                });
                if !allowed_in_lookback {
                    state.ped_illegal_starts += 1;
                    println!(
                        "PED_ILLEGAL_START t={:.2} entity={:?} node={} axis={:?}",
                        t, entity, node, axis
                    );
                }
            }
            // A pedestrian on the asphalt of the crossed road while its own traffic
            // has a green light: count once per pedestrian per crossing.
            if graph.signal(node, axis, t) == Signal::Green
                && state.ped_green_counted.insert(entity)
            {
                state.ped_on_green_road += 1;
                println!(
                    "PED_ON_GREEN_ROAD t={:.2} entity={:?} node={} axis={:?}",
                    t, entity, node, axis
                );
            }
        } else {
            state.ped_green_counted.remove(&entity);
        }
    }
    let live_peds: HashSet<Entity> = ped_positions.iter().map(|p| p.entity).collect();
    state.ped_crosswalk.retain(|e, _| live_peds.contains(e));
    state.ped_green_counted.retain(|e| live_peds.contains(e));
    if t >= PED_AVG_START_TIME {
        state.ped_count_sum += ped_positions.len() as f64;
        state.ped_count_samples += 1;
    }

    // NPC/pedestrian proximity: count each pair entering conflict distance
    // once, not every frame it stays close.
    let mut near_pairs: HashSet<(Entity, Entity)> = HashSet::new();
    for npc in &npc_positions {
        for ped in &ped_positions {
            if npc_ped_conflict(
                npc.transform.translation,
                npc.transform.rotation,
                npc.kind,
                ped.pos,
            ) {
                near_pairs.insert((npc.entity, ped.entity));
            }
        }
    }
    for &(npc_entity, ped_entity) in &near_pairs {
        if !state.conflict_pairs.contains(&(npc_entity, ped_entity)) {
            state.npc_ped_conflicts += 1;
            let Some(npc) = npc_positions.iter().find(|n| n.entity == npc_entity) else {
                continue;
            };
            let Some(ped) = ped_positions.iter().find(|p| p.entity == ped_entity) else {
                continue;
            };
            let rel = ped.pos - npc.transform.translation;
            let local = npc.transform.rotation.inverse() * Vec3::new(rel.x, 0.0, rel.z);
            let dims = npc.kind.dims();
            println!(
                "NPC_PED_CONFLICT t={:.2} npc={:?} ped={:?} kind={} speed={:.2} cruise={:.2} progress={:.2} turn={} edge={} from={} next_edge={:?} signal={:?} npc_pos=({:.2},{:.2}) ped_pos=({:.2},{:.2}) ped_state={} ped_waiting={} ped_link={} ped_next={:?} ped_progress={:.2} ped_speed={:.2} local=({:.2},{:.2}) half=({:.2},{:.2})",
                t,
                npc_entity,
                ped_entity,
                kind_label(npc.kind),
                npc.speed,
                npc.cruise,
                npc.progress,
                npc.turn,
                npc.edge,
                npc.from,
                npc.next_edge,
                npc.signal,
                npc.transform.translation.x,
                npc.transform.translation.z,
                ped.pos.x,
                ped.pos.z,
                ped.state,
                ped.waiting,
                ped.link,
                ped.next,
                ped.progress,
                ped.speed,
                local.x,
                local.z,
                dims.width * 0.5,
                dims.half_length(),
            );
        }
    }
    state.conflict_pairs = near_pairs;

    // End condition: 3 boundaries and 60 s, or the 120 s timeout.
    let done = (state.boundaries >= 3
        && t >= MIN_RUN_TIME
        && state.pending_shots.is_empty()
        && t >= state.screenshot_quiet_until)
        || t >= TIMEOUT;
    if done {
        let peds_avg = if state.ped_count_samples > 0 {
            state.ped_count_sum / state.ped_count_samples as f64
        } else {
            0.0
        };
        let pass = state.boundaries >= 3
            && state.min_y >= MIN_CAR_Y
            && state.max_y <= MAX_CAR_Y
            && state.max_tilt_deg <= MAX_TILT_DEG
            && state.red_runs == 0
            && state.stops_red > 0
            && state.ped_crossings > 0
            && state.ped_illegal_starts == 0
            && state.ped_on_green_road == 0
            && state.npc_ped_conflicts == 0;
        let kinds_metric = VehicleKind::ALL
            .iter()
            .map(|kind| {
                format!(
                    "{}:{}",
                    kind_label(*kind),
                    state.spawned_kinds.get(kind).copied().unwrap_or(0)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "WORLD_CHECK boundaries={} min_y={:.3} max_y={:.3} max_tilt_deg={:.2} npc_stops_red={} npc_stops_yellow={} npc_stops_green={} red_runs={} peds_avg={:.1} ped_crossings={} ped_illegal_starts={} ped_on_green_road={} npc_ped_conflicts={} kinds={} result={}",
            state.boundaries,
            state.min_y,
            state.max_y,
            state.max_tilt_deg,
            state.stops_red,
            state.stops_yellow,
            state.stops_green,
            state.red_runs,
            peds_avg,
            state.ped_crossings,
            state.ped_illegal_starts,
            state.ped_on_green_road,
            state.npc_ped_conflicts,
            kinds_metric,
            if pass { "PASS" } else { "FAIL" },
        );
        if pass {
            exit.write(AppExit::Success);
        } else {
            exit.write(AppExit::error());
        }
    }
}
