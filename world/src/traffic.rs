// 도로 그래프 차선을 따라 달리며 신호를 지키는 NPC 차량(키네마틱)을 스폰·구동하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{Car, Player, STATIC_GROUP};
use bevy_rapier3d::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashSet;

use crate::{chunk_of, ActiveChunks, Pedestrian, RoadGraph, Signal, LANE_LENGTH};

/// Upper bound on simultaneously live NPC cars.
pub const MAX_NPC: usize = 60;
/// Loaded directed-lane metres per NPC; the target count scales with loaded lanes.
const METERS_PER_NPC: f32 = 600.0;
/// Lanes sampled per frame while measuring how much road is inside the active chunks.
const LANE_SAMPLES: usize = 12;
/// At most this many NPCs are spawned per frame, spread over this many candidate tries.
const SPAWN_ATTEMPTS_PER_FRAME: usize = 2;
const SPAWN_TRIES_PER_FRAME: usize = 24;
/// No NPC spawns within this horizontal distance of the player.
const PLAYER_SPAWN_CLEARANCE: f32 = 40.0;
/// Forward view corridor (relative to the player's facing) kept empty so cars do not
/// pop in right in front of the camera.
const PLAYER_FRONT_CLEARANCE: f32 = 80.0;
const PLAYER_FRONT_HALF_WIDTH: f32 = 12.0;
/// Minimum along-lane gap between a new spawn and any other NPC.
const SPAWN_LANE_CLEARANCE: f32 = 12.0;
/// Cruise speed range (m/s); each car picks a value in this range.
const CRUISE_MIN: f32 = 11.0;
const CRUISE_MAX: f32 = 14.0;
/// The next edge is chosen once a car is this close to the end of its lane, early
/// enough to check the exit lane before entering the intersection.
const NEXT_EDGE_LOOKAHEAD: f32 = 28.0;
/// Random seeds for spawning and turn choice (deterministic runs).
const SPAWN_SEED: u64 = 0x5eed_7aff_1c00_0001;
const DRIVE_SEED: u64 = 0x5eed_7aff_1c00_0002;

// Car body dimensions (metres). The root transform sits at the body centre.
const CAR_LENGTH: f32 = 4.4;
const CAR_WIDTH: f32 = 1.8;
const CAR_HEIGHT: f32 = 1.4;
const CAR_HALF_LENGTH: f32 = CAR_LENGTH * 0.5;
const CAR_CENTER_Y: f32 = CAR_HEIGHT * 0.5;
const CHASSIS_HEIGHT: f32 = 0.85;
const CHASSIS_CENTER_Y: f32 = CHASSIS_HEIGHT * 0.5;
const ROOF_HEIGHT: f32 = 0.55;
const ROOF_CENTER_Y: f32 = CHASSIS_HEIGHT + ROOF_HEIGHT * 0.5;
const ROOF_WIDTH: f32 = 1.45;
const ROOF_LENGTH: f32 = 2.2;
const ROOF_Z_OFFSET: f32 = -0.2;

/// Car centre is kept this far before the lane end so the bumper stops at the line.
const STOP_LINE_MARGIN: f32 = CAR_HALF_LENGTH + 0.5;
/// Lane progress of the car centre when stopped just behind the stop line.
const STOP_POSITION: f32 = LANE_LENGTH - STOP_LINE_MARGIN;
/// Spawn progress is kept away from both intersection corners.
const SPAWN_PROGRESS_MIN: f32 = 6.0;
const SPAWN_PROGRESS_MAX: f32 = STOP_POSITION - 14.0;

/// Minimum bumper-to-bumper gap kept behind the car ahead (metres).
const MIN_FOLLOW_GAP: f32 = 8.0;
/// Acceleration limit (m/s^2).
const MAX_ACCEL: f32 = 3.0;
/// Braking limit (m/s^2).
const MAX_BRAKE: f32 = 6.0;
/// Comfortable deceleration used to decide whether a yellow light can be stopped for.
const COMFORT_BRAKE: f32 = 4.0;
/// Player blocking corridor ahead of the car: within 10 m forward and +/-2 m lateral.
const PLAYER_BLOCK_DISTANCE: f32 = 10.0;
const PLAYER_BLOCK_HALF_WIDTH: f32 = 2.0;
/// Extra clearance kept between the bumper and a blocking player when clamped.
const PLAYER_STOP_CLEARANCE: f32 = 0.4;
/// Minimum obstacle look-ahead ahead of a car, metres.
const OBSTACLE_LOOKAHEAD_MIN: f32 = 20.0;
/// Margin added to the comfortable stopping distance when deriving the look-ahead.
const OBSTACLE_LOOKAHEAD_MARGIN: f32 = 2.0;
/// Obstacles farther than this horizontally from a car never block it; covers the
/// longest obstacle look-ahead at cruise speed and keeps the pre-filter cheap
/// (up to 300 pedestrians are live at once).
const OBSTACLE_FILTER_DISTANCE: f32 = 40.0;
/// Arc-length step along a turn curve when scanning for obstacles on the curve.
const TURN_CORRIDOR_STEP: f32 = 0.5;

/// Straight-through weight versus each turn's weight when picking the next edge.
const STRAIGHT_WEIGHT: f32 = 0.7;
const TURN_WEIGHT: f32 = 0.15;

const BODY_COLORS: [&str; 7] = [
    "c0392b", "2e86de", "ecf0f1", "2d3436", "27ae60", "f39c12", "8e44ad",
];
const ROOF_COLOR: &str = "1b2029";

/// Kinematic NPC car state: which lane it is on and how far along it has driven.
#[derive(Component, Debug)]
pub struct NpcCar {
    /// Edge currently occupied. While turning: the edge we entered the intersection from.
    pub edge: usize,
    /// Node the current lane started from. While turning: the node before `edge`.
    pub from: usize,
    /// Distance along the current lane from its start, metres.
    pub progress: f32,
    /// Current speed, m/s.
    pub speed: f32,
    /// Preferred cruising speed, m/s.
    pub cruise: f32,
    /// Edge chosen for the end of the current lane, once close enough to check its exit.
    pub next_edge: Option<usize>,
    /// Active intersection turn after passing the stop line.
    pub turn: Option<NpcTurn>,
}

/// A car inside the intersection: quadratic Bezier from the old lane end to the new
/// lane start, plus the distance already driven along it.
#[derive(Clone, Copy, Debug)]
pub struct NpcTurn {
    /// Edge the car joins once the curve is finished.
    pub next_edge: usize,
    /// Distance driven along `curve`, metres.
    pub distance: f32,
    pub curve: TurnCurve,
}

/// Quadratic Bezier segment used for a turn inside an intersection.
#[derive(Clone, Copy, Debug)]
pub struct TurnCurve {
    pub p0: Vec3,
    pub p1: Vec3,
    pub p2: Vec3,
    pub length: f32,
}

impl TurnCurve {
    /// Curve from `from_lane_end` to `to_lane_start` whose control point is where the
    /// incoming and outgoing lane tangents meet (the midpoint for straight-through).
    pub fn new(from_lane_end: Vec3, to_lane_start: Vec3, in_dir: Vec3, out_dir: Vec3) -> Self {
        let p0 = flat(from_lane_end);
        let p2 = flat(to_lane_start);
        let in_dir = flat(in_dir).normalize_or_zero();
        let out_dir = flat(out_dir).normalize_or_zero();
        let denom = cross2(in_dir, out_dir);
        let p1 = if denom.abs() < 1e-4 {
            (p0 + p2) * 0.5
        } else {
            let s = cross2(p2 - p0, out_dir) / denom;
            if s.is_finite() && s > 0.0 {
                p0 + in_dir * s
            } else {
                (p0 + p2) * 0.5
            }
        };
        let mut curve = Self {
            p0,
            p1,
            p2,
            length: 0.0,
        };
        curve.length = curve.sampled_length(16);
        curve
    }

    /// Point on the curve at parameter `t` in 0..=1.
    pub fn point(&self, t: f32) -> Vec3 {
        let t = t.clamp(0.0, 1.0);
        let u = 1.0 - t;
        self.p0 * (u * u) + self.p1 * (2.0 * u * t) + self.p2 * (t * t)
    }

    /// Horizontal unit tangent at parameter `t` in 0..=1 (direction of travel).
    pub fn tangent(&self, t: f32) -> Vec3 {
        let t = t.clamp(0.0, 1.0);
        let d = (self.p1 - self.p0) * (2.0 * (1.0 - t)) + (self.p2 - self.p1) * (2.0 * t);
        flat(d)
            .try_normalize()
            .or_else(|| flat(self.p2 - self.p0).try_normalize())
            .unwrap_or(Vec3::Z)
    }

    fn sampled_length(&self, segments: usize) -> f32 {
        let mut length = 0.0;
        let mut prev = self.p0;
        for i in 1..=segments {
            let p = self.point(i as f32 / segments as f32);
            length += prev.distance(p);
            prev = p;
        }
        length
    }
}

fn flat(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

fn cross2(a: Vec3, b: Vec3) -> f32 {
    a.x * b.z - a.z * b.x
}

fn yaw_rotation(forward: Vec3) -> Quat {
    Quat::from_rotation_y(forward.x.atan2(forward.z))
}

/// Picks the next edge at the end of `edge` travelling away from `from`.
/// Straight ahead is weighted heavily, turns share the rest, and the U-turn back
/// along `edge` is never selected. Boundary nodes simply offer fewer candidates.
pub fn choose_next_edge(
    graph: &RoadGraph,
    edge: usize,
    from: usize,
    rng: &mut impl RngExt,
) -> usize {
    let to = graph.other(edge, from);
    let in_dir = flat(graph.nodes[to] - graph.nodes[from]).normalize_or_zero();
    let mut straight = None;
    let mut turns = Vec::new();
    for &cand in &graph.node_edges[to] {
        if cand == edge {
            continue;
        }
        let next = graph.other(cand, to);
        let out_dir = flat(graph.nodes[next] - graph.nodes[to]).normalize_or_zero();
        if in_dir.dot(out_dir) > 0.7 {
            straight = Some(cand);
        } else {
            turns.push(cand);
        }
    }
    let straight_weight = if straight.is_some() {
        STRAIGHT_WEIGHT
    } else {
        0.0
    };
    let total = straight_weight + TURN_WEIGHT * turns.len() as f32;
    if total <= 0.0 {
        return graph.node_edges[to]
            .iter()
            .copied()
            .find(|&cand| cand != edge)
            .unwrap_or(edge);
    }
    let mut roll = rng.random_range(0.0..total);
    if let Some(straight) = straight {
        if roll < STRAIGHT_WEIGHT || turns.is_empty() {
            return straight;
        }
        roll -= STRAIGHT_WEIGHT;
    }
    let idx = ((roll / TURN_WEIGHT) as usize).min(turns.len().saturating_sub(1));
    turns[idx]
}

/// Whether a car still on its lane, `distance_to_stop` metres from `STOP_POSITION`
/// (negative = already past it), must stop for `signal` at its current `speed`.
/// Red always stops while the stop position is still ahead; yellow stops only when
/// the car can comfortably brake to the line; cars already in the intersection pass.
pub fn should_stop_for_signal(signal: Signal, distance_to_stop: f32, speed: f32) -> bool {
    if distance_to_stop < 0.0 {
        return false;
    }
    match signal {
        Signal::Green => false,
        Signal::Red => true,
        Signal::Yellow => speed * speed / (2.0 * COMFORT_BRAKE) <= distance_to_stop,
    }
}

/// Number of NPCs the loaded lane length asks for, capped at `MAX_NPC`.
pub fn npc_target(loaded_lane_length: f32) -> usize {
    ((loaded_lane_length.max(0.0) / METERS_PER_NPC).round() as usize).min(MAX_NPC)
}

/// True when no other NPC along-lane coordinate lies within `min_gap` metres of
/// `spawn_progress` (either ahead or behind).
pub fn spawn_position_clear(
    spawn_progress: f32,
    others: impl IntoIterator<Item = f32>,
    min_gap: f32,
) -> bool {
    others
        .into_iter()
        .all(|p| (p - spawn_progress).abs() >= min_gap)
}

/// True when an obstacle at `obstacle_pos` lies in the corridor ahead of a car
/// at `car_pos` facing `forward`: up to `lookahead` metres ahead and within
/// +/-2 m laterally (horizontal plane).
fn obstacle_in_path(car_pos: Vec3, forward: Vec3, obstacle_pos: Vec3, lookahead: f32) -> bool {
    let fwd = flat(forward).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return false;
    }
    let rel = flat(obstacle_pos - car_pos);
    let along = rel.dot(fwd);
    if !(0.0..=lookahead).contains(&along) {
        return false;
    }
    let lateral = rel.x * fwd.z - rel.z * fwd.x;
    lateral.abs() <= PLAYER_BLOCK_HALF_WIDTH
}

/// True when an obstacle (the player in a car or on foot, any physical car, or a
/// pedestrian) at `obstacle_pos` lies in the short corridor ahead of a car at
/// `car_pos` facing `forward`: up to 10 m ahead and within +/-2 m laterally.
pub fn player_in_path(car_pos: Vec3, forward: Vec3, obstacle_pos: Vec3) -> bool {
    obstacle_in_path(car_pos, forward, obstacle_pos, PLAYER_BLOCK_DISTANCE)
}

/// Nearest room (metres the car centre may still advance) among obstacles inside
/// the forward corridor of `lookahead` metres. Smaller values come from the
/// obstacle closest ahead.
fn blocking_obstacle_room(
    car_pos: Vec3,
    forward: Vec3,
    obstacles: &[Vec3],
    lookahead: f32,
) -> Option<f32> {
    let fwd = flat(forward).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return None;
    }
    let mut nearest: Option<f32> = None;
    for &obstacle_pos in obstacles {
        if obstacle_in_path(car_pos, forward, obstacle_pos, lookahead) {
            let along = flat(obstacle_pos - car_pos).dot(fwd).max(0.0);
            let room = (along - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
            nearest = Some(match nearest {
                Some(current) => current.min(room),
                None => room,
            });
        }
    }
    nearest
}

/// Arc distance the car may still advance along a turn curve before its front
/// bumper reaches an obstacle inside the swept corridor, or None when the
/// remaining curve is clear. Samples the curve forward along its tangent so a
/// turning car stops for obstacles on the crosswalk it is about to pass.
fn turn_obstacle_room(
    curve: &TurnCurve,
    distance: f32,
    obstacles: &[Vec3],
    lookahead: f32,
) -> Option<f32> {
    let length = curve.length;
    if length <= 1e-3 {
        return None;
    }
    let start = distance.clamp(0.0, length);
    let end = (start + lookahead).min(length);
    let half_step = TURN_CORRIDOR_STEP * 0.5;
    let sample_count = ((end - start) / TURN_CORRIDOR_STEP).ceil() as usize;
    let mut nearest: Option<f32> = None;
    for i in 0..=sample_count {
        let step = (start + i as f32 * TURN_CORRIDOR_STEP).min(end);
        let t = (step / length).clamp(0.0, 1.0);
        let p = curve.point(t);
        let dir = curve.tangent(t);
        for &obstacle in obstacles {
            let rel = flat(obstacle - p);
            let lateral = rel.x * dir.z - rel.z * dir.x;
            if lateral.abs() > PLAYER_BLOCK_HALF_WIDTH {
                continue;
            }
            let along = rel.dot(dir);
            if along.abs() > half_step {
                continue;
            }
            let station = step + along;
            if station < start {
                continue;
            }
            let room = (station - start - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
            nearest = Some(nearest.map_or(room, |current: f32| current.min(room)));
        }
    }
    nearest
}

/// True when a spawn point is too close to the player or sits in the forward view
/// corridor right in front of the player/camera.
fn spawn_point_blocked_by_player(player_pos: Vec3, player_forward: Vec3, point: Vec3) -> bool {
    let rel = flat(point - player_pos);
    if rel.length_squared() < PLAYER_SPAWN_CLEARANCE * PLAYER_SPAWN_CLEARANCE {
        return true;
    }
    let fwd = flat(player_forward).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return false;
    }
    let along = rel.dot(fwd);
    if along <= 0.0 || along > PLAYER_FRONT_CLEARANCE {
        return false;
    }
    let lateral = rel.x * fwd.z - rel.z * fwd.x;
    lateral.abs() <= PLAYER_FRONT_HALF_WIDTH
}

/// Highest speed (m/s) from which the car can still stop within `distance` at
/// `MAX_BRAKE`.
fn speed_limit_for_distance(distance: f32) -> f32 {
    if distance <= 0.0 {
        0.0
    } else {
        (2.0 * MAX_BRAKE * distance).sqrt()
    }
}

/// Obstacle look-ahead for a car cruising at `cruise`: the distance it needs
/// to stop braking comfortably at `COMFORT_BRAKE`, plus a margin, and at least
/// `OBSTACLE_LOOKAHEAD_MIN`.
fn obstacle_lookahead(cruise: f32) -> f32 {
    (cruise * cruise / (2.0 * COMFORT_BRAKE) + OBSTACLE_LOOKAHEAD_MARGIN)
        .max(OBSTACLE_LOOKAHEAD_MIN)
}

/// Highest speed (m/s) from which the car can stop within `distance` at the
/// comfortable deceleration `COMFORT_BRAKE`. Obstacles use this instead of the
/// hard `MAX_BRAKE` limit so cars slow down smoothly well before the cap.
fn obstacle_speed_limit(distance: f32) -> f32 {
    if distance <= 0.0 {
        0.0
    } else {
        (2.0 * COMFORT_BRAKE * distance).sqrt()
    }
}

/// Smoothly moves `current` toward `target` using the acceleration limit and a
/// `brake` deceleration limit.
fn approach_speed_with_brake(current: f32, target: f32, dt: f32, brake: f32) -> f32 {
    if current < target {
        (current + MAX_ACCEL * dt).min(target)
    } else {
        (current - brake * dt).max(target)
    }
}

/// Advances lane progress without ever passing `stop_cap`.
fn stop_position_after(progress: f32, advance: f32, stop_cap: f32) -> f32 {
    (progress + advance).min(stop_cap)
}

/// Shared mesh/material handles for NPC cars, built lazily on first spawn.
#[derive(Resource, Clone)]
pub struct NpcCarAssets {
    chassis_mesh: Handle<Mesh>,
    roof_mesh: Handle<Mesh>,
    body_colors: Vec<Handle<StandardMaterial>>,
    roof_material: Handle<StandardMaterial>,
}

impl NpcCarAssets {
    fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let chassis_mesh = meshes.add(Cuboid::new(CAR_WIDTH, CHASSIS_HEIGHT, CAR_LENGTH));
        let roof_mesh = meshes.add(Cuboid::new(ROOF_WIDTH, ROOF_HEIGHT, ROOF_LENGTH));
        let body_colors = BODY_COLORS
            .iter()
            .map(|hex| {
                materials.add(StandardMaterial {
                    base_color: Srgba::hex(hex).unwrap().into(),
                    perceptual_roughness: 0.45,
                    metallic: 0.3,
                    ..default()
                })
            })
            .collect();
        let roof_material = materials.add(StandardMaterial {
            base_color: Srgba::hex(ROOF_COLOR).unwrap().into(),
            perceptual_roughness: 0.2,
            metallic: 0.5,
            ..default()
        });
        Self {
            chassis_mesh,
            roof_mesh,
            body_colors,
            roof_material,
        }
    }
}

/// One NPC's along-lane position used to keep spawns spaced apart.
struct LaneOccupancy {
    edge: usize,
    from: usize,
    /// Along-lane coordinate: progress on the lane, lane end + turn distance for a
    /// car turning off it, and a negative remaining-curve coordinate for the lane it
    /// is about to enter.
    coord: f32,
}

impl LaneOccupancy {
    fn push_for_car(graph: &RoadGraph, car: &NpcCar, out: &mut Vec<Self>) {
        match car.turn {
            Some(turn) => {
                out.push(Self {
                    edge: car.edge,
                    from: car.from,
                    coord: LANE_LENGTH + turn.distance,
                });
                let to = graph.other(car.edge, car.from);
                out.push(Self {
                    edge: turn.next_edge,
                    from: to,
                    coord: -(turn.curve.length - turn.distance),
                });
            }
            None => out.push(Self {
                edge: car.edge,
                from: car.from,
                coord: car.progress,
            }),
        }
    }
}

pub struct LoadedLaneCache {
    chunks: HashSet<IVec2>,
    lanes: Vec<(usize, usize)>,
    length: f32,
}

/// Directed lanes with any sampled point in `active` plus the loaded lane length.
fn scan_active_lanes(graph: &RoadGraph, active: &HashSet<IVec2>) -> (Vec<(usize, usize)>, f32) {
    let mut lanes = Vec::new();
    let mut loaded_length = 0.0;
    if active.is_empty() {
        return (lanes, loaded_length);
    }
    let step = LANE_LENGTH / LANE_SAMPLES as f32;
    for (edge, road) in graph.edges.iter().enumerate() {
        for from in [road.a, road.b] {
            let (start, end) = graph.lane(edge, from);
            let mut touched = false;
            for sample in 0..LANE_SAMPLES {
                let t = (sample as f32 + 0.5) / LANE_SAMPLES as f32;
                if active.contains(&chunk_of(start.lerp(end, t))) {
                    touched = true;
                    loaded_length += step;
                }
            }
            if touched {
                lanes.push((edge, from));
            }
        }
    }
    (lanes, loaded_length)
}

#[derive(Clone, Copy)]
struct TurnSnapshot {
    next_edge: usize,
    to: usize,
    distance: f32,
    curve: TurnCurve,
}

/// Immutable per-frame snapshot of one NPC used for car-following queries.
struct NpcSnapshot {
    entity: Entity,
    edge: usize,
    from: usize,
    progress: f32,
    turn: Option<TurnSnapshot>,
}

impl NpcSnapshot {
    fn new(entity: Entity, graph: &RoadGraph, car: &NpcCar) -> Self {
        let turn = car.turn.map(|turn| TurnSnapshot {
            next_edge: turn.next_edge,
            to: graph.other(car.edge, car.from),
            distance: turn.distance,
            curve: turn.curve,
        });
        Self {
            entity,
            edge: car.edge,
            from: car.from,
            progress: car.progress,
            turn,
        }
    }

    /// Ground position and unit forward direction of this car.
    fn pose(&self, graph: &RoadGraph) -> (Vec3, Vec3) {
        if let Some(turn) = self.turn {
            let t = (turn.distance / turn.curve.length.max(1e-3)).clamp(0.0, 1.0);
            (turn.curve.point(t), turn.curve.tangent(t))
        } else {
            let (start, end) = graph.lane(self.edge, self.from);
            let dir = flat(end - start).normalize_or_zero();
            (start + dir * self.progress, dir)
        }
    }
}

/// Ground position and unit forward direction of a car from its live state.
fn car_pose(graph: &RoadGraph, car: &NpcCar) -> (Vec3, Vec3) {
    if let Some(turn) = car.turn {
        let t = (turn.distance / turn.curve.length.max(1e-3)).clamp(0.0, 1.0);
        (turn.curve.point(t), turn.curve.tangent(t))
    } else {
        let (start, end) = graph.lane(car.edge, car.from);
        let dir = flat(end - start).normalize_or_zero();
        (start + dir * car.progress, dir)
    }
}

/// Centre-to-centre path distance to the closest car ahead of `index`.
/// Covers the same lane, cars turning off that lane, the front of the next lane for
/// a turning car, and other NPCs still turning into the same exit lane.
fn nearest_ahead(snapshots: &[NpcSnapshot], index: usize) -> Option<f32> {
    let me = &snapshots[index];
    let mut best: Option<f32> = None;
    let mut consider = |distance: f32| {
        if distance > 0.0 && best.map_or(true, |b| distance < b) {
            best = Some(distance);
        }
    };
    for (i, other) in snapshots.iter().enumerate() {
        if i == index {
            continue;
        }
        match (me.turn, other.turn) {
            (None, None) => {
                if other.edge == me.edge && other.from == me.from && other.progress > me.progress {
                    consider(other.progress - me.progress);
                }
            }
            (None, Some(other_turn)) => {
                if other.edge == me.edge && other.from == me.from {
                    consider((LANE_LENGTH - me.progress) + other_turn.distance);
                }
            }
            (Some(my_turn), None) => {
                if other.edge == my_turn.next_edge && other.from == my_turn.to {
                    consider((my_turn.curve.length - my_turn.distance) + other.progress);
                }
            }
            (Some(my_turn), Some(other_turn)) => {
                // Another NPC turning into the same exit lane, whether it came from our
                // lane or another approach, is ahead while it is closer to the lane start.
                let my_remaining = my_turn.curve.length - my_turn.distance;
                let other_remaining = other_turn.curve.length - other_turn.distance;
                if other_turn.next_edge == my_turn.next_edge
                    && other_turn.to == my_turn.to
                    && other_remaining < my_remaining - 1e-4
                {
                    consider(my_remaining - other_remaining);
                }
            }
        }
    }
    best
}

/// Smallest along-lane coordinate among NPCs occupying or about to enter lane
/// `(edge, from)`: cars already on it at `progress`, and cars still turning into it
/// at `-(remaining curve distance)`.
fn nearest_entering_lane(
    snapshots: &[NpcSnapshot],
    index: usize,
    edge: usize,
    from: usize,
) -> Option<f32> {
    snapshots
        .iter()
        .enumerate()
        .filter_map(|(i, other)| {
            if i == index {
                return None;
            }
            match other.turn {
                None if other.edge == edge && other.from == from => Some(other.progress),
                Some(turn) if turn.next_edge == edge && turn.to == from => {
                    Some(-(turn.curve.length - turn.distance))
                }
                _ => None,
            }
        })
        .min_by(|a, b| a.total_cmp(b))
}

/// Spawns NPC cars on lanes of loaded chunks up to the density target and despawns
/// cars whose current chunk is no longer active.
pub fn traffic_spawn_system(
    mut commands: Commands,
    graph: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    npcs: Query<(Entity, &NpcCar, &Transform), With<NpcCar>>,
    player: Query<&Transform, (With<Player>, Without<NpcCar>)>,
    assets: Option<Res<NpcCarAssets>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cache: Local<Option<LoadedLaneCache>>,
    mut rng: Local<Option<StdRng>>,
) {
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(SPAWN_SEED));

    let mut occupancy: Vec<LaneOccupancy> = Vec::new();
    let mut alive = 0usize;
    for (entity, car, transform) in &npcs {
        if !active.0.contains(&chunk_of(transform.translation)) {
            commands.entity(entity).despawn();
            continue;
        }
        alive += 1;
        LaneOccupancy::push_for_car(&graph, car, &mut occupancy);
    }
    if alive >= MAX_NPC {
        return;
    }

    let chunks_changed = cache.as_ref().map_or(true, |c| c.chunks != active.0);
    if chunks_changed {
        let (lanes, length) = scan_active_lanes(&graph, &active.0);
        *cache = Some(LoadedLaneCache {
            chunks: active.0.clone(),
            lanes,
            length,
        });
    }
    let Some(cache) = cache.as_ref() else {
        return;
    };
    let target = npc_target(cache.length);
    if alive >= target || cache.lanes.is_empty() {
        return;
    }

    let player_pose = player.single().ok().map(|tf| {
        (
            tf.translation,
            flat(tf.rotation * Vec3::Z).normalize_or_zero(),
        )
    });

    let assets_owned: NpcCarAssets;
    let assets: &NpcCarAssets = match &assets {
        Some(existing) => &**existing,
        None => {
            assets_owned = NpcCarAssets::build(&mut meshes, &mut materials);
            commands.insert_resource(assets_owned.clone());
            &assets_owned
        }
    };

    let mut spawned = 0usize;
    for _ in 0..SPAWN_TRIES_PER_FRAME {
        if alive >= target || spawned >= SPAWN_ATTEMPTS_PER_FRAME {
            break;
        }
        let &(edge, from) = &cache.lanes[rng.random_range(0..cache.lanes.len())];
        let progress = rng.random_range(SPAWN_PROGRESS_MIN..=SPAWN_PROGRESS_MAX);
        let (start, end) = graph.lane(edge, from);
        let dir = flat(end - start).normalize_or_zero();
        let ground = start + dir * progress;
        if !active.0.contains(&chunk_of(ground)) {
            continue;
        }
        if let Some((player_pos, player_forward)) = player_pose {
            if spawn_point_blocked_by_player(player_pos, player_forward, ground) {
                continue;
            }
        }
        let clear = spawn_position_clear(
            progress,
            occupancy
                .iter()
                .filter(|o| o.edge == edge && o.from == from)
                .map(|o| o.coord),
            SPAWN_LANE_CLEARANCE,
        );
        if !clear {
            continue;
        }
        let color = assets.body_colors[rng.random_range(0..assets.body_colors.len())].clone();
        let cruise = rng.random_range(CRUISE_MIN..=CRUISE_MAX);
        spawn_npc_car(
            &mut commands,
            assets,
            &color,
            NpcCar {
                edge,
                from,
                progress,
                speed: cruise,
                cruise,
                next_edge: None,
                turn: None,
            },
            ground + Vec3::Y * CAR_CENTER_Y,
            yaw_rotation(dir),
        );
        occupancy.push(LaneOccupancy {
            edge,
            from,
            coord: progress,
        });
        alive += 1;
        spawned += 1;
    }
}

/// Builds the kinematic car body (chassis + roof mesh children) and its collider.
fn spawn_npc_car(
    commands: &mut Commands,
    assets: &NpcCarAssets,
    body_material: &Handle<StandardMaterial>,
    car: NpcCar,
    position: Vec3,
    rotation: Quat,
) -> Entity {
    let parent = commands
        .spawn((
            Name::new("npc-car"),
            car,
            Transform::from_translation(position).with_rotation(rotation),
            Visibility::Inherited,
            RigidBody::KinematicPositionBased,
            Collider::cuboid(CAR_WIDTH * 0.5, CAR_HEIGHT * 0.5, CAR_LENGTH * 0.5),
            ColliderScale::Absolute(Vec3::ONE),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ))
        .id();
    commands.spawn((
        Mesh3d(assets.chassis_mesh.clone()),
        MeshMaterial3d(body_material.clone()),
        Transform::from_xyz(0.0, CHASSIS_CENTER_Y - CAR_CENTER_Y, 0.0),
        ChildOf(parent),
    ));
    commands.spawn((
        Mesh3d(assets.roof_mesh.clone()),
        MeshMaterial3d(assets.roof_material.clone()),
        Transform::from_xyz(0.0, ROOF_CENTER_Y - CAR_CENTER_Y, ROOF_Z_OFFSET),
        ChildOf(parent),
    ));
    parent
}

/// Moves NPC cars along lanes, turns at intersections, obeys signals, keeps distance
/// from the car ahead, and stops for the player or any physical car in front of it.
pub fn traffic_drive_system(
    time: Res<Time>,
    graph: Res<RoadGraph>,
    mut npcs: Query<(Entity, &mut NpcCar, &mut Transform), With<NpcCar>>,
    obstacles: Query<
        &Transform,
        (
            Or<(With<Player>, With<Car>, With<Pedestrian>)>,
            Without<NpcCar>,
        ),
    >,
    mut rng: Local<Option<StdRng>>,
) {
    let dt = time.delta_secs().min(0.1);
    if dt <= 0.0 || npcs.is_empty() {
        return;
    }
    let now = time.elapsed_secs();
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(DRIVE_SEED));
    // Player in a car or on foot, plus every physical car including parked ones.
    let obstacle_positions: Vec<Vec3> = obstacles.iter().map(|tf| tf.translation).collect();

    let snapshots: Vec<NpcSnapshot> = npcs
        .iter()
        .map(|(entity, car, _)| NpcSnapshot::new(entity, &graph, car))
        .collect();

    for (entity, mut car, mut transform) in npcs.iter_mut() {
        let Some(index) = snapshots.iter().position(|s| s.entity == entity) else {
            continue;
        };
        let me = &snapshots[index];
        let (my_pos, my_forward) = me.pose(&graph);
        // Only obstacles within the filter radius can block this car this frame.
        let nearby_obstacles: Vec<Vec3> = obstacle_positions
            .iter()
            .copied()
            .filter(|pos| {
                flat(*pos - my_pos).length_squared()
                    <= OBSTACLE_FILTER_DISTANCE * OBSTACLE_FILTER_DISTANCE
            })
            .collect();
        let lookahead = obstacle_lookahead(car.cruise);
        let mut target_speed = car.cruise;

        if car.turn.is_none() {
            let to = graph.other(car.edge, car.from);
            if car.next_edge.is_none() && LANE_LENGTH - car.progress <= NEXT_EDGE_LOOKAHEAD {
                car.next_edge = Some(choose_next_edge(&graph, car.edge, car.from, &mut *rng));
            }
            let mut stop_cap = f32::INFINITY;

            if let Some(center_dist) = nearest_ahead(&snapshots, index) {
                let room = center_dist - CAR_LENGTH - MIN_FOLLOW_GAP;
                target_speed = target_speed.min(speed_limit_for_distance(room));
                stop_cap = stop_cap.min(car.progress + room.max(0.0));
            }

            let dist_to_stop = STOP_POSITION - car.progress;
            let axis = graph.edges[car.edge].axis;
            let signal = graph.signal(to, axis, now);
            if should_stop_for_signal(signal, dist_to_stop, car.speed) {
                target_speed = target_speed.min(speed_limit_for_distance(dist_to_stop.max(0.0)));
                stop_cap = stop_cap.min(STOP_POSITION);
            }

            // Wait before the stop line when the planned exit lane has no room yet:
            // a car still on its first stretch, or another NPC still turning into it.
            if dist_to_stop > 0.0 {
                if let Some(next_edge) = car.next_edge {
                    if let Some(p) = nearest_entering_lane(&snapshots, index, next_edge, to) {
                        if p < CAR_LENGTH + MIN_FOLLOW_GAP {
                            target_speed = target_speed.min(speed_limit_for_distance(dist_to_stop));
                            stop_cap = stop_cap.min(STOP_POSITION);
                        }
                    }
                }
            }

            let mut obstacle_limit = f32::INFINITY;
            if let Some(room) =
                blocking_obstacle_room(my_pos, my_forward, &nearby_obstacles, lookahead)
            {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_cap = stop_cap.min(car.progress + room);
            }

            target_speed = target_speed.clamp(0.0, car.cruise);
            let brake = if target_speed <= obstacle_limit + 1e-6 {
                COMFORT_BRAKE
            } else {
                MAX_BRAKE
            };
            car.speed = approach_speed_with_brake(car.speed, target_speed, dt, brake);

            let capped = stop_cap.min(LANE_LENGTH);
            let advance = car.speed * dt;
            let new_progress = stop_position_after(car.progress, advance, capped);
            if new_progress < LANE_LENGTH - 1e-4 {
                car.progress = new_progress;
                if capped < LANE_LENGTH - 1e-4 && new_progress >= capped - 1e-4 {
                    // Keep the cap as the hard safety limit; speed keeps decaying
                    // toward the zero target while the car is held here.
                    car.progress = capped;
                }
            } else {
                // Crossed the lane end: enter the intersection on a Bezier turn curve.
                let next_edge = car
                    .next_edge
                    .unwrap_or_else(|| choose_next_edge(&graph, car.edge, car.from, &mut *rng));
                let leftover = (car.progress + advance - LANE_LENGTH).max(0.0);
                let (start, end) = graph.lane(car.edge, car.from);
                let in_dir = flat(end - start).normalize_or_zero();
                let (next_start, next_end) = graph.lane(next_edge, to);
                let out_dir = flat(next_end - next_start).normalize_or_zero();
                let curve = TurnCurve::new(end, next_start, in_dir, out_dir);
                car.progress = LANE_LENGTH;
                car.next_edge = None;
                if leftover >= curve.length - 1e-4 {
                    car.edge = next_edge;
                    car.from = to;
                    car.progress = (leftover - curve.length).min(LANE_LENGTH);
                    car.turn = None;
                } else {
                    car.turn = Some(NpcTurn {
                        next_edge,
                        distance: leftover,
                        curve,
                    });
                }
            }
        } else if let Some(mut turn) = car.turn {
            // Inside the intersection: signals no longer apply, keep following the
            // next lane's front (including other merging turners) and obstacles.
            let to = graph.other(car.edge, car.from);
            let mut stop_distance = f32::INFINITY;
            if let Some(center_dist) = nearest_ahead(&snapshots, index) {
                let room = center_dist - CAR_LENGTH - MIN_FOLLOW_GAP;
                target_speed = target_speed.min(speed_limit_for_distance(room));
                stop_distance = stop_distance.min(turn.distance + room.max(0.0));
            }
            // Check both the straight corridor ahead of the current tangent and the
            // corridor swept by the rest of the curve (e.g. a pedestrian on the
            // crosswalk the car is turning across).
            let mut obstacle_limit = f32::INFINITY;
            let straight_room =
                blocking_obstacle_room(my_pos, my_forward, &nearby_obstacles, lookahead);
            let curve_room = turn_obstacle_room(
                &turn.curve,
                turn.distance,
                &nearby_obstacles,
                lookahead,
            );
            let room = match (straight_room, curve_room) {
                (Some(straight), Some(curve)) => Some(straight.min(curve)),
                (straight, curve) => straight.or(curve),
            };
            if let Some(room) = room {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_distance = stop_distance.min(turn.distance + room);
            }

            target_speed = target_speed.clamp(0.0, car.cruise);
            let brake = if target_speed <= obstacle_limit + 1e-6 {
                COMFORT_BRAKE
            } else {
                MAX_BRAKE
            };
            car.speed = approach_speed_with_brake(car.speed, target_speed, dt, brake);

            let target_distance = turn.distance + car.speed * dt;
            let stop_at = stop_distance.min(turn.curve.length);
            if target_distance < stop_at - 1e-5 {
                turn.distance = target_distance;
                car.turn = Some(turn);
            } else if stop_distance < turn.curve.length - 1e-4 && target_distance >= stop_distance {
                turn.distance = stop_distance.max(turn.distance);
                car.turn = Some(turn);
            } else {
                // Curve finished: continue on the next lane.
                let remaining_cap = (stop_distance - turn.curve.length).max(0.0);
                let leftover = (target_distance - turn.curve.length)
                    .max(0.0)
                    .min(remaining_cap)
                    .min(LANE_LENGTH);
                car.edge = turn.next_edge;
                car.from = to;
                car.progress = leftover;
                car.turn = None;
                car.next_edge = None;
            }
        }

        let (ground_pos, forward) = car_pose(&graph, &car);
        transform.translation = ground_pos + Vec3::Y * CAR_CENTER_Y;
        transform.rotation = yaw_rotation(forward);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BLOCK;

    fn lane_dir(graph: &RoadGraph, edge: usize, from: usize) -> Vec3 {
        let (start, end) = graph.lane(edge, from);
        flat(end - start).normalize()
    }

    #[test]
    fn straight_is_preferred_but_turns_happen_at_interior_nodes() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2; // interior node
        assert_eq!(g.node_edges[node].len(), 4);
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let in_dir = lane_dir(&g, edge, from);
        let mut rng = StdRng::seed_from_u64(7);
        let mut straight = 0;
        let mut turns = HashSet::new();
        for _ in 0..4000 {
            let next = choose_next_edge(&g, edge, from, &mut rng);
            assert_ne!(next, edge, "U-turn must never be chosen");
            assert!(g.node_edges[node].contains(&next));
            let out_dir = lane_dir(&g, next, node);
            if in_dir.dot(out_dir) > 0.7 {
                straight += 1;
            } else {
                turns.insert(next);
            }
        }
        assert!(straight > 2000, "straight should dominate: {straight}/4000");
        assert_eq!(
            turns.len(),
            2,
            "both perpendicular turns should be reachable"
        );
    }

    #[test]
    fn border_intersections_never_choose_u_turn() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        // Corner nodes have degree 2: only the perpendicular edge is legal.
        let last = crate::GRID - 1;
        for corner in [
            0usize,
            last,
            last * crate::GRID,
            crate::GRID * crate::GRID - 1,
        ] {
            assert_eq!(g.node_edges[corner].len(), 2);
            let edge = g.node_edges[corner][0];
            let from = g.other(edge, corner);
            let expected = g.node_edges[corner][1];
            let mut rng = StdRng::seed_from_u64(9 + corner as u64);
            for _ in 0..200 {
                assert_eq!(choose_next_edge(&g, edge, from, &mut rng), expected);
            }
        }
        // Boundary (non-corner) node has degree 3: straight or the inward turn.
        let boundary = 1;
        assert_eq!(g.node_edges[boundary].len(), 3);
        let edge = g.node_edges[boundary][0];
        let from = g.other(edge, boundary);
        let legal: Vec<usize> = g.node_edges[boundary]
            .iter()
            .copied()
            .filter(|&e| e != edge)
            .collect();
        assert_eq!(legal.len(), 2);
        let mut rng = StdRng::seed_from_u64(11);
        let mut seen = HashSet::new();
        for _ in 0..1000 {
            let next = choose_next_edge(&g, edge, from, &mut rng);
            assert_ne!(next, edge);
            assert!(legal.contains(&next));
            seen.insert(next);
        }
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn turn_curve_matches_lane_endpoints_and_tangents() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let (_, end) = g.lane(edge, from);
        let in_dir = lane_dir(&g, edge, from);
        let mut kinds = 0;
        for &next_edge in &g.node_edges[node] {
            if next_edge == edge {
                continue;
            }
            let next_to = g.other(next_edge, node);
            let out_dir = flat(g.nodes[next_to] - g.nodes[node]).normalize();
            let (next_start, _) = g.lane(next_edge, node);
            let curve = TurnCurve::new(end, next_start, in_dir, out_dir);
            assert!(curve.p0.distance(end) < 1e-5);
            assert!(curve.p2.distance(next_start) < 1e-5);
            assert!(curve.point(0.0).distance(end) < 1e-5);
            assert!(curve.point(1.0).distance(next_start) < 1e-5);
            assert!(curve.length > 0.0);
            assert!(curve.tangent(0.0).dot(in_dir) > 0.999);
            assert!(curve.tangent(1.0).dot(out_dir) > 0.999);
            // Consecutive samples stay close: the turn is continuous inside the junction.
            let mut prev = curve.point(0.0);
            for i in 1..=16 {
                let p = curve.point(i as f32 / 16.0);
                assert!(p.distance(prev) < 2.5);
                prev = p;
            }
            if in_dir.dot(out_dir) > 0.9 {
                assert!((curve.length - end.distance(next_start)).abs() < 1e-2);
            }
            kinds += 1;
        }
        assert_eq!(kinds, 3);
    }

    #[test]
    fn signal_stop_decisions() {
        assert!(!should_stop_for_signal(Signal::Green, 5.0, 12.0));
        assert!(should_stop_for_signal(Signal::Red, 5.0, 12.0));
        assert!(should_stop_for_signal(Signal::Red, 0.0, 0.0));
        // Already past the stop position: clear the intersection.
        assert!(!should_stop_for_signal(Signal::Red, -0.5, 12.0));
        let stopping_distance = 12.0 * 12.0 / (2.0 * COMFORT_BRAKE);
        assert!(should_stop_for_signal(
            Signal::Yellow,
            stopping_distance + 0.1,
            12.0
        ));
        assert!(!should_stop_for_signal(
            Signal::Yellow,
            stopping_distance - 0.1,
            12.0
        ));
        assert!(!should_stop_for_signal(Signal::Yellow, 5.0, 12.0));
    }

    #[test]
    fn red_signal_stop_never_crosses_stop_line() {
        let mut progress = STOP_POSITION - 25.0;
        let mut speed = 12.0;
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let distance = STOP_POSITION - progress;
            let target = if should_stop_for_signal(Signal::Red, distance, speed) {
                speed_limit_for_distance(distance.max(0.0))
            } else {
                12.0
            };
            speed = approach_speed_with_brake(speed, target, dt, MAX_BRAKE);
            if should_stop_for_signal(Signal::Red, distance, speed) {
                progress = stop_position_after(progress, speed * dt, STOP_POSITION);
            } else {
                progress += speed * dt;
            }
        }
        assert!(progress <= STOP_POSITION + 1e-4);
        assert!((progress - STOP_POSITION).abs() < 1e-3);
        assert!(speed < 1e-3, "car should be stopped, speed={speed}");
        // The front bumper stays behind the stop line (lane end) with clearance.
        let bumper = STOP_POSITION + CAR_HALF_LENGTH;
        assert!(bumper < LANE_LENGTH);
        assert!((LANE_LENGTH - bumper - 0.5).abs() < 1e-4);
    }

    #[test]
    fn spawn_spacing_rejects_nearby_cars() {
        assert!(!spawn_position_clear(50.0, [44.0], SPAWN_LANE_CLEARANCE));
        assert!(!spawn_position_clear(50.0, [57.5], SPAWN_LANE_CLEARANCE));
        assert!(!spawn_position_clear(50.0, [50.0], SPAWN_LANE_CLEARANCE));
        assert!(spawn_position_clear(
            50.0,
            [38.0, 62.0],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(spawn_position_clear(
            50.0,
            [10.0, 90.0],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(spawn_position_clear(50.0, [], SPAWN_LANE_CLEARANCE));
    }

    #[test]
    fn player_blocks_car_in_front_corridor() {
        let car = Vec3::new(10.0, CAR_CENTER_Y, 10.0);
        let fwd = Vec3::Z;
        assert!(player_in_path(car, fwd, car + Vec3::new(0.0, 0.0, 5.0)));
        assert!(player_in_path(car, fwd, car + Vec3::new(1.9, 0.0, 10.0)));
        assert!(!player_in_path(car, fwd, car + Vec3::new(2.1, 0.0, 5.0)));
        assert!(!player_in_path(car, fwd, car + Vec3::new(0.0, 0.0, 10.5)));
        assert!(!player_in_path(car, fwd, car + Vec3::new(0.0, 0.0, -2.0)));
        assert!(player_in_path(car, Vec3::X, car + Vec3::new(8.0, 0.0, 1.5)));
        assert!(!player_in_path(
            car,
            Vec3::X,
            car + Vec3::new(8.0, 0.0, 2.5)
        ));
    }

    #[test]
    fn spawn_points_avoid_player_and_camera_front() {
        let player = Vec3::ZERO;
        let fwd = Vec3::Z;
        assert!(spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, 30.0)
        ));
        assert!(spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, -30.0)
        ));
        assert!(!spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, -41.0)
        ));
        assert!(!spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(41.0, 0.0, 0.0)
        ));
        // Far enough from the player, but still in the forward view corridor.
        assert!(spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(5.0, 0.0, 60.0)
        ));
        assert!(spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, 79.0)
        ));
        assert!(!spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, 81.0)
        ));
        assert!(!spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(20.0, 0.0, 60.0)
        ));
        assert!(!spawn_point_blocked_by_player(
            player,
            fwd,
            Vec3::new(0.0, 0.0, -60.0)
        ));
    }

    #[test]
    fn npc_target_scales_with_loaded_lanes_and_caps() {
        assert_eq!(npc_target(0.0), 0);
        assert_eq!(npc_target(METERS_PER_NPC * 10.0), 10);
        assert!(npc_target(10_000.0) < MAX_NPC);
        assert_eq!(npc_target(METERS_PER_NPC * 1000.0), MAX_NPC);
    }

    #[test]
    fn loaded_lanes_only_cover_active_chunks() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let (lanes, length) = scan_active_lanes(&g, &HashSet::new());
        assert!(lanes.is_empty());
        assert_eq!(length, 0.0);

        let active: HashSet<IVec2> = [IVec2::new(-1, -1)].into_iter().collect();
        let (lanes, length) = scan_active_lanes(&g, &active);
        assert!(!lanes.is_empty());
        assert!(length > 0.0);
        let total_lanes = g.edges.len() * 2;
        assert!(lanes.len() <= total_lanes);
        assert!(length <= total_lanes as f32 * LANE_LENGTH + 1e-3);
        for &(edge, from) in &lanes {
            assert!(edge < g.edges.len());
            assert!(from == g.edges[edge].a || from == g.edges[edge].b);
        }
    }

    #[test]
    fn blocking_obstacles_use_nearest_car_or_person_ahead() {
        let car = Vec3::new(0.0, CAR_CENTER_Y, 0.0);
        let fwd = Vec3::Z;
        // A parked car 9 m ahead and an on-foot player 6 m ahead: the nearer wins.
        let room_near = (6.0 - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        let room_far = (9.0 - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        let obstacles = [
            car + Vec3::new(0.0, 0.0, 9.0),
            car + Vec3::new(1.0, 0.0, 6.0),
        ];
        let room = blocking_obstacle_room(car, fwd, &obstacles, PLAYER_BLOCK_DISTANCE).unwrap();
        assert!((room - room_near).abs() < 1e-4);
        assert!(room_near < room_far);
        // Obstacles behind or outside the lateral corridor do not block the car.
        let ignored = [
            car + Vec3::new(0.0, 0.0, -4.0),
            car + Vec3::new(3.0, 0.0, 5.0),
            car + Vec3::new(0.0, 0.0, 12.0),
        ];
        assert!(blocking_obstacle_room(car, fwd, &ignored, PLAYER_BLOCK_DISTANCE).is_none());
        assert!(blocking_obstacle_room(car, fwd, &[], PLAYER_BLOCK_DISTANCE).is_none());
        // The longer obstacle look-ahead does see the obstacle 12 m ahead.
        let long = PLAYER_BLOCK_DISTANCE.max(20.0);
        assert!(blocking_obstacle_room(car, fwd, &ignored, long).is_some());
    }

    fn snapshot_turning(
        edge: usize,
        from: usize,
        next_edge: usize,
        to: usize,
        distance: f32,
        length: f32,
    ) -> NpcSnapshot {
        let curve = TurnCurve {
            p0: Vec3::ZERO,
            p1: Vec3::new(0.0, 0.0, length * 0.5),
            p2: Vec3::new(0.0, 0.0, length),
            length,
        };
        NpcSnapshot {
            entity: Entity::PLACEHOLDER,
            edge,
            from,
            progress: LANE_LENGTH,
            turn: Some(TurnSnapshot {
                next_edge,
                to,
                distance,
                curve,
            }),
        }
    }

    fn snapshot_on_lane(edge: usize, from: usize, progress: f32) -> NpcSnapshot {
        NpcSnapshot {
            entity: Entity::PLACEHOLDER,
            edge,
            from,
            progress,
            turn: None,
        }
    }

    #[test]
    fn merging_turners_count_as_cars_ahead() {
        // Two NPCs turning from different approaches into the same exit lane (20, 5).
        let me = snapshot_turning(10, 1, 20, 5, 2.0, 10.0); // 8 m left to the exit lane
        let other = snapshot_turning(11, 2, 20, 5, 7.0, 10.0); // 3 m left: ahead
        let snapshots = [me, other];
        let dist = nearest_ahead(&snapshots, 0).unwrap();
        assert!((dist - 5.0).abs() < 1e-4);
        // The trailing car does not see the one further from the exit lane start.
        assert!(nearest_ahead(&snapshots, 1).is_none());

        // A car still turning into the planned exit lane blocks the stop-line approach.
        let snapshots = [
            snapshot_on_lane(10, 1, 80.0),
            snapshot_turning(12, 3, 20, 5, 8.0, 10.0), // 2 m left to enter lane (20, 5)
            snapshot_on_lane(20, 5, 4.0),
        ];
        let coord = nearest_entering_lane(&snapshots, 0, 20, 5).unwrap();
        assert!((coord - (-2.0)).abs() < 1e-4);
        assert!(coord < CAR_LENGTH + MIN_FOLLOW_GAP);

        // Once the turner has joined and moved clear of the first stretch, it is ok.
        let cleared = [
            snapshot_on_lane(10, 1, 80.0),
            snapshot_on_lane(20, 5, CAR_LENGTH + MIN_FOLLOW_GAP),
        ];
        let coord = nearest_entering_lane(&cleared, 0, 20, 5).unwrap();
        assert!(coord >= CAR_LENGTH + MIN_FOLLOW_GAP);
    }

    fn turning_curve(edge: usize, from: usize, next_edge: usize, g: &RoadGraph) -> TurnCurve {
        let node = g.other(edge, from);
        let (_, end) = g.lane(edge, from);
        let in_dir = lane_dir(g, edge, from);
        let out_dir = lane_dir(g, next_edge, node);
        let (next_start, _) = g.lane(next_edge, node);
        TurnCurve::new(end, next_start, in_dir, out_dir)
    }

    fn station_of(curve: &TurnCurve, point: Vec3) -> f32 {
        let samples = 1000;
        let mut best = 0.0;
        let mut best_dist = f32::INFINITY;
        for i in 0..=samples {
            let s = curve.length * i as f32 / samples as f32;
            let p = curve.point(s / curve.length);
            let d = p.xz().distance(point.xz());
            if d < best_dist {
                best_dist = d;
                best = s;
            }
        }
        best
    }

    #[test]
    fn turning_car_sees_pedestrian_on_crosswalk_ahead() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let in_dir = lane_dir(&g, edge, from);
        // A perpendicular exit edge gives a turn curve through the intersection.
        let next_edge = g
            .node_edges[node]
            .iter()
            .copied()
            .find(|&e| e != edge && in_dir.dot(lane_dir(&g, e, node)).abs() < 0.5)
            .unwrap();
        let out_dir = lane_dir(&g, next_edge, node);
        let curve = turning_curve(edge, from, next_edge, &g);

        // A pedestrian on the exit arm's crosswalk, near the lane the car joins.
        let right = out_dir.cross(Vec3::Y);
        let ped = g.nodes[node]
            + out_dir * crate::SIDEWALK_CENTER
            + right * crate::LANE_OFFSET;
        let station = station_of(&curve, ped);
        let lateral = {
            let t = (station / curve.length).clamp(0.0, 1.0);
            let rel = flat(ped - curve.point(t));
            let dir = curve.tangent(t);
            (rel.x * dir.z - rel.z * dir.x).abs()
        };
        assert!(lateral < PLAYER_BLOCK_HALF_WIDTH, "lateral={lateral}");

        // A short 10 m corridor misses the crosswalk from the start of the turn,
        // while the longer obstacle look-ahead sees it immediately.
        assert!(turn_obstacle_room(&curve, 0.0, &[ped], PLAYER_BLOCK_DISTANCE).is_none());
        let lookahead = obstacle_lookahead(CRUISE_MIN);
        assert!(lookahead >= crate::SIDEWALK_CENTER);
        let early_room = turn_obstacle_room(&curve, 0.0, &[ped], lookahead)
            .expect("long look-ahead must see the crosswalk from the turn start");
        let early_expected = (station - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        assert!(
            (early_room - early_expected).abs() <= TURN_CORRIDOR_STEP,
            "early_room={early_room} expected={early_expected}"
        );

        let approach = (station - 6.0).max(0.0);
        let room = turn_obstacle_room(&curve, approach, &[ped], lookahead)
            .expect("turning car must see the pedestrian on the crosswalk ahead");
        let expected = (station - approach - CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        assert!((room - expected).abs() <= TURN_CORRIDOR_STEP, "room={room} expected={expected}");

        // The straight corridor along the initial tangent alone would miss the
        // crosswalk on the exit arm: the curve-aware check is what catches it.
        let (start, end) = g.lane(edge, from);
        let start_dir = flat(end - start).normalize();
        assert!(!player_in_path(curve.p0, start_dir, ped));

        // Once the car has passed the pedestrian it no longer blocks the turn.
        let passed = (station + 3.0).min(curve.length - 1e-3);
        if passed > station {
            assert!(turn_obstacle_room(&curve, passed, &[ped], lookahead).is_none());
        }

        // A pedestrian off the swept corridor (beyond the lateral half width) is ignored.
        let t = (station / curve.length).clamp(0.0, 1.0);
        let side = curve.tangent(t).cross(Vec3::Y);
        let off_path = ped + side * (PLAYER_BLOCK_HALF_WIDTH + 0.5);
        assert!(turn_obstacle_room(&curve, approach, &[off_path], lookahead).is_none());
        assert!(turn_obstacle_room(&curve, approach, &[], lookahead).is_none());
    }

    #[test]
    fn turning_car_brakes_to_a_stop_before_crosswalk_pedestrian() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let in_dir = lane_dir(&g, edge, from);
        let next_edge = g
            .node_edges[node]
            .iter()
            .copied()
            .find(|&e| e != edge && in_dir.dot(lane_dir(&g, e, node)).abs() < 0.5)
            .unwrap();
        let out_dir = lane_dir(&g, next_edge, node);
        let curve = turning_curve(edge, from, next_edge, &g);
        let right = out_dir.cross(Vec3::Y);
        let ped = g.nodes[node]
            + out_dir * crate::SIDEWALK_CENTER
            + right * crate::LANE_OFFSET;
        let station = station_of(&curve, ped);

        // Drive the turn branch's stopping logic: the front bumper must stop
        // before the pedestrian on the crosswalk.
        let cruise = 8.0;
        let lookahead = obstacle_lookahead(cruise);
        let mut distance = 0.0;
        let mut speed = cruise;
        let dt = 1.0 / 60.0;
        let mut passed_curve_end = false;
        for _ in 0..600 {
            let room = turn_obstacle_room(&curve, distance, &[ped], lookahead);
            let mut target_speed = cruise;
            let mut stop_distance = f32::INFINITY;
            let mut obstacle_limit = f32::INFINITY;
            if let Some(room) = room {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_distance = distance + room;
            }
            target_speed = target_speed.clamp(0.0, cruise);
            let brake = if target_speed <= obstacle_limit + 1e-6 {
                COMFORT_BRAKE
            } else {
                MAX_BRAKE
            };
            speed = approach_speed_with_brake(speed, target_speed, dt, brake);
            let target_distance = distance + speed * dt;
            let stop_at = stop_distance.min(curve.length);
            if target_distance < stop_at - 1e-5 {
                distance = target_distance;
            } else if stop_distance < curve.length - 1e-4 && target_distance >= stop_distance {
                distance = stop_distance.max(distance);
            } else {
                distance = curve.length;
                passed_curve_end = true;
                break;
            }
            if speed < 1e-4 && distance > 0.0 {
                break;
            }
        }
        assert!(!passed_curve_end, "turning car must not drive past the pedestrian");
        assert!(speed < 1e-3, "speed={speed}");
        assert!(distance > 0.0, "turning car should have advanced");
        let bumper = distance + CAR_HALF_LENGTH;
        assert!(bumper < station, "bumper={bumper} station={station}");
        // The curve corridor samples every TURN_CORRIDOR_STEP metres, so the
        // estimated clearance can be off by up to one step.
        assert!(
            bumper <= station - PLAYER_STOP_CLEARANCE + TURN_CORRIDOR_STEP + 1e-3,
            "bumper={bumper} station={station}"
        );
        assert!(distance < station - CAR_HALF_LENGTH);
    }

    #[test]
    fn cruise_car_brakes_smoothly_for_pedestrian_ahead() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let (start, end) = g.lane(edge, from);
        let dir = flat(end - start).normalize();
        let cruise = CRUISE_MIN;
        let ahead = 18.0;
        let start_progress = 20.0;
        let ped_pos = start + dir * (start_progress + ahead);
        let lookahead = obstacle_lookahead(cruise);
        assert!(
            lookahead >= ahead,
            "lookahead {lookahead} must cover the pedestrian {ahead} m ahead"
        );

        // Mirror the straight-lane obstacle logic: the car approaches at cruise
        // speed, must brake smoothly and stop before reaching the pedestrian.
        let dt = 1.0 / 60.0;
        let mut progress = start_progress;
        let mut speed = cruise;
        let mut decelerated = false;
        let mut stopped = false;
        for _ in 0..1200 {
            let car_pos = start + dir * progress;
            let mut target_speed = cruise;
            let mut stop_cap = f32::INFINITY;
            let mut obstacle_limit = f32::INFINITY;
            if let Some(room) = blocking_obstacle_room(car_pos, dir, &[ped_pos], lookahead) {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_cap = stop_cap.min(progress + room);
            }
            target_speed = target_speed.clamp(0.0, cruise);
            let brake = if target_speed <= obstacle_limit + 1e-6 {
                COMFORT_BRAKE
            } else {
                MAX_BRAKE
            };
            let previous = speed;
            speed = approach_speed_with_brake(speed, target_speed, dt, brake);
            let drop = previous - speed;
            assert!(
                drop <= COMFORT_BRAKE * dt + 1e-3,
                "speed dropped by {drop} in one step at progress {progress}"
            );
            if drop > 0.0 {
                decelerated = true;
            }
            let capped = stop_cap.min(LANE_LENGTH);
            let new_progress = stop_position_after(progress, speed * dt, capped);
            progress = new_progress;
            if capped < LANE_LENGTH - 1e-4 && progress >= capped - 1e-4 {
                progress = capped;
            }
            if decelerated && speed < 1e-4 {
                stopped = true;
                break;
            }
        }
        assert!(decelerated, "car should slow down for the pedestrian");
        assert!(stopped, "car should come to a stop, speed={speed}");
        let bumper = progress + CAR_HALF_LENGTH;
        let ped_along = start_progress + ahead;
        assert!(
            bumper <= ped_along - PLAYER_STOP_CLEARANCE + 1e-3,
            "bumper={bumper} ped={ped_along}"
        );
        assert!(progress < ped_along, "car must stay behind the pedestrian");
    }
}
