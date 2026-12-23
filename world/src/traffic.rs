// 도로 그래프 차선을 따라 달리며 신호를 지키는 NPC 차량(키네마틱)을 스폰·구동하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{Car, CarSpec, Player, STATIC_GROUP};
use bevy_rapier3d::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashSet;

use crate::{
    chunk_of, spawn_vehicle_visual, ActiveChunks, CornerGraph, PedLinkKind, PedWalker, Pedestrian,
    RoadGraph, Signal, SignalClockOffset, VehicleColor, VehicleKind, VehicleModels,
    CROSSWALK_WIDTH, LANE_LENGTH, ROAD_HALF_WIDTH, SIDEWALK_CENTER,
};

/// Upper bound on simultaneously live NPC cars near one player.
pub const MAX_NPC: usize = 60;
/// Population ceilings used by a system. Defaults to the single-player limits;
/// the headless server simulation raises them for multiple players.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpcPopulationCaps {
    pub cars: usize,
    pub peds: usize,
}

impl Default for NpcPopulationCaps {
    fn default() -> Self {
        Self {
            cars: MAX_NPC,
            peds: crate::pedestrian::MAX_PEDS,
        }
    }
}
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
/// The next edge is chosen once a car is this close to the end of its lane, early
/// enough to check the exit lane before entering the intersection.
const NEXT_EDGE_LOOKAHEAD: f32 = 28.0;
/// Random seeds for spawning and turn choice (deterministic runs).
const SPAWN_SEED: u64 = 0x5eed_7aff_1c00_0001;
const DRIVE_SEED: u64 = 0x5eed_7aff_1c00_0002;

/// Gap kept between a car's front bumper and the stop line when stopped at a signal.
const STOP_LINE_BUMPER_GAP: f32 = 0.5;
/// Spawn progress is kept away from both intersection corners.
const SPAWN_PROGRESS_MIN: f32 = 6.0;
/// Spawn progress stays at least this far before the stop position (car centre).
const SPAWN_STOP_CLEARANCE: f32 = 14.0;

/// Minimum bumper-to-bumper gap kept behind the car ahead (metres).
const MIN_FOLLOW_GAP: f32 = 8.0;
/// Acceleration limit (m/s^2).
const MAX_ACCEL: f32 = 3.0;
/// Braking limit (m/s^2).
const MAX_BRAKE: f32 = 6.0;
/// Comfortable deceleration used to decide whether a yellow light can be stopped for.
const COMFORT_BRAKE: f32 = 4.0;
/// Player blocking corridor ahead of the car's front bumper, metres.
const PLAYER_BLOCK_DISTANCE: f32 = 10.0;
/// Extra clearance kept between the bumper and a blocking player when clamped.
const PLAYER_STOP_CLEARANCE: f32 = 0.4;
/// Half length of a physical `Car` with no `VehicleKind` or `CarSpec` (the
/// original sports car).
const DEFAULT_CAR_HALF_LENGTH: f32 = 2.2;
/// Half width of a physical `Car` with no `VehicleKind` or `CarSpec` (the
/// original sports car is 2.0 m wide).
const DEFAULT_CAR_HALF_WIDTH: f32 = 1.0;
/// Half length used for pedestrians and the on-foot player character.
const PERSON_HALF_LENGTH: f32 = 0.3;
/// Half width used for pedestrians and the on-foot player character.
const PERSON_HALF_WIDTH: f32 = 0.3;
/// Minimum obstacle look-ahead ahead of a car, metres.
const OBSTACLE_LOOKAHEAD_MIN: f32 = 20.0;
/// Margin added to the comfortable stopping distance when deriving the look-ahead.
const OBSTACLE_LOOKAHEAD_MARGIN: f32 = 2.0;
/// Stopping room (m) at or below which a car holds its place behind a car obstacle. It
/// holds until that car leaves its corridor. Without the hold, a car that moves away
/// slowly (pushed, or rolling) reopens the room each frame, so the NPC keeps closing in
/// and drives on behind it.
const CAR_HOLD_ROOM: f32 = 0.1;
/// Obstacles farther than this horizontally from a car never block it; covers the
/// longest obstacle look-ahead at cruise speed plus both bodies' extents and
/// keeps the pre-filter cheap (up to 300 pedestrians are live at once). Worst
/// case: a Sedan at cruise 14 m/s (look-ahead 26.5 m) and a Bus whose projected
/// half extent is at most sqrt(5.75^2 + 1.25^2) = 5.89 m. That gives 34.7 m along
/// and 1.3 + 5.89 = 7.2 m lateral, so the centre distance stays under 35.4 m.
const OBSTACLE_FILTER_DISTANCE: f32 = 40.0;
/// Arc-length step along a turn curve when scanning for obstacles on the curve.
const TURN_CORRIDOR_STEP: f32 = 0.5;

/// Straight-through weight versus each turn's weight when picking the next edge.
const STRAIGHT_WEIGHT: f32 = 0.7;
const TURN_WEIGHT: f32 = 0.15;

/// Lane progress of the car centre when its front bumper is `STOP_LINE_BUMPER_GAP`
/// metres before the stop line (lane end).
fn stop_position(kind: VehicleKind) -> f32 {
    LANE_LENGTH - kind.dims().half_length() - STOP_LINE_BUMPER_GAP
}

/// Allowed spawn progress range (min, max) for `kind`, keeping the whole body
/// clear of both lane corners and the stop line.
fn spawn_progress_range(kind: VehicleKind) -> (f32, f32) {
    let half = kind.dims().half_length();
    let min = SPAWN_PROGRESS_MIN.max(half + STOP_LINE_BUMPER_GAP);
    let max = (stop_position(kind) - SPAWN_STOP_CLEARANCE).max(min);
    (min, max)
}

/// Centre-to-centre gap minus both body half lengths and `MIN_FOLLOW_GAP`:
/// metres the trailing car centre may still advance behind `other_half`.
fn follow_room(center_distance: f32, my_half: f32, other_half: f32) -> f32 {
    center_distance - my_half - other_half - MIN_FOLLOW_GAP
}

/// Lateral half width of the obstacle corridor: body half width plus bumper clearance.
fn obstacle_half_width(kind: VehicleKind) -> f32 {
    kind.dims().width * 0.5 + PLAYER_STOP_CLEARANCE
}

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
    // A grid intersection has at most four edges, so at most three candidates
    // other than the incoming edge; keep them on the stack (no per-call Vec).
    let mut turns = [0usize; 4];
    let mut turn_count = 0usize;
    for &cand in &graph.node_edges[to] {
        if cand == edge {
            continue;
        }
        let next = graph.other(cand, to);
        let out_dir = flat(graph.nodes[next] - graph.nodes[to]).normalize_or_zero();
        if in_dir.dot(out_dir) > 0.7 {
            straight = Some(cand);
        } else if turn_count < turns.len() {
            turns[turn_count] = cand;
            turn_count += 1;
        }
    }
    let straight_weight = if straight.is_some() {
        STRAIGHT_WEIGHT
    } else {
        0.0
    };
    let total = straight_weight + TURN_WEIGHT * turn_count as f32;
    if total <= 0.0 {
        return graph.node_edges[to]
            .iter()
            .copied()
            .find(|&cand| cand != edge)
            .unwrap_or(edge);
    }
    let mut roll = rng.random_range(0.0..total);
    if let Some(straight) = straight {
        if roll < STRAIGHT_WEIGHT || turn_count == 0 {
            return straight;
        }
        roll -= STRAIGHT_WEIGHT;
    }
    let idx = ((roll / TURN_WEIGHT) as usize).min(turn_count.saturating_sub(1));
    turns[idx]
}

/// Whether a car still on its lane, `distance_to_stop` metres from its kind's stop
/// position (front bumper `STOP_LINE_BUMPER_GAP` before the line; negative = bumper
/// already past it), must stop for `signal` at its current `speed`.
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
    npc_target_with_cap(loaded_lane_length, MAX_NPC)
}

/// Number of NPCs the loaded lane length asks for, capped at `cap`.
fn npc_target_with_cap(loaded_lane_length: f32, cap: usize) -> usize {
    ((loaded_lane_length.max(0.0) / METERS_PER_NPC).round() as usize).min(cap)
}

/// True when every other NPC along-lane coordinate is far enough from
/// `spawn_progress` (ahead or behind): the required centre distance is `min_gap`
/// plus the new car's half length and the other car's half length.
pub fn spawn_position_clear(
    spawn_progress: f32,
    spawn_half_length: f32,
    others: impl IntoIterator<Item = (f32, f32)>,
    min_gap: f32,
) -> bool {
    others.into_iter().all(|(p, other_half)| {
        (p - spawn_progress).abs() >= min_gap + spawn_half_length + other_half
    })
}

/// An obstacle (physical car or person) with its body extents, so corridor and
/// blocking-room tests add both bodies' widths and lengths instead of judging
/// centre points only.
#[derive(Clone, Copy, Debug)]
struct Obstacle {
    pos: Vec3,
    half_length: f32,
    half_width: f32,
    /// Horizontal unit forward of the obstacle body; None for people and
    /// axis-aligned fallbacks (extents are then the body half extents).
    forward: Option<Vec3>,
    /// True for pedestrians and the on-foot player, false for physical cars.
    is_person: bool,
    /// Midpoint of the crossing link a pedestrian is currently walking on.
    crossing_link_center: Option<Vec3>,
}

impl Obstacle {
    /// Body half extents (along, lateral) projected onto the axes of a corridor
    /// frame whose unit forward is `dir`: the bounding extent of the rotated
    /// body box, so a diagonally placed car is never underestimated.
    fn extents_along(&self, dir: Vec3) -> (f32, f32) {
        match self.forward {
            Some(forward) => {
                let right = Vec3::new(dir.z, 0.0, -dir.x);
                let obstacle_right = Vec3::new(forward.z, 0.0, -forward.x);
                let along = self.half_length * forward.dot(dir).abs()
                    + self.half_width * obstacle_right.dot(dir).abs();
                let lateral = self.half_length * forward.dot(right).abs()
                    + self.half_width * obstacle_right.dot(right).abs();
                (along, lateral)
            }
            None => (self.half_length, self.half_width),
        }
    }
}

/// True when an obstacle whose body reaches `obstacle_along` ahead and
/// `obstacle_lateral` sideways from its centre lies in the corridor ahead of a
/// car at `car_pos` facing `forward`, judged from its front bumper: anything
/// from the car centre forward up to `lookahead` metres beyond the front bumper,
/// and within +/- `half_width` (the car's corridor) plus the obstacle half width
/// laterally (horizontal plane).
#[allow(clippy::too_many_arguments)]
fn obstacle_in_path(
    car_pos: Vec3,
    forward: Vec3,
    obstacle_pos: Vec3,
    lookahead: f32,
    half_length: f32,
    half_width: f32,
    obstacle_along: f32,
    obstacle_lateral: f32,
) -> bool {
    let fwd = flat(forward).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return false;
    }
    let rel = flat(obstacle_pos - car_pos);
    let along = rel.dot(fwd);
    if along < 0.0 || along - half_length - obstacle_along > lookahead {
        return false;
    }
    let lateral = rel.x * fwd.z - rel.z * fwd.x;
    lateral.abs() <= half_width + obstacle_lateral
}

/// True when an obstacle point at `obstacle_pos` lies in the short corridor
/// ahead of a sedan at `car_pos` facing `forward`: up to
/// `PLAYER_BLOCK_DISTANCE` metres beyond the front bumper and within the sedan's
/// lateral corridor. Kept for point queries; the traffic system uses
/// `Obstacle` extents through `blocking_obstacle_room` and `turn_obstacle_room`.
pub fn player_in_path(car_pos: Vec3, forward: Vec3, obstacle_pos: Vec3) -> bool {
    let kind = VehicleKind::Sedan;
    obstacle_in_path(
        car_pos,
        forward,
        obstacle_pos,
        PLAYER_BLOCK_DISTANCE,
        kind.dims().half_length(),
        obstacle_half_width(kind),
        0.0,
        0.0,
    )
}

/// Nearest room (metres the car centre may still advance) among obstacles inside
/// the forward corridor of `lookahead` metres beyond the front bumper. Smaller
/// values come from the obstacle closest ahead. The lateral corridor is the
/// car's own corridor (`half_width`) plus the obstacle's projected half width,
/// and the room subtracts the obstacle's projected half length.
fn blocking_obstacle_room(
    car_pos: Vec3,
    forward: Vec3,
    obstacles: &[Obstacle],
    lookahead: f32,
    half_length: f32,
    half_width: f32,
) -> Option<f32> {
    let fwd = flat(forward).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return None;
    }
    let right = Vec3::new(fwd.z, 0.0, -fwd.x);
    let mut nearest: Option<f32> = None;
    for &obstacle in obstacles {
        let rel = flat(obstacle.pos - car_pos);
        let along = rel.dot(fwd);
        let (obstacle_along, obstacle_lateral) = obstacle.extents_along(fwd);
        // Look-ahead is measured from the front bumper to the obstacle's near end.
        if along < 0.0 || along - half_length - obstacle_along > lookahead {
            continue;
        }
        let lateral = rel.dot(right);
        if lateral.abs() > half_width + obstacle_lateral {
            continue;
        }
        let room = (along - half_length - obstacle_along - PLAYER_STOP_CLEARANCE).max(0.0);
        nearest = Some(match nearest {
            Some(current) => current.min(room),
            None => room,
        });
    }
    nearest
}

/// Arc distance the car may still advance along a turn curve before its front
/// bumper reaches an obstacle inside the swept corridor (`half_width` to either
/// side of the path plus the obstacle's projected half width), or None when the
/// remaining curve is clear. Samples the curve forward along its tangent so a
/// turning car stops for obstacles on the crosswalk it is about to pass.
fn turn_obstacle_room(
    curve: &TurnCurve,
    distance: f32,
    obstacles: &[Obstacle],
    lookahead: f32,
    half_length: f32,
    half_width: f32,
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
        let right = Vec3::new(dir.z, 0.0, -dir.x);
        for &obstacle in obstacles {
            let rel = flat(obstacle.pos - p);
            let (obstacle_along, obstacle_lateral) = obstacle.extents_along(dir);
            let lateral = rel.dot(right);
            if lateral.abs() > half_width + obstacle_lateral {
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
            let room =
                (station - obstacle_along - start - half_length - PLAYER_STOP_CLEARANCE).max(0.0);
            nearest = Some(nearest.map_or(room, |current: f32| current.min(room)));
        }
    }
    nearest
}

/// True when any person obstacle is on the exit-arm crosswalk: a pedestrian
/// walking on that crossing link (including its sidewalk-corner approach), or a
/// person without a walker inside the crosswalk strip `CROSSWALK_WIDTH` deep
/// centered `SIDEWALK_CENTER` along `out_dir` and spanning the road width.
fn pedestrian_on_exit_crosswalk(obstacles: &[Obstacle], node: Vec3, out_dir: Vec3) -> bool {
    if out_dir == Vec3::ZERO {
        return false;
    }
    let center = node + out_dir * SIDEWALK_CENTER;
    obstacles.iter().any(|obstacle| {
        if !obstacle.is_person {
            return false;
        }
        if let Some(link_center) = obstacle.crossing_link_center {
            return flat(link_center - center).length_squared() <= 0.25 * 0.25;
        }
        let rel = flat(obstacle.pos - center);
        let along = rel.dot(out_dir);
        let lateral = rel.x * out_dir.z - rel.z * out_dir.x;
        along.abs() <= CROSSWALK_WIDTH * 0.5 + obstacle.half_length
            && lateral.abs() <= ROAD_HALF_WIDTH + obstacle.half_length
    })
}

/// Arc distance along `curve` where its projection on `out_dir` from `origin`
/// first reaches `target`. None when the curve never reaches it.
fn curve_station_at_coord(
    curve: &TurnCurve,
    origin: Vec3,
    out_dir: Vec3,
    target: f32,
) -> Option<f32> {
    let coord = |t: f32| flat(curve.point(t) - origin).dot(out_dir);
    if coord(0.0) >= target {
        return Some(0.0);
    }
    if coord(1.0) < target {
        return None;
    }
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if coord(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = (lo + hi) * 0.5;
    let segments = 32;
    let mut length = 0.0;
    let mut prev = curve.point(0.0);
    for i in 1..=segments {
        let p = curve.point(t * i as f32 / segments as f32);
        length += prev.distance(p);
        prev = p;
    }
    Some(length)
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

/// Whether a car holds its place: its nearest car obstacle is within `CAR_HOLD_ROOM` of
/// stopping room, or it already holds and that car is still in the corridor.
fn car_hold(car_room: Option<f32>, holding: bool) -> bool {
    match car_room {
        Some(room) => holding || room <= CAR_HOLD_ROOM,
        None => false,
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

/// One NPC's along-lane position and body half length used to keep spawns spaced apart.
struct LaneOccupancy {
    edge: usize,
    from: usize,
    /// Along-lane coordinate: progress on the lane, lane end + turn distance for a
    /// car turning off it, and a negative remaining-curve coordinate for the lane it
    /// is about to enter.
    coord: f32,
    half_length: f32,
}

impl LaneOccupancy {
    fn push_for_car(graph: &RoadGraph, car: &NpcCar, half_length: f32, out: &mut Vec<Self>) {
        match car.turn {
            Some(turn) => {
                out.push(Self {
                    edge: car.edge,
                    from: car.from,
                    coord: LANE_LENGTH + turn.distance,
                    half_length,
                });
                let to = graph.other(car.edge, car.from);
                out.push(Self {
                    edge: turn.next_edge,
                    from: to,
                    coord: -(turn.curve.length - turn.distance),
                    half_length,
                });
            }
            None => out.push(Self {
                edge: car.edge,
                from: car.from,
                coord: car.progress,
                half_length,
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
    edge: usize,
    from: usize,
    progress: f32,
    /// Body half length of this car's `VehicleKind`.
    half_length: f32,
    turn: Option<TurnSnapshot>,
}

impl NpcSnapshot {
    fn new(graph: &RoadGraph, car: &NpcCar, half_length: f32) -> Self {
        let turn = car.turn.map(|turn| TurnSnapshot {
            next_edge: turn.next_edge,
            to: graph.other(car.edge, car.from),
            distance: turn.distance,
            curve: turn.curve,
        });
        Self {
            edge: car.edge,
            from: car.from,
            progress: car.progress,
            half_length,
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

/// Closest car ahead of a snapshot: centre-to-centre path distance plus that
/// car's body half length, so following gaps subtract both half lengths.
#[derive(Clone, Copy, Debug)]
struct AheadCar {
    center_distance: f32,
    other_half_length: f32,
}

/// Directed lane key used by the per-frame car-following buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LaneKey {
    edge: usize,
    from: usize,
}

/// One car's entry inside a lane bucket.
#[derive(Clone, Copy, Debug)]
enum LaneEntry {
    /// Car driving on this lane at `progress`.
    OnLane { index: usize, progress: f32 },
    /// Car turning off this lane (its source is this lane) at `distance` along the curve.
    Leaving { index: usize, distance: f32 },
    /// Car turning into this lane with `remaining` curve distance left.
    Joining { index: usize, remaining: f32 },
}

/// Per-frame spatial index of NPCs by lane: a car on a lane lives in that lane's
/// bucket, and a turning car additionally lives in its exit lane's bucket. This
/// replaces the O(N^2) all-pairs scans for the car ahead and the exit-lane check.
#[derive(Default)]
struct LaneBuckets {
    buckets: std::collections::HashMap<LaneKey, Vec<LaneEntry>>,
}

impl LaneBuckets {
    /// Clears and refills the buckets from this frame's snapshots.
    fn rebuild(&mut self, snapshots: &[NpcSnapshot]) {
        for entries in self.buckets.values_mut() {
            entries.clear();
        }
        for (index, snapshot) in snapshots.iter().enumerate() {
            let lane = LaneKey {
                edge: snapshot.edge,
                from: snapshot.from,
            };
            match snapshot.turn {
                None => self
                    .buckets
                    .entry(lane)
                    .or_default()
                    .push(LaneEntry::OnLane {
                        index,
                        progress: snapshot.progress,
                    }),
                Some(turn) => {
                    self.buckets
                        .entry(lane)
                        .or_default()
                        .push(LaneEntry::Leaving {
                            index,
                            distance: turn.distance,
                        });
                    let join = LaneKey {
                        edge: turn.next_edge,
                        from: turn.to,
                    };
                    self.buckets
                        .entry(join)
                        .or_default()
                        .push(LaneEntry::Joining {
                            index,
                            remaining: turn.curve.length - turn.distance,
                        });
                }
            }
        }
    }

    /// Centre-to-centre path distance to the closest car ahead of `index`.
    /// Covers the same lane, cars turning off that lane, the front of the next lane for
    /// a turning car, and other NPCs still turning into the same exit lane.
    fn nearest_ahead(&self, snapshots: &[NpcSnapshot], index: usize) -> Option<AheadCar> {
        let me = &snapshots[index];
        let key = match me.turn {
            None => LaneKey {
                edge: me.edge,
                from: me.from,
            },
            Some(turn) => LaneKey {
                edge: turn.next_edge,
                from: turn.to,
            },
        };
        let entries = self.buckets.get(&key)?;
        let mut best: Option<AheadCar> = None;
        let mut consider = |distance: f32, other_half: f32| {
            if distance > 0.0 && best.is_none_or(|b| distance < b.center_distance) {
                best = Some(AheadCar {
                    center_distance: distance,
                    other_half_length: other_half,
                });
            }
        };
        for &entry in entries {
            match (me.turn, entry) {
                (None, LaneEntry::OnLane { index: i, progress }) => {
                    if i != index && progress > me.progress {
                        consider(progress - me.progress, snapshots[i].half_length);
                    }
                }
                (None, LaneEntry::Leaving { index: i, distance }) => {
                    if i != index {
                        consider(
                            (LANE_LENGTH - me.progress) + distance,
                            snapshots[i].half_length,
                        );
                    }
                }
                (None, LaneEntry::Joining { .. }) => {}
                (Some(my_turn), LaneEntry::OnLane { index: i, progress }) => {
                    if i != index {
                        consider(
                            (my_turn.curve.length - my_turn.distance) + progress,
                            snapshots[i].half_length,
                        );
                    }
                }
                (
                    Some(my_turn),
                    LaneEntry::Joining {
                        index: i,
                        remaining,
                    },
                ) => {
                    // Another NPC turning into the same exit lane, whether it came from our
                    // lane or another approach, is ahead while it is closer to the lane start.
                    let my_remaining = my_turn.curve.length - my_turn.distance;
                    if i != index && remaining < my_remaining - 1e-4 {
                        consider(my_remaining - remaining, snapshots[i].half_length);
                    }
                }
                (Some(_), LaneEntry::Leaving { .. }) => {}
            }
        }
        best
    }

    /// Smallest along-lane coordinate among NPCs occupying or about to enter lane
    /// `(edge, from)` together with that car's half length: cars already on it at
    /// `progress`, and cars still turning into it at `-(remaining curve distance)`.
    fn nearest_entering_lane(
        &self,
        snapshots: &[NpcSnapshot],
        index: usize,
        edge: usize,
        from: usize,
    ) -> Option<(f32, f32)> {
        let entries = self.buckets.get(&LaneKey { edge, from })?;
        entries
            .iter()
            .filter_map(|entry| match *entry {
                LaneEntry::OnLane { index: i, progress } if i != index => {
                    Some((progress, snapshots[i].half_length))
                }
                LaneEntry::Joining {
                    index: i,
                    remaining,
                } if i != index => Some((-remaining, snapshots[i].half_length)),
                _ => None,
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

/// Centre-to-centre path distance to the closest car ahead of `index` (test helper
/// that builds the lane buckets on demand).
#[cfg(test)]
fn nearest_ahead(snapshots: &[NpcSnapshot], index: usize) -> Option<AheadCar> {
    let mut buckets = LaneBuckets::default();
    buckets.rebuild(snapshots);
    buckets.nearest_ahead(snapshots, index)
}

/// Smallest along-lane coordinate of cars on or entering `(edge, from)` (test helper
/// that builds the lane buckets on demand).
#[cfg(test)]
fn nearest_entering_lane(
    snapshots: &[NpcSnapshot],
    index: usize,
    edge: usize,
    from: usize,
) -> Option<(f32, f32)> {
    let mut buckets = LaneBuckets::default();
    buckets.rebuild(snapshots);
    buckets.nearest_entering_lane(snapshots, index, edge, from)
}

/// Reusable per-frame scratch buffers of `traffic_drive_system`.
#[derive(Default)]
pub struct TrafficDriveScratch {
    obstacles: Vec<Obstacle>,
    snapshots: Vec<NpcSnapshot>,
    snapshot_index: std::collections::HashMap<Entity, usize>,
    lane_buckets: LaneBuckets,
    obstacle_buckets: ObstacleBuckets,
    nearby: Vec<Obstacle>,
    /// Car obstacles of `nearby` only, for the car hold.
    nearby_cars: Vec<Obstacle>,
    /// NPC cars holding their place behind a car obstacle.
    held: HashSet<Entity>,
}

/// Reusable per-frame scratch buffer of `traffic_spawn_system`.
#[derive(Default)]
pub struct TrafficSpawnScratch {
    occupancy: Vec<LaneOccupancy>,
}

/// Uniform spatial grid of obstacles for the per-car proximity filter. Cell side
/// equals `OBSTACLE_FILTER_DISTANCE`, so checking the 3x3 neighbouring cells
/// always finds every obstacle within the filter radius.
#[derive(Default)]
struct ObstacleBuckets {
    cells: std::collections::HashMap<IVec2, Vec<Obstacle>>,
}

fn obstacle_cell(pos: Vec3) -> IVec2 {
    IVec2::new(
        (pos.x / OBSTACLE_FILTER_DISTANCE).floor() as i32,
        (pos.z / OBSTACLE_FILTER_DISTANCE).floor() as i32,
    )
}

impl ObstacleBuckets {
    /// Clears and refills the cells from this frame's obstacles, reusing capacity.
    fn rebuild(&mut self, obstacles: &[Obstacle]) {
        for cell in self.cells.values_mut() {
            cell.clear();
        }
        for &obstacle in obstacles {
            self.cells
                .entry(obstacle_cell(obstacle.pos))
                .or_default()
                .push(obstacle);
        }
    }

    /// Copies the obstacles within `OBSTACLE_FILTER_DISTANCE` of `pos` into `out`.
    fn nearby(&self, pos: Vec3, out: &mut Vec<Obstacle>) {
        out.clear();
        let cell = obstacle_cell(pos);
        let radius_sq = OBSTACLE_FILTER_DISTANCE * OBSTACLE_FILTER_DISTANCE;
        for dz in -1..=1 {
            for dx in -1..=1 {
                let key = IVec2::new(cell.x + dx, cell.y + dz);
                let Some(entries) = self.cells.get(&key) else {
                    continue;
                };
                for &obstacle in entries {
                    if flat(obstacle.pos - pos).length_squared() <= radius_sq {
                        out.push(obstacle);
                    }
                }
            }
        }
    }
}

/// Spawns NPC cars on lanes of loaded chunks up to the density target and despawns
/// cars whose current chunk is no longer active.
#[allow(clippy::too_many_arguments)]
pub fn traffic_spawn_system(
    mut commands: Commands,
    graph: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    npcs: Query<(Entity, &NpcCar, &Transform, Option<&VehicleKind>), With<NpcCar>>,
    cars: SpawnCarsQuery,
    models: Option<Res<VehicleModels>>,
    caps: Option<Res<NpcPopulationCaps>>,
    mut cache: Local<Option<LoadedLaneCache>>,
    mut rng: Local<Option<StdRng>>,
    mut scratch: Local<TrafficSpawnScratch>,
) {
    let caps = caps.as_deref().copied().unwrap_or_default();
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(SPAWN_SEED));

    // Reuse the occupancy buffer across frames instead of allocating per frame.
    let occupancy = &mut scratch.occupancy;
    occupancy.clear();
    let mut alive = 0usize;
    for (entity, car, transform, kind) in &npcs {
        if !active.0.contains(&chunk_of(transform.translation)) {
            commands.entity(entity).despawn();
            continue;
        }
        alive += 1;
        let kind = kind.copied().unwrap_or(VehicleKind::Sedan);
        LaneOccupancy::push_for_car(&graph, car, kind.dims().half_length(), occupancy);
    }
    if alive >= caps.cars {
        return;
    }

    let chunks_changed = cache.as_ref().is_none_or(|c| c.chunks != active.0);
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
    let target = npc_target_with_cap(cache.length, caps.cars);
    if alive >= target || cache.lanes.is_empty() {
        return;
    }

    // Every physical car keeps spawns out of its radius, including a car left parked
    // after its player got out. Only the player's car also keeps its front clear.
    let car_poses: Vec<(Vec3, Vec3, bool)> = cars
        .iter()
        .map(|(tf, is_player)| {
            (
                tf.translation,
                flat(tf.rotation * Vec3::Z).normalize_or_zero(),
                is_player,
            )
        })
        .collect();

    let Some(models) = models.as_deref() else {
        return;
    };

    let mut spawned = 0usize;
    for _ in 0..SPAWN_TRIES_PER_FRAME {
        if alive >= target || spawned >= SPAWN_ATTEMPTS_PER_FRAME {
            break;
        }
        let &(edge, from) = &cache.lanes[rng.random_range(0..cache.lanes.len())];
        let kind = VehicleKind::from_roll(rng.random_range(0.0..1.0_f32));
        let half_length = kind.dims().half_length();
        let (progress_min, progress_max) = spawn_progress_range(kind);
        let progress = rng.random_range(progress_min..=progress_max);
        let (start, end) = graph.lane(edge, from);
        let dir = flat(end - start).normalize_or_zero();
        let ground = start + dir * progress;
        if !active.0.contains(&chunk_of(ground)) {
            continue;
        }
        if car_poses.iter().any(|&(car_pos, car_forward, is_player)| {
            if is_player {
                spawn_point_blocked_by_player(car_pos, car_forward, ground)
            } else {
                flat(ground - car_pos).length_squared()
                    < PLAYER_SPAWN_CLEARANCE * PLAYER_SPAWN_CLEARANCE
            }
        }) {
            continue;
        }
        let clear = spawn_position_clear(
            progress,
            half_length,
            occupancy
                .iter()
                .filter(|o| o.edge == edge && o.from == from)
                .map(|o| (o.coord, o.half_length)),
            SPAWN_LANE_CLEARANCE,
        );
        if !clear {
            continue;
        }
        let color_index = rng.random_range(0..models.color_count());
        let (cruise_min, cruise_max) = kind.cruise_range();
        let cruise = rng.random_range(cruise_min..=cruise_max);
        let center_y = kind.dims().height * 0.5;
        spawn_npc_car(
            &mut commands,
            models,
            kind,
            color_index,
            NpcCar {
                edge,
                from,
                progress,
                speed: cruise,
                cruise,
                next_edge: None,
                turn: None,
            },
            ground + Vec3::Y * center_y,
            yaw_rotation(dir),
        );
        occupancy.push(LaneOccupancy {
            edge,
            from,
            coord: progress,
            half_length,
        });
        alive += 1;
        spawned += 1;
    }
}

/// Builds the car body of `kind` (visual children via the shared
/// `VehicleModels` resource) and its collider matching the body dimensions.
///
/// The body is `RigidBody::KinematicVelocityBased` driven by
/// `traffic_drive_system` with its real per-frame velocity. The game steps
/// physics with `TimestepMode::Interpolated { substeps: 20 }`: a kinematic
/// position body given one next-position target per frame finishes that move in
/// the first substep, so the solver sees 20x its real speed and launches cars it
/// touches. A fixed body has no contact velocity and, with the game's soft
/// contact parameters, lets a moving NPC squeeze through a dynamic car instead
/// of pushing it clear. A kinematic velocity body feeds the solver the actual
/// speed on every substep, blocks the player and wheel raycasts, and stays
/// hijackable. `TransformInterpolation` makes bevy_rapier interpolate the
/// rendered transform between 60 Hz steps so the car does not jitter at 144 fps.
pub(crate) fn spawn_npc_car(
    commands: &mut Commands,
    models: &VehicleModels,
    kind: VehicleKind,
    color_index: usize,
    car: NpcCar,
    position: Vec3,
    rotation: Quat,
) -> Entity {
    let dims = kind.dims();
    let parent = commands
        .spawn((
            Name::new("npc-car"),
            car,
            kind,
            VehicleColor(color_index),
            Transform::from_translation(position).with_rotation(rotation),
            Visibility::Inherited,
            RigidBody::KinematicVelocityBased,
            Velocity::zero(),
            TransformInterpolation::default(),
            Collider::cuboid(dims.width * 0.5, dims.height * 0.5, dims.length * 0.5),
            ColliderScale::Absolute(Vec3::ONE),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ))
        .id();
    let visual = spawn_vehicle_visual(
        commands,
        parent,
        models,
        kind,
        color_index,
        dims.height * 0.5,
        true,
    );
    if let Some(real) = &models.real {
        crate::npc_models::attach_car_far(
            commands,
            parent,
            visual,
            real,
            kind,
            color_index,
            dims.height * 0.5,
        );
    }
    parent
}

/// Time constant of the body loop, s. The velocity command is set so the body reaches
/// the target after this frame's physics steps, plus a correction of the error divided
/// by (physics time of this frame + this constant). Only the part of the error that a
/// frame cannot remove is left over: about `FOLLOW_TIME_CONSTANT / (T + constant)` of it,
/// with T one 1/60 s step. The gain itself is 1/constant (50/s) on frames without a
/// step. Measured: a plain proportional loop at 10/s left 0.38 m (5 to 30 ms frames).
const FOLLOW_TIME_CONSTANT: f32 = 0.02;
/// Cap on the correction speed, m/s. A body that is far behind catches up at no more
/// than this speed over the target's own, so a tracked car cannot hit harder than that.
const FOLLOW_MAX_CORRECTION: f32 = 4.0;
/// Cap on the heading correction, rad/s.
const FOLLOW_MAX_YAW_CORRECTION: f32 = 3.0;
/// Horizontal error beyond which the body is moved directly instead of steered:
/// spawns, long stalls and server jumps.
const FOLLOW_SNAP_DISTANCE: f32 = 2.0;
/// Still-target deadband: a stopped car within this distance of its stop point holds
/// zero velocity. Below about 0.07 m/s a body loses its motion to f32 rounding at
/// 1400 m from the origin, so a smaller correction would only leave a stored velocity.
const FOLLOW_STOP_DEADBAND: f32 = 0.02;
/// Target speed below which the target counts as still, m/s.
const FOLLOW_STOP_SPEED: f32 = 0.05;

/// Motion a kinematic body should follow this frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FollowTarget {
    /// Body centre, y included.
    pub position: Vec3,
    /// Heading as yaw around +Y; 0 faces +Z.
    pub yaw: f32,
    /// Horizontal velocity of the target over the last frame.
    pub velocity: Vec3,
    /// Yaw rate of the target over the last frame, rad/s.
    pub yaw_rate: f32,
}

impl FollowTarget {
    /// Target at `position`/`yaw` that moved there from `prev_position`/`prev_yaw`
    /// over `dt` seconds.
    pub(crate) fn moving(
        position: Vec3,
        yaw: f32,
        prev_position: Vec3,
        prev_yaw: f32,
        dt: f32,
    ) -> Self {
        Self {
            position,
            yaw,
            velocity: flat(position - prev_position) / dt,
            yaw_rate: wrap_angle(yaw - prev_yaw) / dt,
        }
    }
}

/// Yaw of a horizontal heading; `Quat::from_rotation_y(yaw_of(f))` maps +Z to `f`.
pub(crate) fn yaw_of(forward: Vec3) -> f32 {
    forward.x.atan2(forward.z)
}

/// Wraps an angle to (-PI, PI].
pub(crate) fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Physics time that the next physics run simulates for a frame of `frame_dt` seconds.
/// Replays rapier's accumulator (`diff += delta`, then one step per `diff > 0`,
/// `diff -= step`), so the prediction matches the steps the frame will run exactly.
/// `diff` is `SimulationToRenderTime::diff` and `delta` the raw frame time.
pub(crate) fn physics_time_this_frame(
    timestep: Option<TimestepMode>,
    diff: f32,
    delta: f32,
) -> f32 {
    match timestep {
        Some(TimestepMode::Interpolated { dt, .. }) if dt > 0.0 => {
            let mut remaining = diff + delta;
            let mut steps = 0usize;
            while remaining > 0.0 {
                remaining -= dt;
                steps += 1;
            }
            steps as f32 * dt
        }
        _ => delta,
    }
}

/// Velocity command that carries `body` to `target` at the end of this frame's physics,
/// `step_time` seconds from now: the target's own velocity, plus the correction that
/// removes the error left after that motion. Heading works the same way. The vertical
/// velocity is always zero, so height never drifts.
pub(crate) fn follow_velocity(
    body: Transform,
    target: &FollowTarget,
    step_time: f32,
) -> (Vec3, Vec3) {
    if step_time <= 0.0 {
        // No physics step runs this frame, so the body does not move: a correction
        // now would only leave a stored velocity behind. The target's velocity is enough.
        return (target.velocity, Vec3::Y * target.yaw_rate);
    }
    let feed = target.velocity * step_time;
    let error = flat(target.position - body.translation) - feed;
    // A settled stop keeps zero velocity: below this error a still target gets no correction.
    let settled = target.velocity.length() < FOLLOW_STOP_SPEED
        && flat(target.position - body.translation).length() < FOLLOW_STOP_DEADBAND;
    let correction = if settled {
        Vec3::ZERO
    } else {
        (error / (step_time + FOLLOW_TIME_CONSTANT)).clamp_length_max(FOLLOW_MAX_CORRECTION)
    };
    let yaw_error =
        wrap_angle(target.yaw - yaw_of(body.rotation * Vec3::Z)) - target.yaw_rate * step_time;
    let yaw_correction = (yaw_error / (step_time + FOLLOW_TIME_CONSTANT))
        .clamp(-FOLLOW_MAX_YAW_CORRECTION, FOLLOW_MAX_YAW_CORRECTION);
    (
        target.velocity + correction,
        Vec3::Y * (target.yaw_rate + yaw_correction),
    )
}

/// Steers a physics body onto `target` for this frame. Returns the (position, rotation)
/// to move the body to when it is too far off, or `None` while steering. Takes only the
/// velocity: a `Transform` must not be borrowed mutably on the steering path, because a
/// changed rendered transform is written back into rapier and teleports the body.
pub(crate) fn follow_target(
    target: &FollowTarget,
    body: Transform,
    step_time: f32,
    velocity: &mut Velocity,
) -> Option<(Vec3, Quat)> {
    if flat(target.position - body.translation).length() > FOLLOW_SNAP_DISTANCE {
        velocity.linear = target.velocity;
        velocity.angular = Vec3::Y * target.yaw_rate;
        Some((target.position, Quat::from_rotation_y(target.yaw)))
    } else {
        let (linear, angular) = follow_velocity(body, target, step_time);
        velocity.linear = linear;
        velocity.angular = angular;
        None
    }
}

/// Moves NPC cars along lanes, turns at intersections, obeys signals, keeps distance
/// from the car ahead, and stops for the player or any physical car in front of it.
/// Player cars, physical cars and pedestrians that NPC traffic must avoid.
/// Physical cars (the player's, parked and hijacked ones), with whether each is the player's.
type SpawnCarsQuery<'w, 's> =
    Query<'w, 's, (&'static Transform, Has<Player>), (With<Car>, Without<NpcCar>)>;

type TrafficObstaclesQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Transform,
        Option<&'static VehicleKind>,
        Option<&'static Car>,
        Option<&'static PedWalker>,
        Option<&'static CarSpec>,
    ),
    (
        Or<(With<Player>, With<Car>, With<Pedestrian>)>,
        Without<NpcCar>,
    ),
>;

/// NPC cars driven by `traffic_drive_system`, with the velocity used by physics.
type NpcDriveQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut NpcCar,
        &'static mut Transform,
        Option<&'static VehicleKind>,
        Option<&'static mut Velocity>,
        Option<&'static RapierRigidBodyHandle>,
    ),
    With<NpcCar>,
>;

/// Rapier body pose of a car, or `fallback` before its body exists.
pub(crate) fn physics_body_pose(
    physics: Option<&RapierContext>,
    handle: Option<&RapierRigidBodyHandle>,
    fallback: &Transform,
) -> Transform {
    let body = physics
        .zip(handle)
        .and_then(|(physics, handle)| physics.rigidbody_set.bodies.get(handle.0));
    match body {
        Some(body) => bevy_rapier3d::utils::iso_to_transform(body.position()),
        None => *fallback,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn traffic_drive_system(
    time: Res<Time>,
    clock: Res<SignalClockOffset>,
    graph: Res<RoadGraph>,
    corner_graph: Option<Res<CornerGraph>>,
    physics_contexts: Query<(), With<RapierConfiguration>>,
    rapier: ReadRapierContext,
    timestep: Option<Res<TimestepMode>>,
    sim_time: Query<&SimulationToRenderTime>,
    mut npcs: NpcDriveQuery,
    obstacles: TrafficObstaclesQuery,
    mut rng: Local<Option<StdRng>>,
    mut scratch: Local<TrafficDriveScratch>,
) {
    let dt = time.delta_secs().min(0.1);
    if dt <= 0.0 || npcs.is_empty() {
        return;
    }
    let now = clock.signal_time(time.elapsed_secs_f64());
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(DRIVE_SEED));
    let crosswalk_graph: Option<&CornerGraph> = corner_graph.as_deref();
    // When the physics plugin is present the NPC body is kinematic velocity-based:
    // we set its velocity each frame and let Rapier write the interpolated transform
    // back. Without physics (headless NpcSim and unit apps) the transform is moved here.
    let physics_driven = !physics_contexts.is_empty();
    // Player in a car or on foot, plus every physical car including parked ones.
    // Each obstacle carries its own half extents and heading so corridor tests add
    // both bodies and a diagonally placed car is not underestimated.
    // The buffer is a Local so steady-state frames do not allocate.
    let scratch = &mut *scratch;
    let obstacle_list = &mut scratch.obstacles;
    obstacle_list.clear();
    obstacle_list.extend(obstacles.iter().map(|(tf, kind, car, walker, spec)| {
        let is_person = kind.is_none() && car.is_none();
        let (half_length, half_width) = if let Some(kind) = kind {
            let dims = kind.dims();
            (dims.half_length(), dims.width * 0.5)
        } else if let Some(spec) = spec {
            (spec.size.hl, spec.size.hw)
        } else if is_person {
            (PERSON_HALF_LENGTH, PERSON_HALF_WIDTH)
        } else {
            (DEFAULT_CAR_HALF_LENGTH, DEFAULT_CAR_HALF_WIDTH)
        };
        let forward = if is_person {
            None
        } else {
            flat(tf.rotation * Vec3::Z).try_normalize()
        };
        let crossing_link_center = walker.and_then(|walker| {
            let cg = crosswalk_graph?;
            let link = cg.links.get(walker.link)?;
            match link.kind {
                PedLinkKind::Crossing { .. } => {
                    Some((cg.corners[link.a] + cg.corners[link.b]) * 0.5)
                }
                PedLinkKind::Sidewalk => None,
            }
        });
        Obstacle {
            pos: tf.translation,
            half_length,
            half_width,
            forward,
            is_person,
            crossing_link_center,
        }
    }));

    // Reused per-frame snapshot buffer and its entity -> index lookup (no O(N)
    // position search per car).
    let snapshots = &mut scratch.snapshots;
    snapshots.clear();
    let snapshot_index = &mut scratch.snapshot_index;
    snapshot_index.clear();
    for (entity, car, _, kind, _, _) in npcs.iter() {
        let kind = kind.copied().unwrap_or(VehicleKind::Sedan);
        snapshot_index.insert(entity, snapshots.len());
        snapshots.push(NpcSnapshot::new(&graph, car, kind.dims().half_length()));
    }
    scratch.lane_buckets.rebuild(snapshots);
    scratch.obstacle_buckets.rebuild(obstacle_list);
    scratch
        .held
        .retain(|entity| scratch.snapshot_index.contains_key(entity));

    let physics = if physics_driven {
        rapier.single().ok()
    } else {
        None
    };
    let step_time = physics_time_this_frame(
        timestep.map(|timestep| *timestep),
        sim_time.single().map_or(0.0, |sim| sim.diff),
        time.delta_secs(),
    );
    for (entity, mut car, mut transform, kind, velocity, handle) in npcs.iter_mut() {
        let Some(&index) = scratch.snapshot_index.get(&entity) else {
            continue;
        };
        let kind = kind.copied().unwrap_or(VehicleKind::Sedan);
        let dims = kind.dims();
        let my_half_length = dims.half_length();
        let my_half_width = obstacle_half_width(kind);
        let center_y = dims.height * 0.5;
        let me = &snapshots[index];
        let (my_pos, my_forward) = me.pose(&graph);
        // Only obstacles within the filter radius can block this car this frame;
        // gather them from the 3x3 obstacle cells around the car.
        let nearby_obstacles = &mut scratch.nearby;
        scratch.obstacle_buckets.nearby(my_pos, nearby_obstacles);
        let lookahead = obstacle_lookahead(car.cruise);
        let mut target_speed = car.cruise;

        if car.turn.is_none() {
            let to = graph.other(car.edge, car.from);
            if car.next_edge.is_none() && LANE_LENGTH - car.progress <= NEXT_EDGE_LOOKAHEAD {
                car.next_edge = Some(choose_next_edge(&graph, car.edge, car.from, &mut *rng));
            }
            let mut stop_cap = f32::INFINITY;

            if let Some(ahead) = scratch.lane_buckets.nearest_ahead(snapshots, index) {
                let room = follow_room(
                    ahead.center_distance,
                    my_half_length,
                    ahead.other_half_length,
                );
                target_speed = target_speed.min(speed_limit_for_distance(room));
                stop_cap = stop_cap.min(car.progress + room.max(0.0));
            }

            let stop_pos = stop_position(kind);
            let dist_to_stop = stop_pos - car.progress;
            let axis = graph.edges[car.edge].axis;
            let signal = graph.signal(to, axis, now);
            if should_stop_for_signal(signal, dist_to_stop, car.speed) {
                target_speed = target_speed.min(speed_limit_for_distance(dist_to_stop.max(0.0)));
                stop_cap = stop_cap.min(stop_pos);
            }

            // Wait before the stop line when the planned exit lane has no room yet:
            // a car still on its first stretch, or another NPC still turning into it.
            if dist_to_stop > 0.0 {
                if let Some(next_edge) = car.next_edge {
                    if let Some((p, other_half)) = scratch
                        .lane_buckets
                        .nearest_entering_lane(snapshots, index, next_edge, to)
                    {
                        if p < my_half_length + other_half + MIN_FOLLOW_GAP {
                            target_speed = target_speed.min(speed_limit_for_distance(dist_to_stop));
                            stop_cap = stop_cap.min(stop_pos);
                        }
                    }
                }
            }

            let mut obstacle_limit = f32::INFINITY;
            if let Some(room) = blocking_obstacle_room(
                my_pos,
                my_forward,
                nearby_obstacles,
                lookahead,
                my_half_length,
                my_half_width,
            ) {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_cap = stop_cap.min(car.progress + room);
            }

            // A car obstacle that is (nearly) touching holds this car until it leaves the
            // corridor, so a car that moves away slowly is not followed into it.
            scratch.nearby_cars.clear();
            scratch
                .nearby_cars
                .extend(nearby_obstacles.iter().filter(|o| !o.is_person).copied());
            let car_room = blocking_obstacle_room(
                my_pos,
                my_forward,
                &scratch.nearby_cars,
                lookahead,
                my_half_length,
                my_half_width,
            );
            if car_hold(car_room, scratch.held.contains(&entity)) {
                scratch.held.insert(entity);
                obstacle_limit = 0.0;
                target_speed = 0.0;
                stop_cap = stop_cap.min(car.progress);
            } else {
                scratch.held.remove(&entity);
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
            if let Some(ahead) = scratch.lane_buckets.nearest_ahead(snapshots, index) {
                let room = follow_room(
                    ahead.center_distance,
                    my_half_length,
                    ahead.other_half_length,
                );
                target_speed = target_speed.min(speed_limit_for_distance(room));
                stop_distance = stop_distance.min(turn.distance + room.max(0.0));
            }
            // Check both the straight corridor ahead of the current tangent and the
            // corridor swept by the rest of the curve (e.g. a pedestrian on the
            // crosswalk the car is turning across).
            let mut obstacle_limit = f32::INFINITY;
            let straight_room = blocking_obstacle_room(
                my_pos,
                my_forward,
                nearby_obstacles,
                lookahead,
                my_half_length,
                my_half_width,
            );
            let curve_room = turn_obstacle_room(
                &turn.curve,
                turn.distance,
                nearby_obstacles,
                lookahead,
                my_half_length,
                my_half_width,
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
            // Yield before the exit-arm crosswalk while any pedestrian is on it,
            // even before they enter the narrow swept corridor of the curve.
            let (next_start, next_end) = graph.lane(turn.next_edge, to);
            let exit_dir = flat(next_end - next_start).normalize_or_zero();
            if pedestrian_on_exit_crosswalk(nearby_obstacles, graph.nodes[to], exit_dir) {
                let near_edge = SIDEWALK_CENTER - CROSSWALK_WIDTH * 0.5;
                if let Some(entry_station) =
                    curve_station_at_coord(&turn.curve, graph.nodes[to], exit_dir, near_edge)
                {
                    let stop_center = entry_station - my_half_length - PLAYER_STOP_CLEARANCE;
                    let crosswalk_room = (stop_center - turn.distance).max(0.0);
                    let limit = obstacle_speed_limit(crosswalk_room);
                    obstacle_limit = obstacle_limit.min(limit);
                    target_speed = target_speed.min(limit);
                    stop_distance = stop_distance.min(turn.distance + crosswalk_room);
                }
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
        if physics_driven {
            // Closed loop on the physics body: feed-forward is this frame's logical
            // motion, the correction pulls the body back onto the logical pose. Rapier
            // writes the (interpolated) transform, so it is only set on a snap.
            let target = FollowTarget::moving(
                ground_pos + Vec3::Y * center_y,
                yaw_of(forward),
                my_pos + Vec3::Y * center_y,
                yaw_of(my_forward),
                dt,
            );
            let body = physics_body_pose(physics.as_ref(), handle, &transform);
            if let Some(mut velocity) = velocity {
                if let Some((position, rotation)) =
                    follow_target(&target, body, step_time, &mut velocity)
                {
                    transform.translation = position;
                    transform.rotation = rotation;
                }
            }
        } else {
            transform.translation = ground_pos + Vec3::Y * center_y;
            transform.rotation = yaw_rotation(forward);
        }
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
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let stop_pos = stop_position(kind);
        let mut progress = stop_pos - 25.0;
        let mut speed = 12.0;
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let distance = stop_pos - progress;
            let target = if should_stop_for_signal(Signal::Red, distance, speed) {
                speed_limit_for_distance(distance.max(0.0))
            } else {
                12.0
            };
            speed = approach_speed_with_brake(speed, target, dt, MAX_BRAKE);
            if should_stop_for_signal(Signal::Red, distance, speed) {
                progress = stop_position_after(progress, speed * dt, stop_pos);
            } else {
                progress += speed * dt;
            }
        }
        assert!(progress <= stop_pos + 1e-4);
        assert!((progress - stop_pos).abs() < 1e-3);
        assert!(speed < 1e-3, "car should be stopped, speed={speed}");
        // The front bumper stays behind the stop line (lane end) with clearance.
        let bumper = stop_pos + half;
        assert!(bumper < LANE_LENGTH);
        assert!((LANE_LENGTH - bumper - STOP_LINE_BUMPER_GAP).abs() < 1e-4);
    }

    #[test]
    fn spawn_spacing_rejects_nearby_cars() {
        let sedan = VehicleKind::Sedan.dims().half_length();
        let bus = VehicleKind::Bus.dims().half_length();
        assert!(!spawn_position_clear(
            50.0,
            sedan,
            [(44.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(!spawn_position_clear(
            50.0,
            sedan,
            [(57.5, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(!spawn_position_clear(
            50.0,
            sedan,
            [(50.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        // 12 m centre spacing is enough for two sedans (12 + 2.3 + 2.3 = 16.6).
        assert!(spawn_position_clear(
            50.0,
            sedan,
            [(30.0, sedan), (70.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(spawn_position_clear(
            50.0,
            sedan,
            [(10.0, sedan), (90.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(spawn_position_clear(50.0, sedan, [], SPAWN_LANE_CLEARANCE));
        // The same 18 m spacing is too close when one car is a bus (needs 20.05).
        assert!(spawn_position_clear(
            50.0,
            sedan,
            [(68.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(!spawn_position_clear(
            50.0,
            sedan,
            [(68.0, bus)],
            SPAWN_LANE_CLEARANCE
        ));
        assert!(!spawn_position_clear(
            50.0,
            bus,
            [(68.0, sedan)],
            SPAWN_LANE_CLEARANCE
        ));
    }

    #[test]
    fn player_blocks_car_in_front_corridor() {
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);
        let car = Vec3::new(10.0, kind.dims().height * 0.5, 10.0);
        let fwd = Vec3::Z;
        assert!(player_in_path(car, fwd, car + Vec3::new(0.0, 0.0, 5.0)));
        assert!(player_in_path(
            car,
            fwd,
            car + Vec3::new(corridor - 0.1, 0.0, half + PLAYER_BLOCK_DISTANCE - 0.1)
        ));
        assert!(!player_in_path(
            car,
            fwd,
            car + Vec3::new(corridor + 0.1, 0.0, 5.0)
        ));
        // Beyond the front-bumper look-ahead.
        assert!(!player_in_path(
            car,
            fwd,
            car + Vec3::new(0.0, 0.0, half + PLAYER_BLOCK_DISTANCE + 0.1)
        ));
        assert!(!player_in_path(car, fwd, car + Vec3::new(0.0, 0.0, -2.0)));
        assert!(player_in_path(
            car,
            Vec3::X,
            car + Vec3::new(8.0, 0.0, corridor - 0.1)
        ));
        assert!(!player_in_path(
            car,
            Vec3::X,
            car + Vec3::new(8.0, 0.0, corridor + 0.1)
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
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);
        let car = Vec3::new(0.0, kind.dims().height * 0.5, 0.0);
        let fwd = Vec3::Z;
        // A parked car 9 m ahead and an on-foot player 6 m ahead: the nearer wins,
        // and both bodies' half lengths are subtracted from the centre distance.
        let room_near = (6.0 - half - PERSON_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        let room_far = (9.0 - half - DEFAULT_CAR_HALF_LENGTH - PLAYER_STOP_CLEARANCE).max(0.0);
        let obstacles = [
            Obstacle {
                pos: car + Vec3::new(0.0, 0.0, 9.0),
                half_length: DEFAULT_CAR_HALF_LENGTH,
                half_width: DEFAULT_CAR_HALF_WIDTH,
                forward: Some(Vec3::Z),
                is_person: false,
                crossing_link_center: None,
            },
            Obstacle {
                pos: car + Vec3::new(1.0, 0.0, 6.0),
                half_length: PERSON_HALF_LENGTH,
                half_width: PERSON_HALF_WIDTH,
                forward: None,
                is_person: true,
                crossing_link_center: None,
            },
        ];
        let room =
            blocking_obstacle_room(car, fwd, &obstacles, PLAYER_BLOCK_DISTANCE, half, corridor)
                .unwrap();
        assert!((room - room_near).abs() < 1e-4);
        assert!(room_near < room_far);
        // A long bus whose centre is farther ahead still leaves only a small room.
        let bus_half = VehicleKind::Bus.dims().half_length();
        let bus = [Obstacle {
            pos: car + Vec3::new(0.0, 0.0, 9.0),
            half_length: bus_half,
            half_width: VehicleKind::Bus.dims().width * 0.5,
            forward: Some(Vec3::Z),
            is_person: false,
            crossing_link_center: None,
        }];
        let bus_room =
            blocking_obstacle_room(car, fwd, &bus, PLAYER_BLOCK_DISTANCE, half, corridor).unwrap();
        let expected_bus = (9.0 - half - bus_half - PLAYER_STOP_CLEARANCE).max(0.0);
        assert!((bus_room - expected_bus).abs() < 1e-4);
        // Obstacles behind, outside the lateral corridor, or beyond the front-bumper
        // look-ahead do not block the car.
        let far_ahead = half + PERSON_HALF_LENGTH + PLAYER_BLOCK_DISTANCE + 1.0;
        let ignored = [
            Obstacle {
                pos: car + Vec3::new(0.0, 0.0, -4.0),
                half_length: DEFAULT_CAR_HALF_LENGTH,
                half_width: DEFAULT_CAR_HALF_WIDTH,
                forward: Some(Vec3::Z),
                is_person: false,
                crossing_link_center: None,
            },
            Obstacle {
                pos: car + Vec3::new(corridor + 1.0, 0.0, 5.0),
                half_length: PERSON_HALF_LENGTH,
                half_width: PERSON_HALF_WIDTH,
                forward: None,
                is_person: true,
                crossing_link_center: None,
            },
            Obstacle {
                pos: car + Vec3::new(0.0, 0.0, far_ahead),
                half_length: PERSON_HALF_LENGTH,
                half_width: PERSON_HALF_WIDTH,
                forward: None,
                is_person: true,
                crossing_link_center: None,
            },
        ];
        assert!(
            blocking_obstacle_room(car, fwd, &ignored, PLAYER_BLOCK_DISTANCE, half, corridor)
                .is_none()
        );
        assert!(
            blocking_obstacle_room(car, fwd, &[], PLAYER_BLOCK_DISTANCE, half, corridor).is_none()
        );
        // The longer obstacle look-ahead does see that obstacle beyond the short corridor.
        let long = PLAYER_BLOCK_DISTANCE.max(20.0);
        assert!(blocking_obstacle_room(car, fwd, &ignored, long, half, corridor).is_some());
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
            edge,
            from,
            progress: LANE_LENGTH,
            half_length: VehicleKind::Sedan.dims().half_length(),
            turn: Some(TurnSnapshot {
                next_edge,
                to,
                distance,
                curve,
            }),
        }
    }

    fn snapshot_on_lane(edge: usize, from: usize, progress: f32) -> NpcSnapshot {
        snapshot_on_lane_kind(edge, from, progress, VehicleKind::Sedan)
    }

    fn snapshot_on_lane_kind(
        edge: usize,
        from: usize,
        progress: f32,
        kind: VehicleKind,
    ) -> NpcSnapshot {
        NpcSnapshot {
            edge,
            from,
            progress,
            half_length: kind.dims().half_length(),
            turn: None,
        }
    }

    #[test]
    fn merging_turners_count_as_cars_ahead() {
        // Two NPCs turning from different approaches into the same exit lane (20, 5).
        let me = snapshot_turning(10, 1, 20, 5, 2.0, 10.0); // 8 m left to the exit lane
        let other = snapshot_turning(11, 2, 20, 5, 7.0, 10.0); // 3 m left: ahead
        let snapshots = [me, other];
        let ahead = nearest_ahead(&snapshots, 0).unwrap();
        assert!((ahead.center_distance - 5.0).abs() < 1e-4);
        assert!((ahead.other_half_length - VehicleKind::Sedan.dims().half_length()).abs() < 1e-4);
        // The trailing car does not see the one further from the exit lane start.
        assert!(nearest_ahead(&snapshots, 1).is_none());

        // A car still turning into the planned exit lane blocks the stop-line approach.
        let snapshots = [
            snapshot_on_lane(10, 1, 80.0),
            snapshot_turning(12, 3, 20, 5, 8.0, 10.0), // 2 m left to enter lane (20, 5)
            snapshot_on_lane(20, 5, 4.0),
        ];
        let (coord, other_half) = nearest_entering_lane(&snapshots, 0, 20, 5).unwrap();
        assert!((coord - (-2.0)).abs() < 1e-4);
        assert!((other_half - VehicleKind::Sedan.dims().half_length()).abs() < 1e-4);
        let sedan_follow = 2.0 * VehicleKind::Sedan.dims().half_length() + MIN_FOLLOW_GAP;
        assert!(coord < sedan_follow);

        // Once the turner has joined and moved clear of the first stretch, it is ok.
        let cleared = [
            snapshot_on_lane(10, 1, 80.0),
            snapshot_on_lane(20, 5, sedan_follow),
        ];
        let (coord, _) = nearest_entering_lane(&cleared, 0, 20, 5).unwrap();
        assert!(coord >= sedan_follow);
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
        let next_edge = g.node_edges[node]
            .iter()
            .copied()
            .find(|&e| e != edge && in_dir.dot(lane_dir(&g, e, node)).abs() < 0.5)
            .unwrap();
        let out_dir = lane_dir(&g, next_edge, node);
        let curve = turning_curve(edge, from, next_edge, &g);
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);

        // A pedestrian on the exit arm's crosswalk, near the lane the car joins.
        let right = out_dir.cross(Vec3::Y);
        let ped = g.nodes[node] + out_dir * crate::SIDEWALK_CENTER + right * crate::LANE_OFFSET;
        let station = station_of(&curve, ped);
        let lateral = {
            let t = (station / curve.length).clamp(0.0, 1.0);
            let rel = flat(ped - curve.point(t));
            let dir = curve.tangent(t);
            (rel.x * dir.z - rel.z * dir.x).abs()
        };
        assert!(lateral < corridor, "lateral={lateral}");
        let ped_obstacle = [Obstacle {
            pos: ped,
            half_length: PERSON_HALF_LENGTH,
            half_width: PERSON_HALF_WIDTH,
            forward: None,
            is_person: true,
            crossing_link_center: None,
        }];

        // A short 10 m corridor misses the crosswalk from the start of the turn,
        // while the longer obstacle look-ahead sees it immediately.
        assert!(turn_obstacle_room(
            &curve,
            0.0,
            &ped_obstacle,
            PLAYER_BLOCK_DISTANCE,
            half,
            corridor
        )
        .is_none());
        let lookahead = obstacle_lookahead(kind.cruise_range().0);
        assert!(lookahead >= crate::SIDEWALK_CENTER);
        let early_room = turn_obstacle_room(&curve, 0.0, &ped_obstacle, lookahead, half, corridor)
            .expect("long look-ahead must see the crosswalk from the turn start");
        let early_expected = (station - PERSON_HALF_LENGTH - half - PLAYER_STOP_CLEARANCE).max(0.0);
        assert!(
            (early_room - early_expected).abs() <= TURN_CORRIDOR_STEP,
            "early_room={early_room} expected={early_expected}"
        );

        let approach = (station - 6.0).max(0.0);
        let room = turn_obstacle_room(&curve, approach, &ped_obstacle, lookahead, half, corridor)
            .expect("turning car must see the pedestrian on the crosswalk ahead");
        let expected =
            (station - PERSON_HALF_LENGTH - approach - half - PLAYER_STOP_CLEARANCE).max(0.0);
        assert!(
            (room - expected).abs() <= TURN_CORRIDOR_STEP,
            "room={room} expected={expected}"
        );

        // The straight corridor along the initial tangent alone would miss the
        // crosswalk on the exit arm: the curve-aware check is what catches it.
        let (start, end) = g.lane(edge, from);
        let start_dir = flat(end - start).normalize();
        assert!(!player_in_path(curve.p0, start_dir, ped));

        // Once the car has passed the pedestrian it no longer blocks the turn.
        let passed = (station + 3.0).min(curve.length - 1e-3);
        if passed > station {
            assert!(
                turn_obstacle_room(&curve, passed, &ped_obstacle, lookahead, half, corridor)
                    .is_none()
            );
        }

        // A pedestrian off the swept corridor (beyond the lateral half width) is ignored.
        let t = (station / curve.length).clamp(0.0, 1.0);
        let side = curve.tangent(t).cross(Vec3::Y);
        let off_path = ped + side * (corridor + 0.5);
        let off_obstacle = [Obstacle {
            pos: off_path,
            half_length: PERSON_HALF_LENGTH,
            half_width: PERSON_HALF_WIDTH,
            forward: None,
            is_person: true,
            crossing_link_center: None,
        }];
        assert!(
            turn_obstacle_room(&curve, approach, &off_obstacle, lookahead, half, corridor)
                .is_none()
        );
        assert!(turn_obstacle_room(&curve, approach, &[], lookahead, half, corridor).is_none());
    }

    #[test]
    fn turning_car_brakes_to_a_stop_before_crosswalk_pedestrian() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let in_dir = lane_dir(&g, edge, from);
        let next_edge = g.node_edges[node]
            .iter()
            .copied()
            .find(|&e| e != edge && in_dir.dot(lane_dir(&g, e, node)).abs() < 0.5)
            .unwrap();
        let out_dir = lane_dir(&g, next_edge, node);
        let curve = turning_curve(edge, from, next_edge, &g);
        let right = out_dir.cross(Vec3::Y);
        let ped = g.nodes[node] + out_dir * crate::SIDEWALK_CENTER + right * crate::LANE_OFFSET;
        let station = station_of(&curve, ped);
        let ped_obstacle = [Obstacle {
            pos: ped,
            half_length: PERSON_HALF_LENGTH,
            half_width: PERSON_HALF_WIDTH,
            forward: None,
            is_person: true,
            crossing_link_center: None,
        }];

        // Drive the turn branch's stopping logic: the front bumper must stop
        // before the pedestrian on the crosswalk.
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);
        let cruise = 8.0;
        let lookahead = obstacle_lookahead(cruise);
        let mut distance = 0.0;
        let mut speed = cruise;
        let dt = 1.0 / 60.0;
        let mut passed_curve_end = false;
        for _ in 0..600 {
            let room =
                turn_obstacle_room(&curve, distance, &ped_obstacle, lookahead, half, corridor);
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
        assert!(
            !passed_curve_end,
            "turning car must not drive past the pedestrian"
        );
        assert!(speed < 1e-3, "speed={speed}");
        assert!(distance > 0.0, "turning car should have advanced");
        let bumper = distance + half;
        assert!(bumper < station, "bumper={bumper} station={station}");
        // The curve corridor samples every TURN_CORRIDOR_STEP metres, so the
        // estimated clearance can be off by up to one step.
        assert!(
            bumper
                <= station - PERSON_HALF_LENGTH - PLAYER_STOP_CLEARANCE + TURN_CORRIDOR_STEP + 1e-3,
            "bumper={bumper} station={station}"
        );
        assert!(distance < station - half);
    }

    #[test]
    fn turning_car_yields_before_exit_crosswalk_for_crossing_pedestrian() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let in_dir = lane_dir(&g, edge, from);
        let next_edge = g.node_edges[node]
            .iter()
            .copied()
            .find(|&e| e != edge && in_dir.dot(lane_dir(&g, e, node)).abs() < 0.5)
            .unwrap();
        let out_dir = lane_dir(&g, next_edge, node);
        let curve = turning_curve(edge, from, next_edge, &g);
        let kind = VehicleKind::Suv;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);
        let cruise = 6.0;
        let lookahead = obstacle_lookahead(cruise);
        let near_edge = crate::SIDEWALK_CENTER - crate::CROSSWALK_WIDTH * 0.5;
        let entry_station = curve_station_at_coord(&curve, g.nodes[node], out_dir, near_edge)
            .expect("exit crosswalk near edge lies on the turn curve");
        let stop_center = entry_station - half - PLAYER_STOP_CLEARANCE;
        assert!(stop_center > 0.0, "stop_center={stop_center}");
        let crosswalk_center = g.nodes[node] + out_dir * crate::SIDEWALK_CENTER;
        let right = out_dir.cross(Vec3::Y);
        let crossing_duration = 2.0 * crate::SIDEWALK_CENTER / crate::PED_CROSS_SPEED;
        let dt = 1.0 / 60.0;
        let mut distance = 0.0;
        let mut speed = cruise;
        let mut time = 0.0;
        let mut finished_at = None;
        for _ in 0..1200 {
            let on_link = time < crossing_duration;
            let ped_pos =
                crosswalk_center + right * (crate::SIDEWALK_CENTER - crate::PED_CROSS_SPEED * time);
            let ped_obstacle = [Obstacle {
                pos: ped_pos,
                half_length: PERSON_HALF_LENGTH,
                half_width: PERSON_HALF_WIDTH,
                forward: None,
                is_person: true,
                crossing_link_center: on_link.then_some(crosswalk_center),
            }];
            let mut target_speed = cruise;
            let mut stop_distance = f32::INFINITY;
            let mut obstacle_limit = f32::INFINITY;
            let t = (distance / curve.length.max(1e-3)).clamp(0.0, 1.0);
            let pos = curve.point(t);
            let fwd = curve.tangent(t);
            let straight_room =
                blocking_obstacle_room(pos, fwd, &ped_obstacle, lookahead, half, corridor);
            let curve_room =
                turn_obstacle_room(&curve, distance, &ped_obstacle, lookahead, half, corridor);
            let room = match (straight_room, curve_room) {
                (Some(straight), Some(curve)) => Some(straight.min(curve)),
                (straight, curve) => straight.or(curve),
            };
            if let Some(room) = room {
                obstacle_limit = obstacle_speed_limit(room);
                target_speed = target_speed.min(obstacle_limit);
                stop_distance = stop_distance.min(distance + room);
            }
            if pedestrian_on_exit_crosswalk(&ped_obstacle, g.nodes[node], out_dir) {
                let crosswalk_room = (stop_center - distance).max(0.0);
                let limit = obstacle_speed_limit(crosswalk_room);
                obstacle_limit = obstacle_limit.min(limit);
                target_speed = target_speed.min(limit);
                stop_distance = stop_distance.min(distance + crosswalk_room);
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
                finished_at = Some(time);
                break;
            }
            if on_link {
                assert!(
                    distance + half <= entry_station - PLAYER_STOP_CLEARANCE + 1e-3,
                    "front bumper crossed the exit crosswalk while a pedestrian was on its link at t={time:.2}"
                );
            }
            time += dt;
        }
        let finished_at = finished_at.expect("car must finish the turn after the crossing clears");
        assert!(
            finished_at >= crossing_duration - dt,
            "finished_at={finished_at} crossing_duration={crossing_duration}"
        );
    }

    #[test]
    fn cruise_car_brakes_smoothly_for_pedestrian_ahead() {
        let g = RoadGraph::grid(crate::GRID, BLOCK);
        let node = (crate::GRID / 2) * crate::GRID + crate::GRID / 2;
        let edge = g.node_edges[node][0];
        let from = g.other(edge, node);
        let (start, end) = g.lane(edge, from);
        let dir = flat(end - start).normalize();
        let kind = VehicleKind::Sedan;
        let half = kind.dims().half_length();
        let corridor = obstacle_half_width(kind);
        let cruise = kind.cruise_range().0;
        let ahead = 18.0;
        let start_progress = 20.0;
        let ped_pos = start + dir * (start_progress + ahead);
        let ped_obstacle = [Obstacle {
            pos: ped_pos,
            half_length: PERSON_HALF_LENGTH,
            half_width: PERSON_HALF_WIDTH,
            forward: None,
            is_person: true,
            crossing_link_center: None,
        }];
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
            if let Some(room) =
                blocking_obstacle_room(car_pos, dir, &ped_obstacle, lookahead, half, corridor)
            {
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
            // The stop cap can leave a sub-millimetre float residual in `room`,
            // so treat speeds below 1 mm/s as stopped.
            if decelerated && speed < 1e-3 {
                stopped = true;
                break;
            }
        }
        assert!(decelerated, "car should slow down for the pedestrian");
        assert!(stopped, "car should come to a stop, speed={speed}");
        let bumper = progress + half;
        let ped_along = start_progress + ahead;
        assert!(
            bumper <= ped_along - PERSON_HALF_LENGTH - PLAYER_STOP_CLEARANCE + 1e-3,
            "bumper={bumper} ped={ped_along}"
        );
        assert!(progress < ped_along, "car must stay behind the pedestrian");
    }

    /// A large bus must stop with its front bumper 0.5 m before the stop line,
    /// which puts its centre much farther back than a sedan's.
    #[test]
    fn bus_stops_at_stop_line_by_front_bumper() {
        let kind = VehicleKind::Bus;
        let half = kind.dims().half_length();
        let stop_pos = stop_position(kind);
        let sedan_stop = stop_position(VehicleKind::Sedan);
        assert!(
            stop_pos < sedan_stop - 3.0,
            "bus stop {stop_pos} must sit well behind sedan stop {sedan_stop}"
        );

        let mut progress = (stop_pos - 30.0).max(0.0);
        let mut speed = kind.cruise_range().1;
        let dt = 1.0 / 60.0;
        for _ in 0..900 {
            let distance = stop_pos - progress;
            let target = if should_stop_for_signal(Signal::Red, distance, speed) {
                speed_limit_for_distance(distance.max(0.0))
            } else {
                speed
            };
            speed = approach_speed_with_brake(speed, target, dt, MAX_BRAKE);
            if should_stop_for_signal(Signal::Red, distance, speed) {
                progress = stop_position_after(progress, speed * dt, stop_pos);
            } else {
                progress += speed * dt;
            }
        }

        assert!(
            progress <= stop_pos + 1e-4,
            "progress={progress} stop={stop_pos}"
        );
        assert!(
            (progress - stop_pos).abs() < 1e-3,
            "progress={progress} stop={stop_pos}"
        );
        assert!(speed < 1e-3, "bus should be stopped, speed={speed}");
        // Front bumper, not the centre, ends up STOP_LINE_BUMPER_GAP before the line.
        let front_bumper = progress + half;
        assert!(
            (LANE_LENGTH - front_bumper - STOP_LINE_BUMPER_GAP).abs() < 1e-3,
            "front_bumper={front_bumper} lane_end={LANE_LENGTH}"
        );
        assert!(front_bumper < LANE_LENGTH);
    }

    /// A sedan behind a bus must leave room for both the bus's half length and
    /// its own: the follow gap is MIN_FOLLOW_GAP between the two bumpers.
    #[test]
    fn sedan_behind_bus_follow_gap_uses_both_half_lengths() {
        let bus = VehicleKind::Bus;
        let sedan = VehicleKind::Sedan;
        let bus_half = bus.dims().half_length();
        let sedan_half = sedan.dims().half_length();

        let bus_progress = 60.0;
        let snapshots = [
            snapshot_on_lane_kind(0, 0, 30.0, sedan),
            snapshot_on_lane_kind(0, 0, bus_progress, bus),
        ];
        let ahead = nearest_ahead(&snapshots, 0).expect("bus ahead of sedan");
        assert!((ahead.center_distance - (bus_progress - 30.0)).abs() < 1e-4);
        assert!((ahead.other_half_length - bus_half).abs() < 1e-4);

        let center_distance = ahead.center_distance;
        let room = follow_room(center_distance, sedan_half, ahead.other_half_length);
        // Compared with the old sedan-only rule (one 4.4 m car + gap), the bus
        // half length removes another (bus_half - 2.2) metres of room.
        let old_rule_room = center_distance - 4.4 - MIN_FOLLOW_GAP;
        assert!(
            (old_rule_room - room - (bus_half + sedan_half - 4.4)).abs() < 1e-4,
            "room={room} old={old_rule_room}"
        );

        // At the exact stopping centre distance the bumper-to-bumper gap is MIN_FOLLOW_GAP.
        let stop_center = MIN_FOLLOW_GAP + bus_half + sedan_half;
        let stop_room = follow_room(stop_center, sedan_half, bus_half);
        assert!(stop_room.abs() < 1e-4, "stop_room={stop_room}");
        let bumper_gap = stop_center - bus_half - sedan_half;
        assert!((bumper_gap - MIN_FOLLOW_GAP).abs() < 1e-4);
        // The same centre distance would have been too close for a sedan-only rule.
        assert!(stop_center > MIN_FOLLOW_GAP + 2.0 * 2.2);

        // The bus's own stop position and spawn range leave its whole body on-lane.
        let (min_p, max_p) = spawn_progress_range(bus);
        assert!(min_p >= bus_half);
        assert!(max_p < stop_position(bus));
        assert!(max_p > min_p);
    }

    /// The spawn RNG draw must cover every kind in proportion to spawn_weight,
    /// and the live spawn system must attach that kind to spawned NPC cars.
    #[test]
    fn weighted_spawn_rolls_cover_every_kind() {
        let mut rng = StdRng::seed_from_u64(SPAWN_SEED);
        let mut counts = std::collections::HashMap::new();
        let draws = 5000;
        for _ in 0..draws {
            let kind = VehicleKind::from_roll(rng.random_range(0.0..1.0_f32));
            *counts.entry(kind).or_insert(0usize) += 1;
        }
        for kind in VehicleKind::ALL {
            let count = *counts.get(&kind).unwrap_or(&0);
            assert!(count > 0, "kind {kind:?} never drawn");
            let expected = draws as f32 * kind.spawn_weight() as f32 / 100.0;
            assert!(
                (count as f32 - expected).abs() <= expected * 0.35 + 10.0,
                "kind {kind:?} drawn {count} times, expected about {expected}"
            );
        }
    }

    #[test]
    fn spawn_system_assigns_kinds_sizes_and_visuals_headless() {
        use bevy::app::App;
        use std::time::Duration;

        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(Time::<()>::default());
        let mut chunks = HashSet::new();
        for cz in -6..=6 {
            for cx in -6..=6 {
                chunks.insert(IVec2::new(cx, cz));
            }
        }
        app.insert_resource(ActiveChunks(chunks));
        app.world_mut().spawn((Player, Transform::default()));
        app.add_systems(Startup, crate::vehicle_models_start_system)
            .add_systems(Update, traffic_spawn_system);

        let dt = Duration::from_secs_f32(1.0 / 60.0);
        for _ in 0..180 {
            app.world_mut().resource_mut::<Time<()>>().advance_by(dt);
            app.update();
        }

        let world = app.world_mut();
        let color_count = world.resource::<VehicleModels>().color_count();
        let mut query = world.query_filtered::<(
            &NpcCar,
            &Transform,
            &VehicleKind,
            &VehicleColor,
            Option<&Children>,
        ), With<NpcCar>>();
        let cars: Vec<(Transform, VehicleKind, bool)> = query
            .iter(world)
            .map(|(car, tf, kind, color, children)| {
                // Cruising speed must stay inside the kind's own range.
                let (lo, hi) = kind.cruise_range();
                assert!(
                    car.cruise >= lo && car.cruise <= hi,
                    "cruise {} outside {lo}..={hi} for {kind:?}",
                    car.cruise
                );
                assert!(
                    color.0 < color_count,
                    "paint color {} outside 0..{color_count} for {kind:?}",
                    color.0
                );
                (*tf, *kind, children.is_some_and(|c| !c.is_empty()))
            })
            .collect();
        assert!(
            cars.len() >= 20,
            "expected a decent NPC population, got {}",
            cars.len()
        );
        let mut seen = HashSet::new();
        for (tf, kind, has_children) in &cars {
            seen.insert(*kind);
            // Root sits at the body centre: y = height / 2.
            assert!(
                (tf.translation.y - kind.dims().height * 0.5).abs() < 1e-4,
                "y={} for {kind:?}",
                tf.translation.y
            );
            assert!(has_children, "missing visual children for {kind:?}");
        }
        assert_eq!(
            seen.len(),
            VehicleKind::ALL.len(),
            "every kind should appear among spawned NPCs: {seen:?}"
        );
    }

    use bevy_rapier3d::plugin::WriteRapierContext;

    const PHYSICS_DT: f32 = 1.0 / 60.0;

    /// Sedan obstacle built the way `traffic_drive_system` builds physical cars.
    fn sedan_obstacle(pos: Vec3, forward: Vec3) -> Obstacle {
        let dims = VehicleKind::Sedan.dims();
        Obstacle {
            pos,
            half_length: dims.half_length(),
            half_width: dims.width * 0.5,
            forward: Some(forward),
            is_person: false,
            crossing_link_center: None,
        }
    }

    #[test]
    fn obstacle_body_width_widens_the_blocking_corridor() {
        let kind = VehicleKind::Sedan;
        let lookahead = obstacle_lookahead(14.0);
        let room = |obstacle: Obstacle| {
            blocking_obstacle_room(
                Vec3::ZERO,
                Vec3::Z,
                &[obstacle],
                lookahead,
                kind.dims().half_length(),
                obstacle_half_width(kind),
            )
        };
        let ahead = |lateral: f32| sedan_obstacle(Vec3::new(lateral, 0.0, 12.0), Vec3::Z);
        // A car 1.5 m or 2 m to the side still overlaps this car's lane.
        assert!(room(ahead(1.5)).is_some());
        assert!(room(ahead(-2.0)).is_some());
        // Its body clears the lane once the offset exceeds both half widths (2.2 m).
        assert!(room(ahead(2.6)).is_none());
        // A car in the opposite lane, 5 m away, never blocks.
        assert!(room(ahead(5.0)).is_none());
        // A 45 degree car reaches 2.26 m sideways, so it blocks at 3.0 m offset
        // while an axis-aligned car at the same offset does not.
        let diagonal = Vec3::new(1.0, 0.0, 1.0).normalize();
        assert!(room(sedan_obstacle(Vec3::new(3.0, 0.0, 12.0), diagonal)).is_some());
        assert!(room(ahead(3.0)).is_none());
    }

    #[test]
    fn turning_car_uses_obstacle_body_width_too() {
        let kind = VehicleKind::Sedan;
        let curve = TurnCurve::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 20.0), Vec3::Z, Vec3::Z);
        let room = |lateral: f32| {
            turn_obstacle_room(
                &curve,
                0.0,
                &[sedan_obstacle(Vec3::new(lateral, 0.0, 12.0), Vec3::Z)],
                obstacle_lookahead(14.0),
                kind.dims().half_length(),
                obstacle_half_width(kind),
            )
        };
        assert!(room(1.5).is_some());
        assert!(room(2.0).is_some());
        assert!(room(5.0).is_none());
    }

    /// Rapier settings of the game crate's `rapier_config_start_system`.
    fn configure_game_rapier(mut context: WriteRapierContext) {
        let Ok(mut context) = context.single_mut() else {
            return;
        };
        let params = &mut context.simulation.integration_parameters;
        params.num_solver_iterations = 6;
        params.warmstart_coefficient = 0.0;
        params.contact_softness.natural_frequency = 50.0;
        params.contact_softness.damping_ratio = 50.0;
    }

    /// App with the game's physics timestep and a flat ground under the origin.
    fn physics_test_app(models: &VehicleModels) -> App {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use bevy_rapier3d::prelude::{Friction, NoUserData, RapierPhysicsPlugin};

        let mut app = App::new();
        app.insert_resource(models.clone())
            .add_plugins((
                TransformPlugin,
                TimePlugin,
                RapierPhysicsPlugin::<NoUserData>::default(),
            ))
            .insert_resource(TimestepMode::Interpolated {
                dt: PHYSICS_DT,
                time_scale: 1.0,
                substeps: 20,
            })
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(PHYSICS_DT),
            ))
            .add_systems(Startup, configure_game_rapier);
        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(400.0, 0.5, 400.0),
            Friction::coefficient(1.0),
        ));
        app
    }

    /// Whether two boxes on the ground plane overlap, by separating axes. Each box
    /// is (centre, forward, half length, half width).
    fn boxes_overlap(a: (Vec3, Vec3, f32, f32), b: (Vec3, Vec3, f32, f32)) -> bool {
        let (a_center, a_fwd, a_hl, a_hw) = a;
        let (b_center, b_fwd, b_hl, b_hw) = b;
        let a_right = Vec3::new(a_fwd.z, 0.0, -a_fwd.x);
        let b_right = Vec3::new(b_fwd.z, 0.0, -b_fwd.x);
        let delta = flat(b_center - a_center);
        [a_fwd, a_right, b_fwd, b_right].into_iter().all(|axis| {
            let a_reach = a_hl * a_fwd.dot(axis).abs() + a_hw * a_right.dot(axis).abs();
            let b_reach = b_hl * b_fwd.dot(axis).abs() + b_hw * b_right.dot(axis).abs();
            delta.dot(axis).abs() <= a_reach + b_reach
        })
    }

    /// Regression: the game steps physics with `TimestepMode::Interpolated { substeps: 20 }`
    /// and gives Rapier one body update per frame. A kinematic position body reaches
    /// that update within the first substep, so the solver sees 20x its real speed
    /// and launches a stationary dynamic car it touches. NPC cars must push it at
    /// their own speed instead, and must not pass through it.
    #[test]
    fn npc_contact_does_not_launch_stationary_dynamic_car() {
        use bevy::world_serialization::WorldAsset;
        use bevy_garage_car::{spawn_car_with_spec, CarSpec};

        let models = {
            let mut meshes = Assets::<Mesh>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            VehicleModels::build(&mut meshes, &mut materials)
        };
        let mut results = Vec::new();
        for npc_speed in [5.0_f32, 10.0_f32] {
            let mut app = physics_test_app(&models);
            let spec = CarSpec::default();
            let target_half_length = spec.size.hl;
            let wheel_scene = Handle::<WorldAsset>::default();
            let target = {
                let mut commands = app.world_mut().commands();
                spawn_car_with_spec(
                    &mut commands,
                    None,
                    &wheel_scene,
                    false,
                    Transform::from_xyz(0.0, spec.ground_offset() + 0.06, 30.0),
                    spec,
                    1000.0,
                )
            };
            app.world_mut().flush();
            app.finish();
            // Let the suspended car settle onto its wheels before the hit.
            for _ in 0..120 {
                app.update();
            }
            let rest = app
                .world()
                .entity(target)
                .get::<Transform>()
                .expect("target Transform")
                .translation;
            let kind = VehicleKind::Sedan;
            let npc_half = kind.dims().half_length();
            let npc_start = Vec3::new(
                0.0,
                kind.dims().height * 0.5,
                rest.z - npc_half - target_half_length - 2.0,
            );
            let npc = {
                let mut commands = app.world_mut().commands();
                spawn_npc_car(
                    &mut commands,
                    &models,
                    kind,
                    0,
                    NpcCar {
                        edge: 0,
                        from: 0,
                        progress: 0.0,
                        speed: npc_speed,
                        cruise: npc_speed,
                        next_edge: None,
                        turn: None,
                    },
                    npc_start,
                    Quat::IDENTITY,
                )
            };
            app.world_mut().flush();

            let mut max_target_speed = 0.0_f32;
            for _ in 0..150 {
                {
                    // Drive the NPC the way `traffic_drive_system` does: velocity for
                    // a velocity body, one frame of travel for a position body.
                    let mut npc_ref = app.world_mut().entity_mut(npc);
                    if *npc_ref.get::<RigidBody>().unwrap() == RigidBody::KinematicVelocityBased {
                        npc_ref.get_mut::<Velocity>().unwrap().linear = Vec3::Z * npc_speed;
                    } else {
                        npc_ref.get_mut::<Transform>().unwrap().translation.z +=
                            npc_speed * PHYSICS_DT;
                    }
                }
                app.update();
                let speed = app
                    .world()
                    .entity(target)
                    .get::<Velocity>()
                    .expect("target Velocity")
                    .linear
                    .length();
                max_target_speed = max_target_speed.max(speed);
            }
            // Gap between the car's rear and the NPC's front: negative means the NPC
            // has passed through the car.
            let target_z = app
                .world()
                .entity(target)
                .get::<Transform>()
                .unwrap()
                .translation
                .z;
            let npc_z = app
                .world()
                .entity(npc)
                .get::<Transform>()
                .unwrap()
                .translation
                .z;
            let gap = target_z - npc_z - npc_half - target_half_length;
            results.push((npc_speed, max_target_speed, gap));
        }
        for (npc_speed, max_target_speed, gap) in results {
            assert!(
                max_target_speed <= npc_speed * 1.5,
                "npc at {npc_speed} m/s launched the stationary car to {max_target_speed} m/s"
            );
            assert!(
                gap > -0.3,
                "npc at {npc_speed} m/s passed through the stationary car (gap {gap} m)"
            );
        }
    }

    /// A player car rolling out of its lane at 2 m/s must never overlap NPC traffic
    /// during 60 s of simulation: the NPC brakes or waits instead of driving into it.
    #[test]
    fn drifting_player_is_never_hit_by_npc_traffic_in_60_seconds() {
        use bevy::world_serialization::WorldAsset;
        use bevy_garage_car::{spawn_car_with_spec, CarSpec};

        let models = {
            let mut meshes = Assets::<Mesh>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            VehicleModels::build(&mut meshes, &mut materials)
        };
        let mut app = physics_test_app(&models);
        let graph = RoadGraph::grid(crate::GRID, BLOCK);
        app.insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(SignalClockOffset::default())
            .add_systems(Update, traffic_drive_system);

        let spec = CarSpec::default();
        let kind = VehicleKind::Sedan;
        let wheel_scene = Handle::<WorldAsset>::default();
        let (player_half_length, player_half_width) = (spec.size.hl, spec.size.hw);
        let lane_car = NpcCar {
            edge: 0,
            from: 0,
            progress: 10.0,
            speed: 10.0,
            cruise: 10.0,
            next_edge: None,
            turn: None,
        };
        let (lane_ground, lane_fwd) = car_pose(&graph, &lane_car);
        let lane_right = Vec3::new(lane_fwd.z, 0.0, -lane_fwd.x);
        // The player starts 30 m ahead in the same lane and settles before traffic runs.
        let player = {
            let mut commands = app.world_mut().commands();
            spawn_car_with_spec(
                &mut commands,
                None,
                &wheel_scene,
                true,
                Transform::from_translation(
                    lane_ground + lane_fwd * 30.0 + Vec3::Y * (spec.ground_offset() + 0.06),
                )
                .with_rotation(yaw_rotation(lane_fwd)),
                spec,
                1000.0,
            )
        };
        app.world_mut().flush();
        app.finish();
        for _ in 0..120 {
            app.update();
        }
        let npc = {
            let mut commands = app.world_mut().commands();
            spawn_npc_car(
                &mut commands,
                &models,
                kind,
                0,
                lane_car,
                lane_ground + Vec3::Y * kind.dims().height * 0.5,
                yaw_rotation(lane_fwd),
            )
        };
        app.world_mut().flush();

        let drift = (lane_fwd + lane_right).normalize() * 2.0;
        let npc_start = lane_ground;
        for frame in 0..60 * 60 {
            {
                let mut player_ref = app.world_mut().entity_mut(player);
                let mut velocity = player_ref.get_mut::<Velocity>().unwrap();
                velocity.linear = Vec3::new(drift.x, velocity.linear.y, drift.z);
            }
            app.update();
            let player_tf = *app.world().entity(player).get::<Transform>().unwrap();
            let npc_tf = *app.world().entity(npc).get::<Transform>().unwrap();
            let npc_box = (
                npc_tf.translation,
                npc_tf.rotation * Vec3::Z,
                kind.dims().half_length(),
                kind.dims().width * 0.5,
            );
            let player_box = (
                player_tf.translation,
                player_tf.rotation * Vec3::Z,
                player_half_length,
                player_half_width,
            );
            let overlap = boxes_overlap(npc_box, player_box);
            assert!(!overlap, "player and NPC car overlap at frame {frame}");
        }

        let player_pos = app
            .world()
            .entity(player)
            .get::<Transform>()
            .unwrap()
            .translation;
        let npc_pos = app
            .world()
            .entity(npc)
            .get::<Transform>()
            .unwrap()
            .translation;
        let player_lateral = flat(player_pos - lane_ground).dot(lane_right).abs();
        assert!(
            player_lateral > 3.0,
            "player never left the lane: {player_lateral} m"
        );
        assert!(
            flat(npc_pos - npc_start).length() > 50.0,
            "NPC stopped driving instead of yielding"
        );
    }

    /// A car that moves forward slowly ahead of a stopped NPC (pushed, or rolling away)
    /// must not be followed. The NPC stops at its gap and keeps its place while the car
    /// stays in its corridor, and never drives into the car.
    #[test]
    fn npc_holds_its_gap_behind_a_car_that_moves_away_slowly() {
        use bevy::world_serialization::WorldAsset;
        use bevy_garage_car::spawn_car_with_spec;

        let models = {
            let mut meshes = Assets::<Mesh>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            VehicleModels::build(&mut meshes, &mut materials)
        };
        let mut app = physics_test_app(&models);
        let graph = RoadGraph::grid(crate::GRID, BLOCK);
        app.insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(SignalClockOffset::default())
            .add_systems(Update, traffic_drive_system);
        let spec = CarSpec::default();
        let kind = VehicleKind::Sedan;
        let wheel_scene = Handle::<WorldAsset>::default();
        let npc_car = NpcCar {
            edge: 0,
            from: 0,
            progress: 10.0,
            speed: 14.0,
            cruise: 14.0,
            next_edge: None,
            turn: None,
        };
        let (npc_ground, fwd) = car_pose(&graph, &npc_car);
        // The harness ground covers only the origin, so lay a plate under this lane.
        app.world_mut().spawn((
            Transform::from_xyz(npc_ground.x, -0.5, npc_ground.z),
            RigidBody::Fixed,
            Collider::cuboid(200.0, 0.5, 200.0),
            Friction::coefficient(1.0),
        ));
        let car_ground = car_pose(
            &graph,
            &NpcCar {
                edge: 0,
                from: 0,
                progress: 50.0,
                speed: 0.0,
                cruise: 0.0,
                next_edge: None,
                turn: None,
            },
        )
        .0;
        let car = {
            let mut commands = app.world_mut().commands();
            spawn_car_with_spec(
                &mut commands,
                None,
                &wheel_scene,
                true,
                Transform::from_translation(car_ground + Vec3::Y * (spec.ground_offset() + 0.06))
                    .with_rotation(yaw_rotation(fwd)),
                CarSpec::default(),
                1000.0,
            )
        };
        app.world_mut().flush();
        app.finish();
        for _ in 0..120 {
            app.update();
        }
        let npc = {
            let mut commands = app.world_mut().commands();
            spawn_npc_car(
                &mut commands,
                &models,
                kind,
                0,
                npc_car,
                npc_ground + Vec3::Y * kind.dims().height * 0.5,
                yaw_rotation(fwd),
            )
        };
        app.world_mut().flush();

        let push = fwd * 0.5;
        let car_half = spec.size.hl;
        let npc_half = kind.dims().half_length();
        let mut hold_frame = None;
        let mut progress_at_hold = 0.0_f32;
        let mut last = (0.0_f32, 0.0_f32);
        for frame in 0..60 * 20 {
            {
                let mut car_ref = app.world_mut().entity_mut(car);
                let mut velocity = car_ref.get_mut::<Velocity>().unwrap();
                velocity.linear = Vec3::new(push.x, velocity.linear.y, push.z);
            }
            app.update();
            let car_tf = *app.world().entity(car).get::<Transform>().unwrap();
            let npc_tf = *app.world().entity(npc).get::<Transform>().unwrap();
            let logic = app.world().entity(npc).get::<NpcCar>().unwrap();
            let (logic_speed, logic_progress) = (logic.speed, logic.progress);
            let gap = flat(car_tf.translation - npc_tf.translation).dot(fwd) - car_half - npc_half;
            last = (gap, logic_speed);
            assert!(
                gap > -0.05,
                "frame {frame}: NPC drove into the car (gap {gap} m)"
            );
            if hold_frame.is_none() && gap < 1.0 && logic_speed < 0.05 {
                hold_frame = Some(frame);
                progress_at_hold = logic_progress;
            }
            // After it has stopped at its gap it must not follow the car forward.
            if let Some(start) = hold_frame {
                if frame >= start + 60 {
                    assert!(
                        logic_speed < 0.05,
                        "frame {frame}: NPC follows the car at {logic_speed} m/s (gap {gap} m)"
                    );
                    assert!(
                        logic_progress - progress_at_hold < 0.05,
                        "frame {frame}: NPC advanced {} m behind a car it had stopped for",
                        logic_progress - progress_at_hold
                    );
                }
            }
        }
        assert!(
            hold_frame.is_some(),
            "the NPC never stopped behind the car (final gap {} m, speed {} m/s)",
            last.0,
            last.1
        );
    }

    /// The `NpcSim` server path: the same drive system without physics, with the car
    /// moved by the test each frame like a player the server updates from the client.
    #[test]
    fn headless_npc_holds_its_gap_behind_a_car_that_moves_away_slowly() {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};

        let models = {
            let mut meshes = Assets::<Mesh>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            VehicleModels::build(&mut meshes, &mut materials)
        };
        let graph = RoadGraph::grid(crate::GRID, BLOCK);
        let mut app = App::new();
        app.add_plugins((TransformPlugin, TimePlugin))
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(PHYSICS_DT),
            ))
            .insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(SignalClockOffset::default())
            .add_systems(Update, traffic_drive_system);
        let kind = VehicleKind::Sedan;
        let npc_car = NpcCar {
            edge: 0,
            from: 0,
            progress: 10.0,
            speed: 14.0,
            cruise: 14.0,
            next_edge: None,
            turn: None,
        };
        let (npc_ground, fwd) = car_pose(&graph, &npc_car);
        let car_ground = car_pose(
            &graph,
            &NpcCar {
                progress: 50.0,
                ..npc_car
            },
        )
        .0;
        let car = app
            .world_mut()
            .spawn((
                Player,
                Car::default(),
                CarSpec::default(),
                Transform::from_translation(car_ground + Vec3::Y * 0.5)
                    .with_rotation(yaw_rotation(fwd)),
            ))
            .id();
        let npc = {
            let mut commands = app.world_mut().commands();
            spawn_npc_car(
                &mut commands,
                &models,
                kind,
                0,
                npc_car,
                npc_ground + Vec3::Y * kind.dims().height * 0.5,
                yaw_rotation(fwd),
            )
        };
        app.world_mut().flush();
        app.update();

        let push = fwd * 0.5;
        let car_half = CarSpec::default().size.hl;
        let npc_half = kind.dims().half_length();
        let mut hold_frame = None;
        let mut progress_at_hold = 0.0_f32;
        let mut last = (0.0_f32, 0.0_f32);
        for frame in 0..60 * 20 {
            {
                let mut car_tf = app.world_mut().entity_mut(car);
                let mut tf = car_tf.get_mut::<Transform>().unwrap();
                tf.translation += push * PHYSICS_DT;
            }
            app.update();
            let car_tf = *app.world().entity(car).get::<Transform>().unwrap();
            let npc_tf = *app.world().entity(npc).get::<Transform>().unwrap();
            let logic = app.world().entity(npc).get::<NpcCar>().unwrap();
            let (logic_speed, logic_progress) = (logic.speed, logic.progress);
            let gap = flat(car_tf.translation - npc_tf.translation).dot(fwd) - car_half - npc_half;
            last = (gap, logic_speed);
            assert!(
                gap > -0.05,
                "frame {frame}: NPC drove into the car (gap {gap} m)"
            );
            if hold_frame.is_none() && gap < 1.0 && logic_speed < 0.05 {
                hold_frame = Some(frame);
                progress_at_hold = logic_progress;
            }
            if let Some(start) = hold_frame {
                if frame >= start + 60 {
                    assert!(
                        logic_speed < 0.05,
                        "frame {frame}: NPC follows the car at {logic_speed} m/s"
                    );
                    assert!(
                        logic_progress - progress_at_hold < 0.05,
                        "frame {frame}: NPC advanced {} m behind a car it had stopped for",
                        logic_progress - progress_at_hold
                    );
                }
            }
        }
        assert!(
            hold_frame.is_some(),
            "the NPC never stopped behind the car (final gap {} m, speed {} m/s)",
            last.0,
            last.1
        );
    }

    /// An NPC that starts with its front past a stopped car's rear must stop there, not
    /// drive on through the car.
    #[test]
    fn npc_starting_against_a_stopped_car_stops_without_driving_on() {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};

        let models = {
            let mut meshes = Assets::<Mesh>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            VehicleModels::build(&mut meshes, &mut materials)
        };
        let graph = RoadGraph::grid(crate::GRID, BLOCK);
        let mut app = App::new();
        app.add_plugins((TransformPlugin, TimePlugin))
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(PHYSICS_DT),
            ))
            .insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(SignalClockOffset::default())
            .add_systems(Update, traffic_drive_system);
        let kind = VehicleKind::Sedan;
        let npc_car = NpcCar {
            edge: 0,
            from: 0,
            progress: 10.0,
            speed: 8.0,
            cruise: 8.0,
            next_edge: None,
            turn: None,
        };
        let (npc_ground, fwd) = car_pose(&graph, &npc_car);
        // Car centre 0.3 m ahead of the NPC's front bumper: already overlapping.
        let car_centre =
            npc_ground + fwd * (kind.dims().half_length() - 0.3 + CarSpec::default().size.hl);
        app.world_mut().spawn((
            Player,
            Car::default(),
            CarSpec::default(),
            Transform::from_translation(car_centre + Vec3::Y * 0.5)
                .with_rotation(yaw_rotation(fwd)),
        ));
        let npc = {
            let mut commands = app.world_mut().commands();
            spawn_npc_car(
                &mut commands,
                &models,
                kind,
                0,
                npc_car,
                npc_ground + Vec3::Y * kind.dims().height * 0.5,
                yaw_rotation(fwd),
            )
        };
        app.world_mut().flush();
        // Braking from 8 m/s at the comfortable 4 m/s^2 takes 2 s; allow 5 s.
        for _ in 0..300 {
            app.update();
        }
        let logic = app.world().entity(npc).get::<NpcCar>().unwrap();
        assert!(
            logic.speed < 0.05,
            "NPC still driving at {} m/s",
            logic.speed
        );
        assert!(
            logic.progress < 10.0 + 0.1,
            "NPC drove on to progress {} through the car",
            logic.progress
        );
    }
}

#[cfg(test)]
mod kind_drive_tests {
    use crate::hijack::vehicle_spec;
    use crate::VehicleKind;
    use bevy_garage_car::drive_harness::{idle_drift, measure, median_metrics};

    const SETTLE_S: f32 = 3.0;

    #[test]
    fn parked_vehicles_of_every_kind_stay_put_for_60s_without_input() {
        let mut failures = Vec::new();
        for kind in VehicleKind::ALL {
            let d = idle_drift(vehicle_spec(kind), kind.mass(), SETTLE_S);
            if d.displacement > 0.05 || d.max_yaw_deg > 0.5 || d.max_speed_3d >= 0.05 {
                failures.push(format!(
                    "{kind:?}: 순이동 {:.4} m, 최대 yaw {:.3}도, 3D 속도 최대 {:.4} m/s",
                    d.displacement, d.max_yaw_deg, d.max_speed_3d
                ));
            }
        }
        assert!(failures.is_empty(), "정지 실패:\n{}", failures.join("\n"));
    }

    #[test]
    #[ignore = "종별 구동 지표 중앙값 출력용(착지 뒤 시작 시점 3회)"]
    fn print_kind_drive_metrics() {
        for kind in VehicleKind::ALL {
            let runs: Vec<_> = [1.0f32, 1.5, 2.0]
                .iter()
                .map(|&s| measure(|| vehicle_spec(kind), kind.mass(), s))
                .collect();
            eprintln!("KIND {kind:?} {}", median_metrics(&runs).summary());
        }
    }
}
