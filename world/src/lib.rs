// 오픈월드 도시의 공유 도로 그래프·청크 좌표와 하위 시스템(도로·스트리밍·교통·플레이어)을 묶는 플러그인
pub mod car_lights;
pub mod driver_pose;
pub mod hero;
pub mod hijack;
pub mod npc;
pub mod npc_models;
pub mod pedestrian;
pub mod player;
pub mod player_car;
pub mod prompt;
pub mod roads;
pub mod streaming;
pub mod street_props;
pub mod traffic;
pub mod vehicle;

use bevy::prelude::*;
use std::collections::HashSet;

pub use car_lights::*;
pub use hijack::*;
pub use npc::*;
pub use npc_models::*;
pub use pedestrian::*;
pub use player::*;
pub use player_car::*;
pub use prompt::*;
pub use roads::*;
pub use streaming::*;
pub use street_props::*;
pub use traffic::*;
pub use vehicle::*;

/// Intersections per side of the square street grid. Odd, so intersection centers
/// sit on multiples of `BLOCK` and every chunk boundary (a multiple of `CHUNK_SIZE`)
/// runs through intersections, never through a block or the middle of a road.
pub const GRID: usize = 25;
/// Distance between neighbouring intersection centers.
pub const BLOCK: f32 = 120.;
/// Half width of the asphalt (one lane per direction plus shoulder).
pub const ROAD_HALF_WIDTH: f32 = 6.;
/// Lane center offset from the road centerline (right-hand traffic).
pub const LANE_OFFSET: f32 = 2.5;
/// Sidewalk width on each side of a road.
pub const SIDEWALK_WIDTH: f32 = 4.;
/// Pedestrians walk on the sidewalk centerline, this far from a road centerline.
pub const SIDEWALK_CENTER: f32 = ROAD_HALF_WIDTH + SIDEWALK_WIDTH * 0.5;
/// Width of a zebra crosswalk along the road. Each road arm has one crosswalk next to
/// the intersection, centered `SIDEWALK_CENTER` from the intersection center, so it
/// joins the sidewalk corners on both sides of the road.
pub const CROSSWALK_WIDTH: f32 = 3.;
/// Distance from an intersection center to the stop line (= lane end). Behind the
/// crosswalk so stopped cars leave it free.
pub const STOP_LINE_OFFSET: f32 = SIDEWALK_CENTER + CROSSWALK_WIDTH * 0.5 + 0.5;
/// Length of one driving lane between two stop lines.
pub const LANE_LENGTH: f32 = BLOCK - 2. * STOP_LINE_OFFSET;
/// Pedestrian walking speed while crossing a road, m/s.
pub const PED_CROSS_SPEED: f32 = 2.;
/// Seconds a pedestrian needs for a whole crossing link, sidewalk corner to sidewalk
/// corner (`2 * SIDEWALK_CENTER`), so the road part is covered with margin.
pub const PED_CROSS_TIME: f32 = 2. * SIDEWALK_CENTER / PED_CROSS_SPEED;
/// Side length of a streaming chunk (square, aligned to world origin).
pub const CHUNK_SIZE: f32 = 240.;
/// Chunks within this Chebyshev distance of the focus chunk stay loaded.
pub const LOAD_RADIUS: i32 = 2;
/// Full signal cycle in seconds: X green, X yellow, Z green, Z yellow.
pub const SIGNAL_CYCLE: f32 = 20.;
pub const SIGNAL_GREEN: f32 = 8.;
pub const SIGNAL_YELLOW: f32 = 2.;
/// Maximum horizontal distance from the on-foot character to a car (player car or
/// NPC car) for entering or hijacking it.
pub const ENTER_RANGE: f32 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoadAxis {
    /// Road runs along world X.
    X,
    /// Road runs along world Z.
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Green,
    Yellow,
    Red,
}

/// A two-way road segment between two neighbouring intersections.
#[derive(Clone, Copy, Debug)]
pub struct RoadEdge {
    pub a: usize,
    pub b: usize,
    pub axis: RoadAxis,
}

/// Street grid shared by roads, traffic and player spawning.
#[derive(Resource, Debug)]
pub struct RoadGraph {
    /// Intersection centers, y = 0. Index = `iz * GRID + ix`.
    pub nodes: Vec<Vec3>,
    pub edges: Vec<RoadEdge>,
    /// For each node, the indices of edges touching it.
    pub node_edges: Vec<Vec<usize>>,
}

impl RoadGraph {
    /// Square grid of `n` x `n` intersections, `block` apart, centered on the origin.
    pub fn grid(n: usize, block: f32) -> Self {
        let half = (n as f32 - 1.) * 0.5;
        let mut nodes = Vec::with_capacity(n * n);
        for iz in 0..n {
            for ix in 0..n {
                nodes.push(Vec3::new(
                    (ix as f32 - half) * block,
                    0.,
                    (iz as f32 - half) * block,
                ));
            }
        }
        let mut edges = vec![];
        let mut node_edges = vec![vec![]; n * n];
        let mut add = |a: usize, b: usize, axis: RoadAxis| {
            node_edges[a].push(edges.len());
            node_edges[b].push(edges.len());
            edges.push(RoadEdge { a, b, axis });
        };
        for iz in 0..n {
            for ix in 0..n {
                let i = iz * n + ix;
                if ix + 1 < n {
                    add(i, i + 1, RoadAxis::X);
                }
                if iz + 1 < n {
                    add(i, i + n, RoadAxis::Z);
                }
            }
        }
        Self {
            nodes,
            edges,
            node_edges,
        }
    }

    /// The other end of `edge` seen from `from`.
    pub fn other(&self, edge: usize, from: usize) -> usize {
        let e = &self.edges[edge];
        if e.a == from {
            e.b
        } else {
            e.a
        }
    }

    /// Right-hand driving lane on `edge` when travelling away from node `from`:
    /// (start, end), both at y = 0, each trimmed by `STOP_LINE_OFFSET` from the
    /// intersection centers, so `end` is the stop line.
    pub fn lane(&self, edge: usize, from: usize) -> (Vec3, Vec3) {
        let a = self.nodes[from];
        let b = self.nodes[self.other(edge, from)];
        let dir = (b - a).normalize();
        let right = dir.cross(Vec3::Y);
        (
            a + dir * STOP_LINE_OFFSET + right * LANE_OFFSET,
            b - dir * STOP_LINE_OFFSET + right * LANE_OFFSET,
        )
    }

    /// Index of the intersection closest to `p` (horizontal distance).
    pub fn nearest_node(&self, p: Vec3) -> usize {
        let p = p.xz();
        (0..self.nodes.len())
            .min_by(|&i, &j| {
                let di = self.nodes[i].xz().distance_squared(p);
                let dj = self.nodes[j].xz().distance_squared(p);
                di.total_cmp(&dj)
            })
            .unwrap()
    }

    /// Light state at intersection `node` for traffic moving along `axis` at time `t` (seconds).
    pub fn signal(&self, node: usize, axis: RoadAxis, t: f32) -> Signal {
        let phase = (t + node as f32 * 3.7).rem_euclid(SIGNAL_CYCLE);
        let half = SIGNAL_CYCLE * 0.5;
        let local = match axis {
            RoadAxis::X => phase,
            RoadAxis::Z => (phase + half).rem_euclid(SIGNAL_CYCLE),
        };
        if local < SIGNAL_GREEN {
            Signal::Green
        } else if local < SIGNAL_GREEN + SIGNAL_YELLOW {
            Signal::Yellow
        } else {
            Signal::Red
        }
    }

    /// Whether a pedestrian at intersection `node` may START crossing the road that
    /// runs along `road_axis` at time `t`. Crossing that road means walking parallel
    /// to the other axis, so it follows the other axis' light: it must be green now
    /// and must not turn red before `PED_CROSS_TIME` has passed.
    pub fn crossing_allowed(&self, node: usize, road_axis: RoadAxis, t: f32) -> bool {
        let walk_axis = match road_axis {
            RoadAxis::X => RoadAxis::Z,
            RoadAxis::Z => RoadAxis::X,
        };
        self.signal(node, walk_axis, t) == Signal::Green
            && self.signal(node, walk_axis, t + PED_CROSS_TIME) != Signal::Red
    }

    /// Ground bounds (min, max) in x/z covering the whole grid plus a margin of one block.
    pub fn bounds(&self) -> (Vec2, Vec2) {
        let mut min = Vec2::splat(f32::MAX);
        let mut max = Vec2::splat(f32::MIN);
        for p in &self.nodes {
            min = min.min(p.xz());
            max = max.max(p.xz());
        }
        (min - Vec2::splat(BLOCK), max + Vec2::splat(BLOCK))
    }

    /// Spawn transform for the player car at the start of the game.
    pub fn player_spawn_transform(&self) -> Transform {
        self.spawn_transform_near(Vec3::ZERO)
    }

    /// Spawn transform for a car on the lane leaving the node nearest `p`, facing
    /// along the lane (car forward is +Z), at the track's spawn height.
    pub fn spawn_transform_near(&self, p: Vec3) -> Transform {
        let from = self.nearest_node(p);
        let edge = self.node_edges[from][0];
        let (start, end) = self.lane(edge, from);
        let dir = (end - start).normalize();
        let pos = start + dir * 10. + Vec3::Y * 0.47;
        Transform::from_translation(pos).with_rotation(Quat::from_rotation_arc(Vec3::Z, dir))
    }
}

/// Chunk coordinate containing world position `p`.
pub fn chunk_of(p: Vec3) -> IVec2 {
    IVec2::new(
        (p.x / CHUNK_SIZE).floor() as i32,
        (p.z / CHUNK_SIZE).floor() as i32,
    )
}

/// World-space x/z bounds (min, max) of chunk `c`.
pub fn chunk_bounds(c: IVec2) -> (Vec2, Vec2) {
    let min = c.as_vec2() * CHUNK_SIZE;
    (min, min + Vec2::splat(CHUNK_SIZE))
}

/// Currently loaded chunks, maintained by `chunk_streaming_system`.
#[derive(Resource, Default, Debug)]
pub struct ActiveChunks(pub HashSet<IVec2>);

/// Entities belonging to a chunk. Despawned when that chunk unloads.
#[derive(Component, Clone, Copy, Debug)]
pub struct ChunkMember(pub IVec2);

#[derive(Message, Clone, Copy, Debug)]
pub struct ChunkLoaded(pub IVec2);

#[derive(Message, Clone, Copy, Debug)]
pub struct ChunkUnloaded(pub IVec2);

/// Marks an NPC pedestrian root entity (spawned by `pedestrian_spawn_system`).
/// NPC cars treat pedestrians as obstacles.
#[derive(Component, Debug)]
pub struct Pedestrian;

/// Written by `enter_exit_car_system` when the on-foot player presses F next to an
/// NPC car (closer than any physical car). The on-foot character is already
/// despawned; `hijack_system` replaces the NPC with a drivable physical car.
#[derive(Message, Clone, Copy, Debug)]
pub struct HijackRequest {
    /// The `NpcCar` entity to replace.
    pub npc: Entity,
    /// NPC car transform at the moment of the hijack (root, y at the NPC's height).
    pub transform: Transform,
    /// NPC speed along its forward direction, m/s.
    pub speed: f32,
    /// Body type of the hijacked NPC; the physical car keeps this look and size.
    pub kind: VehicleKind,
    /// Paint color index of the hijacked NPC (`VehicleColor`), kept by the car.
    pub color_index: usize,
}

/// Paint color index (into `VehicleModels`) of an NPC car or a hijacked car.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VehicleColor(pub usize);

/// Seconds added to the local clock when evaluating traffic signals. 0 in single
/// player; the network client sets it so every player sees the same lights.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct SignalClockOffset(pub f64);

impl SignalClockOffset {
    /// Signal time in `[0, SIGNAL_CYCLE)` for a local elapsed time in seconds. The
    /// offset is added and reduced modulo the cycle in f64, then narrowed to f32.
    pub fn signal_time(&self, local_elapsed: f64) -> f32 {
        (local_elapsed + self.0).rem_euclid(f64::from(SIGNAL_CYCLE)) as f32
    }
}

pub struct WorldPlugin;

impl Plugin for WorldPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            npc_models::NpcModelsPlugin,
            car_lights::CarLightsPlugin,
            hero::HeroPlugin,
            player_car::PlayerCarPlugin,
            street_props::StreetPropsPlugin,
        ))
            .insert_resource(RoadGraph::grid(GRID, BLOCK))
            .init_resource::<ActiveChunks>()
            .init_resource::<SignalClockOffset>()
            .init_resource::<NpcAuthority>()
            .add_message::<ChunkLoaded>()
            .add_message::<ChunkUnloaded>()
            .add_message::<HijackRequest>()
            .add_systems(
                Startup,
                (
                    world_ground_start_system,
                    vehicle_models_start_system,
                    pedestrian_assets_start_system,
                ),
            )
            .add_systems(
                Update,
                (
                    chunk_streaming_system,
                    spawn_chunk_system.after(chunk_streaming_system),
                    signal_light_system,
                    traffic_spawn_system
                        .after(chunk_streaming_system)
                        .run_if(npc::local_npc_authority),
                    traffic_drive_system
                        .after(traffic_spawn_system)
                        .after(pedestrian_walk_system)
                        .run_if(npc::local_npc_authority),
                    enter_exit_car_system.after(bevy_garage_car::CarSet::Input),
                    player_on_foot_system.after(enter_exit_car_system),
                    hijack_system.after(enter_exit_car_system),
                    interaction_prompt_system.after(hijack_system),
                    pedestrian_spawn_system
                        .after(chunk_streaming_system)
                        .run_if(npc::local_npc_authority),
                    pedestrian_walk_system
                        .after(pedestrian_spawn_system)
                        .run_if(npc::local_npc_authority),
                    npc_car_puppet_system,
                    npc_ped_puppet_system,
                ),
            );
    }
}

#[cfg(test)]
mod npc_follow_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_shape() {
        let g = RoadGraph::grid(GRID, BLOCK);
        assert_eq!(g.nodes.len(), GRID * GRID);
        assert_eq!(g.edges.len(), 2 * GRID * (GRID - 1));
        // Corner has 2 roads, inner node has 4.
        assert_eq!(g.node_edges[0].len(), 2);
        assert_eq!(g.node_edges[GRID + 1].len(), 4);
    }

    #[test]
    fn lanes_are_right_hand_and_opposite() {
        let g = RoadGraph::grid(3, BLOCK);
        let e = g.node_edges[4][0];
        let (from, to) = (g.edges[e].a, g.edges[e].b);
        let (s1, e1) = g.lane(e, from);
        let (s2, e2) = g.lane(e, to);
        let dir = (e1 - s1).normalize();
        // Right of travel direction.
        let center = (g.nodes[from] + g.nodes[to]) * 0.5;
        let mid = (s1 + e1) * 0.5;
        assert!((mid - center).dot(dir.cross(Vec3::Y)) > 0.);
        // Opposite lanes on opposite sides, LANE_OFFSET * 2 apart.
        assert!(((s1 + e1) * 0.5).distance((s2 + e2) * 0.5) - 2. * LANE_OFFSET < 1e-3);
        assert!(((e1 - s1).length() - LANE_LENGTH).abs() < 1e-3);
    }

    #[test]
    fn signals_never_both_green() {
        let g = RoadGraph::grid(4, BLOCK);
        for node in 0..g.nodes.len() {
            let mut t = 0.;
            while t < SIGNAL_CYCLE * 2. {
                let x = g.signal(node, RoadAxis::X, t);
                let z = g.signal(node, RoadAxis::Z, t);
                assert!(x == Signal::Red || z == Signal::Red, "node {node} t {t}");
                t += 0.25;
            }
        }
    }

    #[test]
    fn crossing_only_with_parallel_green_and_enough_time() {
        let g = RoadGraph::grid(4, BLOCK);
        const _: () = assert!(PED_CROSS_TIME < SIGNAL_GREEN + SIGNAL_YELLOW);
        const _: () = assert!(STOP_LINE_OFFSET > SIDEWALK_CENTER + CROSSWALK_WIDTH * 0.5);
        for node in 0..g.nodes.len() {
            let mut t = 0.;
            let mut allowed_any = false;
            while t < SIGNAL_CYCLE * 2. {
                for (road, walk) in [(RoadAxis::X, RoadAxis::Z), (RoadAxis::Z, RoadAxis::X)] {
                    if g.crossing_allowed(node, road, t) {
                        allowed_any = true;
                        // Cars on the crossed road are stopped for the whole crossing.
                        let mut s = t;
                        while s <= t + PED_CROSS_TIME {
                            assert_ne!(g.signal(node, road, s), Signal::Green, "node {node} t {t}");
                            s += 0.25;
                        }
                        assert_eq!(g.signal(node, walk, t), Signal::Green);
                    }
                }
                t += 0.25;
            }
            assert!(allowed_any);
        }
    }

    #[test]
    fn chunks() {
        assert_eq!(chunk_of(Vec3::new(1., 0., 1.)), IVec2::ZERO);
        assert_eq!(chunk_of(Vec3::new(-1., 0., 250.)), IVec2::new(-1, 1));
        let (min, max) = chunk_bounds(IVec2::new(-1, 1));
        assert_eq!(min, Vec2::new(-CHUNK_SIZE, CHUNK_SIZE));
        assert_eq!(max, Vec2::new(0., 2. * CHUNK_SIZE));
    }

    #[test]
    fn zero_signal_offset_keeps_local_signals() {
        let g = RoadGraph::grid(4, BLOCK);
        let offset = SignalClockOffset::default();
        let mut t = 0.0f32;
        while t < SIGNAL_CYCLE {
            for node in 0..g.nodes.len() {
                for axis in [RoadAxis::X, RoadAxis::Z] {
                    assert_eq!(
                        g.signal(node, axis, offset.signal_time(f64::from(t))),
                        g.signal(node, axis, t),
                        "node {node} t {t}"
                    );
                }
            }
            t += 0.25;
        }
    }

    #[test]
    fn signal_offset_aligns_clients_with_different_local_clocks() {
        let g = RoadGraph::grid(4, BLOCK);
        // Shared server time; each client's local clock started at a different moment.
        let server_time = 1_000_037.25;
        let (local_a, local_b) = (1_000.25, 4_321.75);
        let offset_a = SignalClockOffset(server_time - local_a);
        let offset_b = SignalClockOffset(server_time - local_b);
        assert_ne!(
            SignalClockOffset::default().signal_time(local_a),
            SignalClockOffset::default().signal_time(local_b)
        );
        for step in 0..400 {
            let dt = f64::from(step) * 0.25;
            let a = offset_a.signal_time(local_a + dt);
            let b = offset_b.signal_time(local_b + dt);
            assert_eq!(a, b, "step {step}");
            for node in 0..g.nodes.len() {
                for axis in [RoadAxis::X, RoadAxis::Z] {
                    assert_eq!(
                        g.signal(node, axis, a),
                        g.signal(node, axis, b),
                        "node {node} step {step}"
                    );
                }
            }
        }
    }
}
