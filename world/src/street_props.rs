// 도로 가장자리의 공사 구역 소품과 인도 끝의 쓰레기통을 계획하고 굴리게 하는 모듈
use std::collections::HashMap;

use bevy::camera::visibility::VisibilityRange;
use bevy::prelude::*;
use bevy::world_serialization::{WorldAsset, WorldAssetRoot, WorldInstanceReady};
use bevy_garage_car::STATIC_GROUP;
use bevy_rapier3d::prelude::*;

use crate::{
    chunk_of, ChunkLoaded, ChunkMember, RoadGraph, BLOCK, SIDEWALK_CENTER, STOP_LINE_OFFSET,
};

/// Top surface of the sidewalk mesh. The physics ground stays at y = 0, so a
/// prop that stands on the sidewalk is drawn this much higher than it collides.
pub const SIDEWALK_TOP: f32 = 0.15;
/// Half width of the band the pedestrians walk in, around the sidewalk centre.
pub const PEDESTRIAN_HALF_WIDTH: f32 = 1.0;
/// Smallest gap between a sidewalk prop and the pedestrian band.
pub const PEDESTRIAN_CLEARANCE: f32 = 0.2;
/// No construction prop may reach this close to the road centreline.
pub const ZONE_INNER_LIMIT: f32 = 4.1;
/// Smallest distance from the road centreline to a construction prop's centre.
pub const ZONE_CENTRE_MIN: f32 = 4.3;
/// Largest distance from the road centreline to a construction prop's centre.
pub const ZONE_CENTRE_MAX: f32 = 5.9;
/// Smallest construction zone length (m).
pub const ZONE_MIN_LENGTH: f32 = 12.0;
/// Largest construction zone length (m).
pub const ZONE_MAX_LENGTH: f32 = 20.0;
/// Smallest gap between a construction zone and the nearest stop line (m).
pub const ZONE_STOP_CLEARANCE: f32 = 15.0;
/// Smallest gap between a construction zone and the player's spawn point (m).
pub const ZONE_SPAWN_CLEARANCE: f32 = 30.0;
/// One road out of this many carries a construction zone.
pub const ZONE_ROAD_EVERY: u64 = 7;
/// Edge of the road that carries a construction zone, as a road index remainder.
const ZONE_ROAD_PHASE: u64 = 3;
/// Distance from the camera beyond which a prop is not drawn (m).
pub const PROP_DRAW_RANGE: f32 = 120.0;
/// A prop that drifts further than this from its planned spot is removed (m).
pub const PROP_MAX_DRIFT: f32 = 60.0;
/// Height the collider starts above the road (m). Props are spawned asleep, so
/// the solver never resolves the first contact; without this gap the contact
/// appears at once and nudges the sleeping body sideways.
pub const PROP_SLEEP_CLEARANCE: f32 = 0.005;
/// Friction of a prop against the road.
const PROP_FRICTION: f32 = 0.8;
/// A prop that is still this close to its planned spot counts as resting (m).
const PROP_HOLD_DISTANCE: f32 = 0.012;
/// A prop that moves slower than this counts as resting (m/s).
const PROP_HOLD_SPEED: f32 = 0.25;
/// A prop that turns slower than this counts as resting (rad/s).
const PROP_HOLD_SPIN: f32 = 0.6;
/// Linear damping of a moving prop (1/s).
const PROP_LINEAR_DAMPING: f32 = 0.4;
/// Angular damping of a moving prop (1/s).
const PROP_ANGULAR_DAMPING: f32 = 0.8;
/// Lateral offset of the cone line where the taper starts (m).
const ZONE_TAPER_OUTER: f32 = 5.30;
/// Lateral offset of the cone line where the work area starts (m).
const ZONE_TAPER_INNER: f32 = 4.40;
/// Lateral offset of the delineator post / cone line (m).
const ZONE_INNER_LINE: f32 = 4.40;
/// Lateral offset of the barrier wall line (m).
const ZONE_OUTER_LINE: f32 = 5.60;
/// Lateral offset of the railing that closes the zone (m).
const ZONE_FENCE_LINE: f32 = 5.00;
/// Length of the cone taper at the approaching end of a zone (m).
const ZONE_TAPER_LENGTH: f32 = 5.0;
/// Salt of the construction zone random stream.
const ZONE_SALT: u64 = 0x5A17_0000_0000_0001;
/// Salt of the trash can random stream.
const TRASH_SALT: u64 = 0x5A17_0000_0000_0002;
/// Salt of the construction zone layout random stream.
const ZONE_LAYOUT_SALT: u64 = 0x5A17_0000_0000_0003;

/// The kinds of street furniture this module places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropKind {
    /// Big traffic cone.
    TrafficConeLarge,
    /// Small traffic cone.
    TrafficConeSmall,
    /// Delineator post.
    DelineatorPost,
    /// Crash barrier wall.
    BarrierWall,
    /// Fixed railing.
    BarrierFence,
    /// Green trash can.
    TrashCanGreen,
    /// Recycling bin.
    RecycleBin,
}

/// One primitive piece of a prop's collider, relative to the prop origin
/// (bottom centre of the model, +Y up).
#[derive(Clone, Copy, Debug)]
pub enum PropShape {
    /// Axis aligned box.
    Cuboid {
        center: Vec3,
        half: Vec3,
    },
    /// Upright cylinder.
    Cylinder {
        center: Vec3,
        radius: f32,
        half_height: f32,
    },
    /// Upright cone with the apex up.
    Cone {
        center: Vec3,
        radius: f32,
        half_height: f32,
    },
}

/// Everything the module knows about one kind of street furniture.
#[derive(Clone, Copy, Debug)]
pub struct PropSpec {
    /// Which kind this is.
    pub kind: PropKind,
    /// Model file name without the folder and extension.
    pub name: &'static str,
    /// Size of the model in metres: X (width) x height x Z (depth).
    pub size: Vec3,
    /// Mass in kg. None means the prop is bolted down and never moves.
    pub mass: Option<f32>,
    /// Height of the centre of mass above the prop origin (m).
    pub com_height: f32,
    /// Primitive pieces of the collider.
    pub shapes: &'static [PropShape],
}

/// The seven props the city is dressed with.
pub const PROP_SPECS: [PropSpec; 7] = [
    PropSpec {
        kind: PropKind::TrafficConeLarge,
        name: "traffic_cone_large",
        size: Vec3::new(0.428, 0.751, 0.428),
        mass: Some(4.5),
        com_height: 0.12,
        shapes: &[
            PropShape::Cuboid {
                center: Vec3::new(0.0, 0.025, 0.0),
                half: Vec3::new(0.214, 0.025, 0.214),
            },
            PropShape::Cone {
                center: Vec3::new(0.0, 0.4005, 0.0),
                radius: 0.16,
                half_height: 0.3505,
            },
        ],
    },
    PropSpec {
        kind: PropKind::TrafficConeSmall,
        name: "traffic_cone_small",
        size: Vec3::new(0.255, 0.457, 0.256),
        mass: Some(1.5),
        com_height: 0.09,
        shapes: &[
            PropShape::Cuboid {
                center: Vec3::new(0.0, 0.02, 0.0),
                half: Vec3::new(0.1275, 0.02, 0.128),
            },
            PropShape::Cone {
                center: Vec3::new(0.0, 0.2485, 0.0),
                radius: 0.095,
                half_height: 0.2085,
            },
        ],
    },
    PropSpec {
        kind: PropKind::DelineatorPost,
        name: "delineator_post",
        size: Vec3::new(0.395, 1.076, 0.449),
        mass: Some(6.0),
        com_height: 0.32,
        shapes: &[
            PropShape::Cuboid {
                center: Vec3::new(0.0, 0.03, 0.0),
                half: Vec3::new(0.1975, 0.03, 0.2245),
            },
            PropShape::Cuboid {
                center: Vec3::new(0.0, 0.568, 0.0),
                half: Vec3::new(0.06, 0.508, 0.045),
            },
        ],
    },
    PropSpec {
        kind: PropKind::BarrierWall,
        name: "barrier_wall",
        size: Vec3::new(1.829, 2.036, 0.471),
        mass: Some(60.0),
        com_height: 0.42,
        shapes: &[
            PropShape::Cuboid {
                center: Vec3::new(0.0, 0.06, 0.0),
                half: Vec3::new(0.9145, 0.06, 0.2355),
            },
            PropShape::Cuboid {
                center: Vec3::new(0.0, 1.078, 0.0),
                half: Vec3::new(0.78, 0.958, 0.13),
            },
        ],
    },
    PropSpec {
        kind: PropKind::BarrierFence,
        name: "barrier_fence",
        size: Vec3::new(1.230, 1.072, 0.230),
        mass: None,
        com_height: 0.536,
        shapes: &[PropShape::Cuboid {
            center: Vec3::new(0.0, 0.536, 0.0),
            half: Vec3::new(0.615, 0.536, 0.115),
        }],
    },
    PropSpec {
        kind: PropKind::TrashCanGreen,
        name: "trash_can_green",
        size: Vec3::new(0.836, 1.173, 0.876),
        mass: Some(17.0),
        com_height: 0.45,
        shapes: &[PropShape::Cylinder {
            center: Vec3::new(0.0, 0.5865, 0.0),
            radius: 0.418,
            half_height: 0.5865,
        }],
    },
    PropSpec {
        kind: PropKind::RecycleBin,
        name: "recycle_bin",
        size: Vec3::new(0.420, 0.651, 0.420),
        mass: Some(20.0),
        com_height: 0.30,
        shapes: &[PropShape::Cylinder {
            center: Vec3::new(0.0, 0.3255, 0.0),
            radius: 0.21,
            half_height: 0.3255,
        }],
    },
];

/// Spec of one prop kind.
pub fn prop_spec(kind: PropKind) -> &'static PropSpec {
    PROP_SPECS
        .iter()
        .find(|spec| spec.kind == kind)
        .expect("every prop kind has a spec")
}

/// One prop placed on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropPlan {
    /// Which prop this is.
    pub kind: PropKind,
    /// World position of the prop origin (bottom centre of the model).
    pub position: Vec3,
    /// World rotation of the model.
    pub rotation: Quat,
    /// Chunk that owns the prop and despawns it again.
    pub chunk: IVec2,
}

/// One construction zone planned on a road segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstructionZone {
    /// Road segment the zone is on.
    pub edge: usize,
    /// Which side of the road the zone sits on (+1 or -1 along the road's right).
    pub side: f32,
    /// World position of the end that traffic on this side reaches first, on
    /// the road centreline.
    pub start: Vec3,
    /// World position of the end that traffic on this side reaches last, on the
    /// road centreline.
    pub end: Vec3,
    /// Length of the zone along the road (m).
    pub length: f32,
}

/// A prop that is currently in the world.
#[derive(Component, Clone, Copy, Debug)]
pub struct StreetProp {
    /// Which kind of prop this is.
    pub kind: PropKind,
    /// Planned position. A prop that drifts too far from it is removed.
    pub home: Vec3,
}

/// Handles of the prop models, loaded once when an asset server is present.
#[derive(Resource, Clone, Debug)]
pub struct StreetPropAssets {
    scenes: HashMap<PropKind, Handle<WorldAsset>>,
}

impl StreetPropAssets {
    /// Loads every prop model from the props folder.
    pub fn load(server: &AssetServer) -> Self {
        let mut scenes = HashMap::new();
        for spec in PROP_SPECS {
            scenes.insert(
                spec.kind,
                server.load(format!("props/{}.glb#Scene0", spec.name)),
            );
        }
        Self { scenes }
    }

    /// Model of one prop kind.
    pub fn scene(&self, kind: PropKind) -> Option<&Handle<WorldAsset>> {
        self.scenes.get(&kind)
    }
}

/// Geometry of one road segment, used while planning.
struct RoadFrame {
    /// First end point of the segment.
    a: Vec3,
    /// Unit vector from the first to the second end point.
    dir: Vec3,
    /// Unit vector to the right of the travel direction.
    right: Vec3,
}

/// Frame of one road segment.
fn road_frame(graph: &RoadGraph, edge: usize) -> RoadFrame {
    let e = &graph.edges[edge];
    let a = graph.nodes[e.a];
    let b = graph.nodes[e.b];
    let dir = (b - a).normalize();
    let right = dir.cross(Vec3::Y);
    RoadFrame { a, dir, right }
}

/// Yaw that turns the model's local +X axis onto the given direction.
fn yaw_x_along(dir: Vec3) -> f32 {
    (-dir.z).atan2(dir.x)
}

/// Yaw that turns the model's local +Z axis onto the given direction.
fn yaw_z_along(dir: Vec3) -> f32 {
    dir.x.atan2(dir.z)
}

/// Signed distance of a point from the road centreline.
#[cfg(test)]
fn lateral_offset(frame: &RoadFrame, p: Vec3) -> f32 {
    (p - frame.a).dot(frame.right)
}

/// Half of the prop's footprint that reaches towards the road's right, taking
/// the model's rotation into account.
#[cfg(test)]
fn lateral_reach(spec: &PropSpec, rotation: Quat, right: Vec3) -> f32 {
    let axis_x = rotation * Vec3::X;
    let axis_z = rotation * Vec3::Z;
    spec.size.x * 0.5 * axis_x.dot(right).abs() + spec.size.z * 0.5 * axis_z.dot(right).abs()
}

/// Horizontal distance from a point to a segment.
fn horizontal_distance_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let p = Vec2::new(p.x, p.z);
    let a = Vec2::new(a.x, a.z);
    let b = Vec2::new(b.x, b.z);
    let ab = b - a;
    let len = ab.length();
    if len <= f32::EPSILON {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Deterministic pseudo random numbers for one road.
struct RoadRng(u64);

impl RoadRng {
    /// Random stream of one road and one purpose.
    fn new(seed: u64) -> Self {
        RoadRng(mix64(seed))
    }

    /// Next raw number.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Uniform value in [lo, hi).
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform integer in [0, n).
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }
}

/// Scrambles a seed so neighbouring roads get unrelated numbers.
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Plans the construction zone of one road, if that road carries one.
pub fn plan_construction_zone(graph: &RoadGraph, edge: usize) -> Option<ConstructionZone> {
    if (edge as u64) % ZONE_ROAD_EVERY != ZONE_ROAD_PHASE {
        return None;
    }
    let frame = road_frame(graph, edge);
    let mut rng = RoadRng::new(mix64((edge as u64) ^ ZONE_SALT));
    let length = rng.range(ZONE_MIN_LENGTH, ZONE_MAX_LENGTH);
    // The stop lines sit STOP_LINE_OFFSET from both ends of the segment.
    let first_free = STOP_LINE_OFFSET + ZONE_STOP_CLEARANCE;
    let last_free = BLOCK - STOP_LINE_OFFSET - ZONE_STOP_CLEARANCE - length;
    if last_free < first_free {
        return None;
    }
    let s0 = rng.range(first_free, last_free);
    let side = if rng.below(2) == 0 { 1.0 } else { -1.0 };
    let start = frame.a + frame.dir * s0;
    let end = start + frame.dir * length;
    // Traffic keeps right, so the other side of the road is driven backwards.
    let (start, end) = if side > 0.0 { (start, end) } else { (end, start) };
    // The player starts the game here, so no zone may block that spot.
    let spawn = graph.player_spawn_transform().translation;
    if horizontal_distance_to_segment(spawn, start, end) < ZONE_SPAWN_CLEARANCE {
        return None;
    }
    Some(ConstructionZone {
        edge,
        side,
        start,
        end,
        length,
    })
}

/// Every construction zone of the city.
pub fn construction_zones(graph: &RoadGraph) -> Vec<ConstructionZone> {
    (0..graph.edges.len())
        .filter_map(|edge| plan_construction_zone(graph, edge))
        .collect()
}

/// Plans the props of one construction zone.
fn zone_prop_plans(graph: &RoadGraph, zone: &ConstructionZone) -> Vec<PropPlan> {
    let frame = road_frame(graph, zone.edge);
    let side = zone.side;
    let travel = frame.dir * side;
    let yaw_road = Quat::from_rotation_y(yaw_x_along(travel));
    let yaw_across = Quat::from_rotation_y(yaw_x_along(frame.right * side));
    let mut rng = RoadRng::new(mix64((zone.edge as u64) ^ ZONE_LAYOUT_SALT));
    let mut plans = Vec::new();
    let mut push = |kind: PropKind, s: f32, lateral: f32, rotation: Quat| {
        let position = zone.start + travel * s + frame.right * (lateral * side);
        plans.push(PropPlan {
            kind,
            position,
            rotation,
            chunk: chunk_of(position),
        });
    };

    // The approaching end tapers: the cone line moves in towards the centre so
    // the lane narrows into the work area.
    let taper_length = ZONE_TAPER_LENGTH.min(zone.length * 0.4);
    let taper_count = 5usize;
    for i in 0..taper_count {
        let t = i as f32 / (taper_count - 1) as f32;
        let lateral = ZONE_TAPER_OUTER + (ZONE_TAPER_INNER - ZONE_TAPER_OUTER) * t;
        push(
            PropKind::TrafficConeLarge,
            t * taper_length,
            lateral,
            Quat::IDENTITY,
        );
    }

    // The road side of the work area is marked with delineator posts and small cones.
    let mut s = taper_length + 0.6;
    let mut cone = true;
    while s < zone.length - 1.2 {
        if cone {
            push(PropKind::TrafficConeSmall, s, ZONE_INNER_LINE, Quat::IDENTITY);
        } else {
            push(PropKind::DelineatorPost, s, ZONE_INNER_LINE, yaw_road);
        }
        cone = !cone;
        s += 1.6;
    }

    // The inner side of the work area is closed with a few crash barriers.
    let wall_count = 2 + rng.below(2) as usize;
    let wall_pitch = 2.0;
    let wall_start = (zone.length - 1.0 - wall_count as f32 * wall_pitch).max(taper_length + 0.4);
    for i in 0..wall_count {
        let s = wall_start + (i as f32 + 0.5) * wall_pitch;
        push(PropKind::BarrierWall, s, ZONE_OUTER_LINE, yaw_road);
    }

    // A railing closes the far end of the zone.
    push(PropKind::BarrierFence, zone.length, ZONE_FENCE_LINE, yaw_across);

    plans
}

/// Plans the trash cans of one road.
fn trash_prop_plans(graph: &RoadGraph, edge: usize) -> Vec<PropPlan> {
    let frame = road_frame(graph, edge);
    let mut rng = RoadRng::new(mix64((edge as u64) ^ TRASH_SALT));
    let count = rng.below(4) as usize;
    let mut plans = Vec::new();
    for _ in 0..count {
        let side = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        let kind = if rng.below(2) == 0 {
            PropKind::TrashCanGreen
        } else {
            PropKind::RecycleBin
        };
        let spec = prop_spec(kind);
        // The bin faces the road, so its depth (the Z size) reaches sideways.
        // Behind the pedestrian band, on the inner end of the sidewalk.
        let lateral = SIDEWALK_CENTER
            + PEDESTRIAN_HALF_WIDTH
            + PEDESTRIAN_CLEARANCE
            + spec.size.z * 0.5;
        let s = rng.range(15.0, BLOCK - 15.0);
        let position = frame.a + frame.dir * s + frame.right * (lateral * side);
        // The bin faces the road.
        let forward = frame.right * (-side);
        plans.push(PropPlan {
            kind,
            position,
            rotation: Quat::from_rotation_y(yaw_z_along(forward)),
            chunk: chunk_of(position),
        });
    }
    plans
}

/// Every prop planned on one road: the trash cans and, on some roads, a
/// construction zone. The result only depends on the road, so it never
/// changes between runs.
pub fn plan_edge_props(graph: &RoadGraph, edge: usize) -> Vec<PropPlan> {
    let mut plans = trash_prop_plans(graph, edge);
    if let Some(zone) = plan_construction_zone(graph, edge) {
        plans.extend(zone_prop_plans(graph, &zone));
    }
    plans
}

/// Every prop of the city, grouped by the chunk that owns it.
#[derive(Default, Debug)]
pub struct StreetPropIndex {
    by_chunk: HashMap<IVec2, Vec<PropPlan>>,
}

impl StreetPropIndex {
    /// Plans every road once and groups the props by their chunk.
    pub fn build(graph: &RoadGraph) -> Self {
        let mut by_chunk: HashMap<IVec2, Vec<PropPlan>> = HashMap::new();
        for edge in 0..graph.edges.len() {
            for plan in plan_edge_props(graph, edge) {
                by_chunk.entry(plan.chunk).or_default().push(plan);
            }
        }
        Self { by_chunk }
    }

    /// Props that belong to one chunk.
    pub fn chunk(&self, chunk: IVec2) -> &[PropPlan] {
        self.by_chunk.get(&chunk).map_or(&[], Vec::as_slice)
    }

    /// Number of planned props in the whole city.
    pub fn len(&self) -> usize {
        self.by_chunk.values().map(Vec::len).sum()
    }

    /// Whether the city has no props at all.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Principal inertia of a prop: a mass on a post of the given height standing
/// on a footprint of the given size.
fn principal_inertia(mass: f32, width: f32, depth: f32, com: f32) -> Vec3 {
    let rod = com * com / 3.0;
    Vec3::new(
        mass * (rod + depth * depth / 12.0),
        mass * (width * width + depth * depth) / 12.0,
        mass * (rod + width * width / 12.0),
    )
}

/// Collider of one prop, built from its simple shapes.
fn build_collider(spec: &PropSpec) -> Collider {
    let parts: Vec<(Vec3, Quat, Collider)> = spec
        .shapes
        .iter()
        .map(|shape| match *shape {
            PropShape::Cuboid { center, half } => (
                center,
                Quat::IDENTITY,
                Collider::cuboid(half.x, half.y, half.z),
            ),
            PropShape::Cylinder {
                center,
                radius,
                half_height,
            } => (center, Quat::IDENTITY, Collider::cylinder(half_height, radius)),
            PropShape::Cone {
                center,
                radius,
                half_height,
            } => (center, Quat::IDENTITY, Collider::cone(half_height, radius)),
        })
        .collect();
    Collider::compound(parts)
}

/// Height the model is lifted by so that a sidewalk prop stands on the
/// sidewalk instead of sinking into it.
fn visual_lift(kind: PropKind) -> f32 {
    match kind {
        PropKind::TrashCanGreen | PropKind::RecycleBin => SIDEWALK_TOP,
        _ => 0.0,
    }
}

/// Spawns one planned prop with its collider and, when the models are loaded,
/// its visual.
pub fn spawn_street_prop(
    commands: &mut Commands,
    plan: PropPlan,
    chunk: IVec2,
    assets: Option<&StreetPropAssets>,
) -> Entity {
    let spec = prop_spec(plan.kind);
    let prop = commands
        .spawn((
            Name::new(format!("street-prop-{}", spec.name)),
            ChunkMember(chunk),
            Transform::from_translation(plan.position + Vec3::Y * PROP_SLEEP_CLEARANCE)
                .with_rotation(plan.rotation),
            // The model is a child, and its visibility is inherited from here.
            Visibility::default(),
            StreetProp {
                kind: plan.kind,
                home: plan.position,
            },
        ))
        .id();
    if let Some(scene) = assets.and_then(|assets| assets.scene(plan.kind)) {
        commands
            .spawn((
                Name::new(format!("street-prop-model-{}", spec.name)),
                WorldAssetRoot(scene.clone()),
                Transform::from_xyz(0.0, visual_lift(plan.kind), 0.0),
                ChildOf(prop),
            ))
            .observe(on_prop_model_ready);
    }
    let mut entity = commands.entity(prop);
    entity.insert((
        build_collider(spec),
        ColliderScale::Absolute(Vec3::ONE),
        // Cars and the player character only collide with the static group.
        CollisionGroups::new(STATIC_GROUP, Group::ALL),
        Friction::coefficient(PROP_FRICTION),
        Restitution::coefficient(0.0),
    ));
    match spec.mass {
        None => {
            entity.insert(RigidBody::Fixed);
        }
        Some(mass) => {
            entity.insert((
                RigidBody::Dynamic,
                ColliderMassProperties::MassProperties(MassProperties {
                    // The centre of mass sits low, so a prop that is clipped
                    // tips over instead of sliding away.
                    local_center_of_mass: Vec3::new(0.0, spec.com_height, 0.0),
                    mass,
                    principal_inertia: principal_inertia(
                        mass,
                        spec.size.x,
                        spec.size.z,
                        spec.com_height,
                    ),
                    principal_inertia_local_frame: Quat::IDENTITY,
                }),
                Damping {
                    linear_damping: PROP_LINEAR_DAMPING,
                    angular_damping: PROP_ANGULAR_DAMPING,
                },
                // Props start asleep, so the solver skips them until
                // something touches them.
                Sleeping {
                    sleeping: true,
                    ..default()
                },
                // The screen is faster than the physics, so bridge the frames.
                TransformInterpolation::default(),
                Velocity::zero(),
            ));
        }
    }
    prop
}

/// Applies the draw distance to the model once its scene is ready.
fn on_prop_model_ready(
    ready: On<WorldInstanceReady>,
    children: Query<&Children>,
    meshes: Query<(), With<Mesh3d>>,
    mut commands: Commands,
) {
    for entity in crate::npc_models::subtree(ready.entity, &children) {
        if meshes.contains(entity) {
            commands
                .entity(entity)
                .insert(VisibilityRange::abrupt(0.0, PROP_DRAW_RANGE));
        }
    }
}

/// Loads the prop models when an asset server is available.
fn load_street_prop_assets_system(mut commands: Commands, server: Option<Res<AssetServer>>) {
    let Some(server) = server else {
        return;
    };
    commands.insert_resource(StreetPropAssets::load(&server));
}

/// Spawns the props of every chunk that just became visible.
fn spawn_street_props_system(
    mut commands: Commands,
    mut chunk_events: MessageReader<ChunkLoaded>,
    graph: Res<RoadGraph>,
    assets: Option<Res<StreetPropAssets>>,
    mut index: Local<Option<StreetPropIndex>>,
) {
    let index = index.get_or_insert_with(|| StreetPropIndex::build(&graph));
    for ev in chunk_events.read() {
        for plan in index.chunk(ev.0) {
            spawn_street_prop(&mut commands, *plan, ev.0, assets.as_deref());
        }
    }
}

/// Removes props that were pushed far away from their planned spot.
fn despawn_drifted_props_system(mut commands: Commands, props: Query<(Entity, &StreetProp, &Transform)>) {
    for (entity, prop, transform) in &props {
        if (transform.translation - prop.home).length() > PROP_MAX_DRIFT {
            commands.entity(entity).despawn();
        }
    }
}

/// Puts a prop that still stands where it was placed back to sleep.
///
/// Rapier wakes a sleeping body as soon as its collider touches the road, and
/// the soft contacts of the game let such a body creep sideways while it
/// settles, so a prop would drift a centimetre or two before it sleeps again.
/// This runs between the physics synchronisation and the physics step, so the
/// body is put back to sleep before the solver can move it. A prop therefore
/// only starts moving when something really touches it.
fn hold_resting_props_system(
    mut context: WriteRapierContext,
    props: Query<(&RapierRigidBodyHandle, &StreetProp, &Transform)>,
) {
    let Ok(context) = context.single_mut() else {
        return;
    };
    let bodies = context.rigidbody_set.into_inner();
    for (handle, prop, transform) in &props {
        let Some(body) = bodies.bodies.get_mut(handle.0) else {
            continue;
        };
        if body.is_sleeping() {
            continue;
        }
        let resting = (transform.translation - prop.home).length() < PROP_HOLD_DISTANCE
            && body.linvel().length() < PROP_HOLD_SPEED
            && body.angvel().length() < PROP_HOLD_SPIN;
        if resting {
            body.sleep();
        }
    }
}

/// Tilt of a prop in degrees. Zero means it stands upright.
pub fn prop_tilt_deg(rotation: Quat) -> f32 {
    let up = rotation * Vec3::Y;
    up.y.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Places the street furniture of the open world city.
pub struct StreetPropsPlugin;

impl Plugin for StreetPropsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, load_street_prop_assets_system)
            .add_systems(
                Update,
                (
                    spawn_street_props_system.after(crate::streaming::chunk_streaming_system),
                    despawn_drifted_props_system,
                ),
            )
            .add_systems(
                PostUpdate,
                hold_resting_props_system
                    .after(PhysicsSet::SyncBackend)
                    .before(PhysicsSet::StepSimulation),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        player::FootCharacter, streaming::chunk_streaming_system, ActiveChunks, ChunkUnloaded,
        GRID, ROAD_HALF_WIDTH, SIDEWALK_WIDTH,
    };
    use bevy::asset::AssetPlugin;
    use bevy::input::InputPlugin;
    use bevy::time::{TimePlugin, TimeUpdateStrategy};
    use bevy::transform::TransformPlugin;
    use bevy_garage_car::drive_harness::Rig;
    use bevy_garage_car::{
        aero_system, esp_system, spawn_car_with_spec, CarRes, CarSpec, Player, CAR_TRAINING_GROUP,
        SEDAN_CAR_MASS,
    };
    use bevy_rapier3d::plugin::{NoUserData, RapierPhysicsPlugin, WriteRapierContext};
    use std::time::Duration;

    /// Physics step of the game (TimestepMode::Interpolated).
    const DT: f32 = 1.0 / 60.0;
    /// 50 km/h in m/s.
    const FIFTY_KMH: f32 = 50.0 / 3.6;
    /// Capsule of the on-foot player: half height and radius.
    const CHARACTER_HALF_HEIGHT: f32 = 0.6;
    const CHARACTER_RADIUS: f32 = 0.3;
    /// Height of the character capsule centre above the ground.
    const CHARACTER_CENTER_HEIGHT: f32 = CHARACTER_HALF_HEIGHT + CHARACTER_RADIUS;

    /// Same solver settings as the game (see src/lib.rs).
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

    /// Headless app with the game's physics settings and a flat road.
    fn physics_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            AssetPlugin::default(),
            InputPlugin,
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ));
        app.insert_resource(TimestepMode::Interpolated {
            dt: DT,
            time_scale: 1.0,
            substeps: 20,
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(DT)));
        app.init_asset::<WorldAsset>();
        app.init_asset::<Mesh>();
        app.init_asset::<StandardMaterial>();
        app.init_resource::<CarRes>();
        app.add_systems(Startup, configure_game_rapier);
        app.add_systems(Update, (aero_system, esp_system).chain());
        // The game keeps a resting prop asleep in the same place.
        app.add_systems(
            PostUpdate,
            hold_resting_props_system
                .after(PhysicsSet::SyncBackend)
                .before(PhysicsSet::StepSimulation),
        );
        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(500.0, 0.5, 500.0),
            Friction::coefficient(3.0),
            Restitution::coefficient(0.0),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));
        app
    }

    /// Spawns one prop into a world.
    fn spawn_prop(app: &mut App, kind: PropKind, position: Vec3, rotation: Quat) -> Entity {
        let plan = PropPlan {
            kind,
            position,
            rotation,
            chunk: chunk_of(position),
        };
        let entity = {
            let mut commands = app.world_mut().commands();
            spawn_street_prop(&mut commands, plan, plan.chunk, None)
        };
        app.world_mut().flush();
        entity
    }

    #[test]
    fn every_road_is_planned_the_same_way_every_time() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        for edge in 0..graph.edges.len() {
            let first = plan_edge_props(&graph, edge);
            let second = plan_edge_props(&graph, edge);
            assert_eq!(first, second, "road {edge} is not planned the same twice");
        }
        // A second graph with the same shape plans the same props.
        let twin = RoadGraph::grid(GRID, BLOCK);
        for edge in 0..graph.edges.len() {
            assert_eq!(
                plan_edge_props(&graph, edge),
                plan_edge_props(&twin, edge),
                "road {edge} depends on the graph instance"
            );
        }
    }

    #[test]
    fn construction_props_keep_the_driving_corridor_clear() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let mut checked = 0;
        for edge in 0..graph.edges.len() {
            let frame = road_frame(&graph, edge);
            for plan in plan_edge_props(&graph, edge) {
                if matches!(
                    plan.kind,
                    PropKind::TrashCanGreen | PropKind::RecycleBin
                ) {
                    continue;
                }
                checked += 1;
                let spec = prop_spec(plan.kind);
                let lateral = lateral_offset(&frame, plan.position).abs();
                assert!(
                    (ZONE_CENTRE_MIN..=ZONE_CENTRE_MAX).contains(&lateral),
                    "{:?} sits {lateral:.2} m from the road centre",
                    plan.kind
                );
                // The whole prop, not just its centre, stays out of the lane.
                let reach = lateral_reach(spec, plan.rotation, frame.right);
                assert!(
                    lateral - reach >= ZONE_INNER_LIMIT - 1e-3,
                    "{:?} reaches {lateral:.3} m from the road centre",
                    plan.kind
                );
            }
        }
        assert!(checked > 0, "no construction props were planned at all");
    }

    #[test]
    fn walls_line_the_road_and_the_taper_meets_the_traffic() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let mut sides = [0, 0];
        for zone in construction_zones(&graph) {
            let frame = road_frame(&graph, zone.edge);
            // Traffic keeps right: this is where it goes on the zone's side.
            let travel = frame.dir * zone.side;
            sides[usize::from(zone.side > 0.0)] += 1;
            let along = |plan: &PropPlan| (plan.position - zone.start).dot(travel);
            let plans = zone_prop_plans(&graph, &zone);
            for plan in &plans {
                let s = along(plan);
                assert!((-1e-2..=zone.length + 1e-2).contains(&s), "{s} m into the zone");
                let width = plan.rotation * Vec3::X;
                match plan.kind {
                    PropKind::BarrierWall => assert!(width.dot(travel).abs() > 0.99),
                    PropKind::BarrierFence => assert!(width.dot(frame.right).abs() > 0.99),
                    _ => {}
                }
            }
            // The first cone a driver meets is the one closest to the kerb.
            let mut cones: Vec<_> = plans
                .iter()
                .filter(|plan| plan.kind == PropKind::TrafficConeLarge)
                .collect();
            cones.sort_by(|a, b| along(a).total_cmp(&along(b)));
            let first = lateral_offset(&frame, cones[0].position).abs();
            let last = lateral_offset(&frame, cones[cones.len() - 1].position).abs();
            assert!(first > last + 0.5, "the cones open towards the traffic");
        }
        assert!(sides[0] > 0 && sides[1] > 0, "zones on one side only {sides:?}");
        // Every kind of prop is used somewhere in the city.
        for spec in PROP_SPECS {
            assert!(
                (0..graph.edges.len())
                    .flat_map(|edge| plan_edge_props(&graph, edge))
                    .any(|plan| plan.kind == spec.kind),
                "{:?} is never placed",
                spec.kind
            );
        }
    }

    #[test]
    fn trash_cans_keep_the_pedestrian_path_clear() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let mut checked = 0;
        for edge in 0..graph.edges.len() {
            let frame = road_frame(&graph, edge);
            for plan in plan_edge_props(&graph, edge) {
                let spec = prop_spec(plan.kind);
                if !matches!(
                    plan.kind,
                    PropKind::TrashCanGreen | PropKind::RecycleBin
                ) {
                    continue;
                }
                checked += 1;
                let lateral = lateral_offset(&frame, plan.position).abs();
                let reach = lateral_reach(spec, plan.rotation, frame.right);
                let inner = lateral - reach;
                let outer = lateral + reach;
                assert!(
                    inner >= SIDEWALK_CENTER + PEDESTRIAN_HALF_WIDTH + PEDESTRIAN_CLEARANCE - 1e-3,
                    "{:?} is only {inner:.3} m away from the pedestrian path",
                    plan.kind
                );
                // The bin stands on the sidewalk, not in the block behind it.
                assert!(
                    outer <= ROAD_HALF_WIDTH + SIDEWALK_WIDTH + 0.1,
                    "{:?} reaches {outer:.3} m and leaves the sidewalk",
                    plan.kind
                );
                // The bin faces the road.
                let forward = plan.rotation * Vec3::Z;
                let to_road =
                    (-frame.right * lateral_offset(&frame, plan.position).signum()).normalize();
                assert!(
                    forward.dot(to_road) > 0.9,
                    "{:?} does not face the road",
                    plan.kind
                );
            }
        }
        assert!(checked > 0, "no trash cans were planned at all");
    }

    #[test]
    fn about_one_road_in_seven_carries_a_construction_zone() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let zones = construction_zones(&graph);
        let ratio = zones.len() as f32 / graph.edges.len() as f32;
        assert!(
            (ratio - 1.0 / 7.0).abs() < 0.02,
            "{} of {} roads carry a zone",
            zones.len(),
            graph.edges.len()
        );
        assert!(zones.len() > 100, "only {} zones", zones.len());
    }

    #[test]
    fn zones_keep_clear_of_the_stop_lines_and_the_player_spawn() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let spawn = graph.player_spawn_transform().translation;
        for zone in construction_zones(&graph) {
            let frame = road_frame(&graph, zone.edge);
            let s0 = (zone.start - frame.a)
                .dot(frame.dir)
                .min((zone.end - frame.a).dot(frame.dir));
            assert!(
                s0 - STOP_LINE_OFFSET >= ZONE_STOP_CLEARANCE - 1e-3,
                "zone starts {s0:.1} m into the road"
            );
            assert!(
                BLOCK - (s0 + zone.length) - STOP_LINE_OFFSET >= ZONE_STOP_CLEARANCE - 1e-3,
                "zone ends too close to the next stop line"
            );
            assert!(
                zone.length >= ZONE_MIN_LENGTH - 1e-3 && zone.length <= ZONE_MAX_LENGTH + 1e-3,
                "zone length {} m",
                zone.length
            );
            assert!(
                horizontal_distance_to_segment(spawn, zone.start, zone.end)
                    >= ZONE_SPAWN_CLEARANCE,
                "zone is too close to the player spawn"
            );
        }
    }

    #[test]
    fn props_stay_inside_the_city_and_out_of_the_blocks() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let (min, max) = graph.bounds();
        for edge in 0..graph.edges.len() {
            let frame = road_frame(&graph, edge);
            for plan in plan_edge_props(&graph, edge) {
                let p = plan.position.xz();
                assert!(
                    p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y,
                    "prop is outside the city"
                );
                let lateral = lateral_offset(&frame, plan.position).abs();
                let spec = prop_spec(plan.kind);
                let reach = lateral_reach(spec, plan.rotation, frame.right);
                // The blocks start two metres behind the sidewalk.
                assert!(
                    lateral + reach <= ROAD_HALF_WIDTH + SIDEWALK_WIDTH + 0.1,
                    "prop reaches into the block"
                );
            }
        }
    }

    #[test]
    fn props_settle_and_fall_asleep_without_drifting() {
        let mut app = physics_app();
        for (index, kind) in [
            PropKind::TrafficConeLarge,
            PropKind::TrafficConeSmall,
            PropKind::DelineatorPost,
            PropKind::BarrierWall,
            PropKind::TrashCanGreen,
            PropKind::RecycleBin,
        ]
        .into_iter()
        .enumerate()
        {
            // Each prop gets its own spot so they cannot push each other.
            let prop = spawn_prop(
                &mut app,
                kind,
                Vec3::new(index as f32 * 4.0, 0.0, 0.0),
                Quat::IDENTITY,
            );
            let mut trail = String::new();
            let home = Vec3::new(index as f32 * 4.0, 0.0, 0.0);
            for i in 0..(10.0 / DT) as usize {
                app.update();
                if i % 60 == 0 {
                    let at = app.world().get::<Transform>(prop).unwrap().translation;
                    let tilt = prop_tilt_deg(app.world().get::<Transform>(prop).unwrap().rotation);
                    let asleep = app.world().get::<Sleeping>(prop).unwrap().sleeping;
                    trail.push_str(&format!(" [{at:?}/{tilt:.1}/{asleep}]"));
                }
            }
            let transform = *app.world().get::<Transform>(prop).unwrap();
            let moved = transform.translation.distance(home);
            println!("{kind:?} rested {moved:.4} m from its spot");
            assert!(
                moved < 0.01,
                "{kind:?} moved {moved:.4} m while resting:{trail}"
            );
            let tilt = prop_tilt_deg(transform.rotation);
            assert!(tilt < 1.0, "{kind:?} tilted {tilt:.2} deg while resting");
            let sleeping = app.world().get::<Sleeping>(prop).unwrap();
            assert!(sleeping.sleeping, "{kind:?} is still awake after 10 s");
        }
    }

    /// What happened during a collision between the sedan and a prop.
    struct Impact {
        prop_max_speed: f32,
        prop_max_tilt_deg: f32,
        prop_travel: f32,
        car_speed_before: f32,
        car_speed_after: f32,
        car_max_tilt_deg: f32,
        car_max_y: f32,
        car_trail: String,
    }

    /// What one drive of the sedan recorded.
    struct Drive {
        car_speeds: Vec<f32>,
        prop_speeds: Vec<f32>,
        prop_max_tilt_deg: f32,
        prop_travel: f32,
        prop_max_speed: f32,
        car_max_tilt_deg: f32,
        car_max_y: f32,
    }

    /// Drives the sedan at 50 km/h, with a prop in the road or without one.
    fn drive_car(prop: Option<(PropKind, Quat)>) -> Drive {
        let mut rig = Rig::new(CarSpec::default(), SEDAN_CAR_MASS);
        rig.translate(Vec3::new(0.0, 0.0, -30.0));
        rig.set_matching_velocity(Vec3::Z * FIFTY_KMH);
        let prop_entity = prop.map(|(kind, rotation)| {
            let entity = {
                let mut commands = rig.app.world_mut().commands();
                let plan = PropPlan {
                    kind,
                    position: Vec3::ZERO,
                    rotation,
                    chunk: IVec2::ZERO,
                };
                spawn_street_prop(&mut commands, plan, IVec2::ZERO, None)
            };
            rig.app.world_mut().flush();
            entity
        });
        let start = prop_entity
            .and_then(|entity| rig.app.world().get::<Transform>(entity))
            .map(|transform| transform.translation)
            .unwrap_or(Vec3::ZERO);
        let mut drive = Drive {
            car_speeds: Vec::new(),
            prop_speeds: Vec::new(),
            prop_max_tilt_deg: 0.0,
            prop_travel: 0.0,
            prop_max_speed: 0.0,
            car_max_tilt_deg: 0.0,
            car_max_y: f32::MIN,
        };
        for _ in 0..(4.0 / DT) as usize {
            rig.step();
            let car_transform = rig.transform();
            let car_velocity = rig.velocity();
            drive.car_speeds.push(
                Vec2::new(car_velocity.linear.x, car_velocity.linear.z).length(),
            );
            drive.car_max_tilt_deg = drive
                .car_max_tilt_deg
                .max(prop_tilt_deg(car_transform.rotation));
            drive.car_max_y = drive.car_max_y.max(car_transform.translation.y);
            if let Some(entity) = prop_entity {
                let transform = *rig.app.world().get::<Transform>(entity).unwrap();
                let velocity = *rig.app.world().get::<Velocity>(entity).unwrap();
                drive.prop_speeds.push(velocity.linear.length());
                drive.prop_max_speed = drive.prop_max_speed.max(velocity.linear.length());
                drive.prop_max_tilt_deg =
                    drive.prop_max_tilt_deg.max(prop_tilt_deg(transform.rotation));
                drive.prop_travel =
                    drive.prop_travel.max((transform.translation - start).length());
            }
        }
        drive
    }

    /// Drives the sedan at 50 km/h into a prop and measures the result. The
    /// speed loss is measured against a run without the prop, so the coasting
    /// of the car does not count as a loss.
    fn drive_into(kind: PropKind, rotation: Quat) -> Impact {
        let baseline = drive_car(None);
        let run = drive_car(Some((kind, rotation)));
        let hit = run
            .prop_speeds
            .iter()
            .position(|speed| *speed > 0.5)
            .unwrap_or(0);
        let window = (hit + 30).min(baseline.car_speeds.len());
        let before = run.car_speeds[hit.saturating_sub(1)];
        let drop = |speeds: &[f32]| {
            before - speeds[hit..window].iter().copied().fold(f32::INFINITY, f32::min)
        };
        let coast = drop(&baseline.car_speeds);
        let impact_drop = drop(&run.car_speeds);
        let mut trail = String::new();
        for (car, prop) in run.car_speeds.iter().zip(run.prop_speeds.iter()).step_by(6) {
            trail.push_str(&format!(" {car:.1}/{prop:.1}"));
        }
        Impact {
            prop_max_speed: run.prop_max_speed,
            prop_max_tilt_deg: run.prop_max_tilt_deg,
            prop_travel: run.prop_travel,
            car_speed_before: before,
            car_speed_after: before - (impact_drop - coast),
            car_max_tilt_deg: run.car_max_tilt_deg,
            car_max_y: run.car_max_y,
            car_trail: trail,
        }
    }

    #[test]
    fn a_sedan_at_fifty_kmh_tips_a_big_cone_over() {
        let impact = drive_into(PropKind::TrafficConeLarge, Quat::IDENTITY);
        println!(
            "cone: max speed {:.2} m/s, tilt {:.1} deg, travel {:.2} m",
            impact.prop_max_speed,
            impact.prop_max_tilt_deg,
            impact.prop_travel
        );
        println!(
            "sedan: {:.2} -> {:.2} m/s, tilt {:.1} deg, max y {:.2} m",
            impact.car_speed_before,
            impact.car_speed_after,
            impact.car_max_tilt_deg,
            impact.car_max_y
        );
        assert!(
            impact.prop_max_tilt_deg > 30.0 || impact.prop_travel > 5.0,
            "the cone neither tipped over nor slid away: tilt {:.1} deg, travel {:.2} m",
            impact.prop_max_tilt_deg,
            impact.prop_travel
        );
        assert!(
            impact.car_max_tilt_deg < 30.0,
            "the sedan flipped: {:.1} deg",
            impact.car_max_tilt_deg
        );
        let loss = (impact.car_speed_before - impact.car_speed_after) / impact.car_speed_before;
        assert!(
            loss < 0.10,
            "the sedan lost {:.1}% of its speed ({:.2} -> {:.2} m/s) cone tilt {:.1} travel {:.2}:{}",
            loss * 100.0,
            impact.car_speed_before,
            impact.car_speed_after,
            impact.prop_max_tilt_deg,
            impact.prop_travel,
            impact.car_trail
        );
    }

    #[test]
    fn a_sedan_hits_a_barrier_wall_without_jumping_or_flipping() {
        let impact = drive_into(PropKind::BarrierWall, Quat::from_rotation_y(std::f32::consts::PI));
        println!(
            "wall: max speed {:.2} m/s, tilt {:.1} deg, travel {:.2} m",
            impact.prop_max_speed,
            impact.prop_max_tilt_deg,
            impact.prop_travel
        );
        println!(
            "sedan: {:.2} -> {:.2} m/s, tilt {:.1} deg, max y {:.2} m",
            impact.car_speed_before,
            impact.car_speed_after,
            impact.car_max_tilt_deg,
            impact.car_max_y
        );
        assert!(
            impact.car_max_y < 1.2,
            "the sedan jumped up to y = {:.2} m",
            impact.car_max_y
        );
        assert!(
            impact.car_max_tilt_deg < 30.0,
            "the sedan tilted {:.1} deg",
            impact.car_max_tilt_deg
        );
    }

    /// Spawns a walking player with the same collider and controller as the
    /// game's on-foot character.
    fn spawn_walker(app: &mut App, position: Vec3) -> Entity {
        app.world_mut()
            .spawn((
                Name::new("walker"),
                Transform::from_translation(position),
                RigidBody::KinematicPositionBased,
                Collider::capsule_y(CHARACTER_HALF_HEIGHT, CHARACTER_RADIUS),
                CollisionGroups::new(STATIC_GROUP, Group::ALL),
                KinematicCharacterController {
                    filter_groups: Some(CollisionGroups::new(
                        Group::ALL,
                        STATIC_GROUP | CAR_TRAINING_GROUP,
                    )),
                    ..default()
                },
            ))
            .id()
    }

    #[test]
    fn walking_and_running_into_props_does_not_launch_them() {
        for (label, speed) in [("walk", 4.0), ("run", 8.0)] {
            let mut app = physics_app();
            let mut props = Vec::new();
            for (i, kind) in [
                PropKind::TrafficConeSmall,
                PropKind::TrafficConeLarge,
                PropKind::TrashCanGreen,
            ]
            .into_iter()
            .enumerate()
            {
                let position = Vec3::new(0.0, 0.0, 2.0 + i as f32 * 1.5);
                props.push(spawn_prop(&mut app, kind, position, Quat::IDENTITY));
            }
            let walker = spawn_walker(&mut app, Vec3::new(0.0, CHARACTER_CENTER_HEIGHT, 0.0));
            let mut max_speed = 0.0f32;
            let mut per_prop = [0.0f32; 3];
            for _ in 0..(3.0 / DT) as usize {
                {
                    let world = app.world_mut();
                    let mut controller =
                        world.get_mut::<KinematicCharacterController>(walker).unwrap();
                    controller.translation = Some(Vec3::new(0.0, 0.0, speed * DT));
                }
                app.update();
                for (index, &prop) in props.iter().enumerate() {
                    if let Some(velocity) = app.world().get::<Velocity>(prop) {
                        let speed = velocity.linear.length();
                        max_speed = max_speed.max(speed);
                        per_prop[index] = per_prop[index].max(speed);
                    }
                }
            }
            println!(
                "{label}: small cone {:.2} m/s, big cone {:.2} m/s, trash can {:.2} m/s",
                per_prop[0],
                per_prop[1],
                per_prop[2]
            );
            assert!(
                max_speed < 8.0,
                "the {label} player launched a prop at {max_speed:.2} m/s"
            );
        }
    }

    /// Set while the test wants the F key pressed.
    #[derive(Resource, Default)]
    struct PressF(bool);

    /// Presses F in the frame the flag asks for it.
    fn press_f_system(mut press: ResMut<PressF>, mut keys: ResMut<ButtonInput<KeyCode>>) {
        if press.0 {
            keys.press(KeyCode::KeyF);
            press.0 = false;
        } else {
            keys.release(KeyCode::KeyF);
        }
    }


    /// Worst values seen while the driver steps out of the car or back in.
    #[derive(Default)]
    struct Worst {
        car_speed: f32,
        car_y: f32,
        prop_speed: f32,
    }

    impl Worst {
        fn sample(&mut self, app: &App, car: Entity, cone: Entity) {
            if let Some(velocity) = app.world().get::<Velocity>(car) {
                self.car_speed = self.car_speed.max(velocity.linear.length());
            }
            if let Some(transform) = app.world().get::<Transform>(car) {
                self.car_y = self.car_y.max(transform.translation.y);
            }
            if let Some(velocity) = app.world().get::<Velocity>(cone) {
                self.prop_speed = self.prop_speed.max(velocity.linear.length());
            }
        }
    }

    #[test]
    fn leaving_and_re_entering_the_car_does_not_launch_anything() {
        let mut app = physics_app();
        app.init_resource::<PressF>();
        app.add_message::<crate::HijackRequest>();
        app.add_systems(Update, press_f_system.before(esp_system));
        app.add_systems(Update, crate::player::enter_exit_car_system.after(press_f_system));
        // A sedan at the origin and a cone right where the driver steps out.
        let car = {
            let mut commands = app.world_mut().commands();
            spawn_car_with_spec(
                &mut commands,
                None,
                &Handle::<WorldAsset>::default(),
                true,
                Transform::from_xyz(0.0, 0.47, 0.0),
                CarSpec::default(),
                SEDAN_CAR_MASS,
            )
        };
        app.world_mut().flush();
        let cone = spawn_prop(&mut app, PropKind::TrafficConeLarge, Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY);

        let mut worst = Worst::default();

        // Step out of the car.
        app.world_mut().resource_mut::<PressF>().0 = true;
        for frame in 0..60 {
            app.update();
            worst.sample(&app, car, cone);
            if frame < 4 {
                let feet = app
                    .world_mut()
                    .query_filtered::<Entity, With<FootCharacter>>()
                    .iter(app.world())
                    .count();
                println!(
                    "frame {frame}: feet={feet} player={} parked={} f_pressed={}",
                    app.world().get::<Player>(car).is_some(),
                    app.world().get::<crate::player::ParkedCar>(car).is_some(),
                    app.world().resource::<ButtonInput<KeyCode>>().just_pressed(KeyCode::KeyF),
                );
            }
        }
        let character = app
            .world_mut()
            .query_filtered::<Entity, With<FootCharacter>>()
            .iter(app.world())
            .next();
        assert!(character.is_some(), "the driver did not step out");
        assert!(
            worst.car_speed < 5.0,
            "the parked car jumped at {:.2} m/s",
            worst.car_speed
        );
        assert!(
            worst.car_y < 1.0,
            "the parked car jumped up to y = {:.2} m",
            worst.car_y
        );
        println!(
            "stepping out: car {:.2} m/s, car y {:.2} m, cone {:.2} m/s",
            worst.car_speed,
            worst.car_y,
            worst.prop_speed
        );
        assert!(
            worst.prop_speed < 8.0,
            "stepping out launched the cone at {:.2} m/s",
            worst.prop_speed
        );

        // And back in again.
        let mut worst = Worst::default();
        app.world_mut().resource_mut::<PressF>().0 = true;
        for _ in 0..60 {
            app.update();
            worst.sample(&app, car, cone);
        }
        assert!(
            worst.car_speed < 5.0,
            "the car jumped at {:.2} m/s when the driver got back in",
            worst.car_speed
        );
        assert!(
            worst.car_y < 1.0,
            "the car jumped up to y = {:.2} m when the driver got back in",
            worst.car_y
        );
        assert!(
            worst.prop_speed < 8.0,
            "getting back in launched the cone at {:.2} m/s",
            worst.prop_speed
        );
    }

    #[test]
    fn props_appear_and_disappear_with_their_chunk_without_an_asset_server() {
        let mut app = App::new();
        app.add_plugins((
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
            StreetPropsPlugin,
        ));
        app.insert_resource(RoadGraph::grid(GRID, BLOCK));
        app.init_resource::<ActiveChunks>();
        app.add_message::<ChunkLoaded>();
        app.add_message::<ChunkUnloaded>();
        app.add_systems(Update, chunk_streaming_system);
        // A player in the chunk around the origin.
        let player = app
            .world_mut()
            .spawn((
                Transform::from_xyz(1.0, 0.5, 1.0),
                Player,
            ))
            .id();
        // The streaming budget loads two chunks per frame.
        for _ in 0..6 {
            app.update();
        }
        let count = app
            .world_mut()
            .query_filtered::<Entity, With<StreetProp>>()
            .iter(app.world())
            .count();
        assert!(count > 0, "no props were spawned in the loaded chunk");
        // Drive the player far away: the chunk unloads and takes the props with it.
        app.world_mut()
            .entity_mut(player)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(5000.0, 0.5, 5000.0);
        for _ in 0..6 {
            app.update();
        }
        let count = app
            .world_mut()
            .query_filtered::<Entity, With<StreetProp>>()
            .iter(app.world())
            .count();
        assert_eq!(count, 0, "props stayed after their chunk unloaded");
    }
}
