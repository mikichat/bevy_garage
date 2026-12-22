// 오픈월드 인도를 걷고 횡단보도에서 신호를 지켜 건너는 NPC 보행자 시스템
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy_garage_car::{Car, Player};
use bevy_rapier3d::prelude::Velocity;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::npc_models::{attach_person_model, NpcModelAssets};
use crate::{
    chunk_of, ActiveChunks, NpcCar, NpcPedPose, NpcPopulationCaps, Pedestrian, RoadAxis, RoadGraph,
    SignalClockOffset, VehicleKind, CROSSWALK_WIDTH, PED_CROSS_SPEED, PED_LOOKS, ROAD_HALF_WIDTH,
    SIDEWALK_CENTER,
};

/// Pedestrians targeted per active chunk.
const PEDS_PER_CHUNK: usize = 12;
/// Upper bound on simultaneously live pedestrians near one player.
pub(crate) const MAX_PEDS: usize = 300;
/// Sidewalk walking speed range (m/s); every pedestrian picks its own value.
const WALK_SPEED_MIN: f32 = 1.1;
const WALK_SPEED_MAX: f32 = 1.6;
/// Maximum lateral sidewalk offset (metres) so pedestrians do not walk single file.
const JITTER_MAX: f32 = 1.0;
/// Pedestrians never spawn within this horizontal distance of the player.
const PLAYER_SPAWN_CLEARANCE: f32 = 25.0;
/// Spawn budget per frame so loading chunks does not hitch.
const SPAWN_PER_FRAME: usize = 4;
const SPAWN_TRIES_PER_FRAME: usize = 16;
/// Deterministic seeds for spawning and random walk choices.
const SPAWN_SEED: u64 = 0x5eed_7a11_ed00_0001;
const WALK_SEED: u64 = 0x5eed_7a11_ed00_0002;
/// Feet height: sidewalk top surface and asphalt top surface.
const SIDEWALK_TOP: f32 = 0.15;
const ASPHALT_TOP: f32 = 0.01;
/// Extra clearance beyond the car's half length and the painted crosswalk half
/// width, within which an NPC car keeps a pedestrian from starting to cross.
const CROSSWALK_CAR_CLEARANCE: f32 = 0.5;
/// Distance covered by one full two-step walk cycle (metres).
pub(crate) const STRIDE_LENGTH: f32 = 1.4;
/// Maximum leg swing angle (radians).
pub(crate) const LEG_SWING: f32 = 0.45;
/// Height of the lowest body point above the ground while lying flat (metres). Half the
/// width of the person GLB (about 0.31 m). Capsule visuals float about 0.1 m higher while
/// lying. The same value is used on the server, so every client agrees.
pub const PED_LYING_LIFT: f32 = 0.32;

/// Minimum horizontal speed (m/s) of a player-driven car that knocks a pedestrian down.
const KNOCK_SPEED_THRESHOLD: f32 = 1.5;
/// Seconds the pedestrian takes to tip over sideways after being hit.
const KNOCK_FALL_TIME: f32 = 0.4;
/// Seconds the pedestrian stays lying on the ground before getting back up.
const KNOCK_LIE_TIME: f32 = 4.0;
/// Seconds the pedestrian takes to stand back up.
const KNOCK_RISE_TIME: f32 = 0.4;
/// Knock-back displacement per m/s of car speed (metres).
const KNOCK_PUSH_PER_SPEED: f32 = 0.35;
/// Upper limit on knock-back displacement (metres) so the pedestrian only slides a short way.
const KNOCK_PUSH_MAX: f32 = 3.0;
/// Footprint length/width (metres) of a player car without `VehicleKind` (base sedan 4.6 x 1.8).
const DEFAULT_CAR_LENGTH: f32 = 4.6;
const DEFAULT_CAR_WIDTH: f32 = 1.8;
/// Extra slack (metres) on the broad-phase distance filter around a car rectangle.
const KNOCK_FILTER_PAD: f32 = 0.05;

// Humanoid dimensions (metres). The root transform sits at the feet.
const TORSO_RADIUS: f32 = 0.22;
const TORSO_LENGTH: f32 = 0.44;
const TORSO_CENTER_Y: f32 = 1.18;
const HEAD_RADIUS: f32 = 0.135;
const HEAD_CENTER_Y: f32 = 1.61;
const LEG_RADIUS: f32 = 0.10;
const LEG_LENGTH: f32 = 0.56;
/// Hip to leg capsule centre.
const LEG_CENTER_OFFSET: f32 = LEG_LENGTH * 0.5 + LEG_RADIUS;
const HIP_Y: f32 = 0.80;
pub(crate) const HIP_X: f32 = 0.12;

const SHIRT_COLORS: [&str; 8] = [
    "c0392b", "2e86de", "27ae60", "f39c12", "8e44ad", "16a085", "d35400", "ecf0f1",
];
const PANTS_COLOR: &str = "2c3e50";
const SKIN_COLOR: &str = "e8b98a";

/// What kind of walkway a corner-graph link is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PedLinkKind {
    /// Sidewalk along a road or around a grid-border corner; lateral jitter allowed.
    Sidewalk,
    /// Zebra crosswalk across the road arm leaving node; signal controlled.
    Crossing { node: usize, road_axis: RoadAxis },
}

/// One undirected link of the pedestrian corner graph.
#[derive(Clone, Copy, Debug)]
pub struct PedLink {
    pub a: usize,
    pub b: usize,
    pub kind: PedLinkKind,
    /// Horizontal length in metres.
    pub length: f32,
}

/// Walk graph of sidewalk corners, sidewalk links and zebra crossings.
/// Built once from the RoadGraph and shared as a resource.
#[derive(Resource, Clone, Debug)]
pub struct CornerGraph {
    /// Corner positions, 4 per intersection (y = 0). Index: CornerGraph::corner_index.
    pub corners: Vec<Vec3>,
    pub links: Vec<PedLink>,
    /// Indices of the links incident to each corner.
    pub corner_links: Vec<Vec<usize>>,
}

impl CornerGraph {
    /// Corner index at node on the (sx, sz) side, both in {-1, +1}.
    pub fn corner_index(node: usize, sx: i8, sz: i8) -> usize {
        node * 4 + usize::from(sx > 0) + (usize::from(sz > 0) << 1)
    }

    /// Builds the full corner graph from the road graph. Pure and deterministic.
    pub fn build(graph: &RoadGraph) -> Self {
        let node_count = graph.nodes.len();
        let mut corners = Vec::with_capacity(node_count * 4);
        for &p in &graph.nodes {
            for sz in [-1i8, 1] {
                for sx in [-1i8, 1] {
                    corners.push(
                        p + Vec3::new(sx as f32 * SIDEWALK_CENTER, 0., sz as f32 * SIDEWALK_CENTER),
                    );
                }
            }
        }

        let mut links: Vec<PedLink> = Vec::new();
        let mut add = |a: usize, b: usize, kind: PedLinkKind| {
            let length = corners[a].distance(corners[b]);
            links.push(PedLink { a, b, kind, length });
        };

        // Arm directions per node: 0 = +X, 1 = -X, 2 = +Z, 3 = -Z.
        let mut arms = vec![[false; 4]; node_count];
        for e in &graph.edges {
            let d = graph.nodes[e.b] - graph.nodes[e.a];
            match e.axis {
                RoadAxis::X => {
                    let s: i8 = if d.x > 0. { 1 } else { -1 };
                    let dir = if s > 0 { 0 } else { 1 };
                    arms[e.a][dir] = true;
                    arms[e.b][dir ^ 1] = true;
                    // Sidewalks on both sides of the road, between facing corners.
                    for sz in [-1i8, 1] {
                        let ca = Self::corner_index(e.a, s, sz);
                        let cb = Self::corner_index(e.b, -s, sz);
                        add(ca, cb, PedLinkKind::Sidewalk);
                    }
                }
                RoadAxis::Z => {
                    let s: i8 = if d.z > 0. { 1 } else { -1 };
                    let dir = if s > 0 { 2 } else { 3 };
                    arms[e.a][dir] = true;
                    arms[e.b][dir ^ 1] = true;
                    for sx in [-1i8, 1] {
                        let ca = Self::corner_index(e.a, sx, s);
                        let cb = Self::corner_index(e.b, sx, -s);
                        add(ca, cb, PedLinkKind::Sidewalk);
                    }
                }
            }
        }

        // Corner rings: one link per side of each intersection. A side with a road
        // arm is a crossing over that arm; a side without an arm on the grid border
        // is a plain sidewalk link.
        let sides: [(i8, i8, i8, i8, usize, RoadAxis); 4] = [
            (1, -1, 1, 1, 0, RoadAxis::X),
            (-1, -1, -1, 1, 1, RoadAxis::X),
            (-1, 1, 1, 1, 2, RoadAxis::Z),
            (-1, -1, 1, -1, 3, RoadAxis::Z),
        ];
        for (node, node_arms) in arms.iter().enumerate() {
            for (sx0, sz0, sx1, sz1, arm, axis) in sides {
                let a = Self::corner_index(node, sx0, sz0);
                let b = Self::corner_index(node, sx1, sz1);
                let kind = if node_arms[arm] {
                    PedLinkKind::Crossing {
                        node,
                        road_axis: axis,
                    }
                } else {
                    PedLinkKind::Sidewalk
                };
                add(a, b, kind);
            }
        }

        let mut corner_links = vec![Vec::new(); corners.len()];
        for (i, link) in links.iter().enumerate() {
            corner_links[link.a].push(i);
            corner_links[link.b].push(i);
        }
        Self {
            corners,
            links,
            corner_links,
        }
    }

    /// The other end of link seen from corner.
    pub fn other_end(&self, link: usize, corner: usize) -> usize {
        let l = &self.links[link];
        if l.a == corner {
            l.b
        } else {
            l.a
        }
    }

    /// Crossing details for a crossing link, None for a sidewalk link.
    pub fn crossing_of(&self, link: usize) -> Option<(usize, RoadAxis)> {
        match self.links[link].kind {
            PedLinkKind::Crossing { node, road_axis } => Some((node, road_axis)),
            PedLinkKind::Sidewalk => None,
        }
    }

    /// Random next link at corner, avoiding an immediate U-turn on current
    /// unless current is the only option (dead end). Allocation-free.
    pub fn choose_next_link(&self, current: usize, corner: usize, rng: &mut impl RngExt) -> usize {
        let incident = &self.corner_links[corner];
        let choices = incident.iter().filter(|&&l| l != current).count();
        if choices == 0 {
            return current;
        }
        let mut pick = rng.random_range(0..choices);
        for &l in incident {
            if l == current {
                continue;
            }
            if pick == 0 {
                return l;
            }
            pick -= 1;
        }
        current
    }
}

/// Per-pedestrian kinematic state on the corner graph.
#[derive(Component, Clone, Debug)]
pub struct PedWalker {
    /// Current link index in the CornerGraph.
    pub link: usize,
    /// True when travelling from link.a to link.b.
    pub forward: bool,
    /// Metres walked along the current link from its start corner.
    pub progress: f32,
    /// Sidewalk cruising speed, m/s.
    pub speed: f32,
    /// Constant lateral offset factor in -1..=1 applied on sidewalk links.
    pub jitter: f32,
    /// Walk cycle phase, radians.
    pub phase: f32,
    /// Current leg swing angle, radians.
    pub swing: f32,
    /// Next link chosen at the approaching corner, kept while waiting.
    pub next: Option<usize>,
    /// True while stopped at a corner waiting for a crossing signal.
    pub waiting: bool,
}

/// Ground position (feet) and horizontal facing direction of a walker.
#[derive(Clone, Copy, Debug)]
pub struct PedPose {
    pub position: Vec3,
    pub forward: Vec3,
}

/// Child leg entities of a pedestrian root, animated by pedestrian_walk_system.
#[derive(Component, Clone, Copy, Debug)]
pub struct PedLegs {
    pub left: Entity,
    pub right: Entity,
}

#[derive(Component, Debug)]
pub struct PedLeg;

/// Shirt index of a locally spawned pedestrian (0..PED_LOOKS).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PedLook(pub u8);

/// Knock-down state of a pedestrian hit by a moving player-driven car. While this
/// component is present the pedestrian ignores further hits, stops following the
/// walk graph and is posed by the fall, lie and rise phases.
#[derive(Component, Clone, Debug)]
pub struct PedKnockdown {
    /// Seconds elapsed since the hit.
    pub elapsed: f32,
    /// Feet position at the moment of the hit.
    hit_position: Vec3,
    /// Horizontal travel direction of the hitting car.
    push_dir: Vec3,
    /// Total knock-back distance, proportional to the car speed and capped.
    push_distance: f32,
    /// +1 to fall onto the pedestrian's local +X side, -1 for -X.
    fall_side: f32,
    /// Upright (yaw-only) root rotation at the moment of the hit.
    upright_rotation: Quat,
    /// Root position where the rise starts (lying push end) and ends (walkway).
    rise_from: Vec3,
    rise_to: Vec3,
    /// Upright root rotation at the end of the rise.
    rise_rotation_to: Quat,
    /// True once the rise has been initialised.
    rising: bool,
}

/// Shared meshes and materials for pedestrians, built lazily on first spawn.
#[derive(Resource, Clone)]
pub struct PedestrianAssets {
    torso_mesh: Handle<Mesh>,
    head_mesh: Handle<Mesh>,
    leg_mesh: Handle<Mesh>,
    shirt_materials: Vec<Handle<StandardMaterial>>,
    pants_material: Handle<StandardMaterial>,
    skin_material: Handle<StandardMaterial>,
    /// Real person scenes once loaded. `None` keeps the capsule humanoid.
    pub(crate) real: Option<NpcModelAssets>,
}

impl PedestrianAssets {
    /// Shirt material for a pedestrian look (index wraps into the palette).
    pub(crate) fn shirt(&self, look: u8) -> &Handle<StandardMaterial> {
        &self.shirt_materials[look as usize % self.shirt_materials.len()]
    }

    fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let torso_mesh = meshes.add(Capsule3d::new(TORSO_RADIUS, TORSO_LENGTH));
        let head_mesh = meshes.add(Sphere::new(HEAD_RADIUS));
        let leg_mesh = meshes.add(Capsule3d::new(LEG_RADIUS, LEG_LENGTH));
        let shirt_materials = SHIRT_COLORS
            .iter()
            .map(|hex| {
                materials.add(StandardMaterial {
                    base_color: Srgba::hex(hex).unwrap().into(),
                    perceptual_roughness: 0.8,
                    ..default()
                })
            })
            .collect();
        let pants_material = materials.add(StandardMaterial {
            base_color: Srgba::hex(PANTS_COLOR).unwrap().into(),
            perceptual_roughness: 0.85,
            ..default()
        });
        let skin_material = materials.add(StandardMaterial {
            base_color: Srgba::hex(SKIN_COLOR).unwrap().into(),
            perceptual_roughness: 0.75,
            ..default()
        });
        Self {
            torso_mesh,
            head_mesh,
            leg_mesh,
            shirt_materials,
            pants_material,
            skin_material,
            real: None,
        }
    }
}

/// Builds the shared pedestrian visuals once at startup so clients in Remote
/// mode have the resource even though the local spawner never runs.
pub fn pedestrian_assets_start_system(
    mut commands: Commands,
    assets: Option<Res<PedestrianAssets>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if assets.is_none() {
        commands.insert_resource(PedestrianAssets::build(&mut meshes, &mut materials));
    }
}

fn yaw_rotation(forward: Vec3) -> Quat {
    Quat::from_rotation_y(forward.x.atan2(forward.z))
}

pub(crate) fn set_leg_transform(transform: &mut Transform, x: f32, swing: f32) {
    let rot = Quat::from_rotation_x(swing);
    transform.rotation = rot;
    transform.translation =
        Vec3::new(x, HIP_Y, 0.0) + rot * Vec3::new(0.0, -LEG_CENTER_OFFSET, 0.0);
    transform.scale = Vec3::ONE;
}

/// True when a car of `kind` at `car_pos` occupies the crosswalk area of crossing
/// link `link`: the painted crosswalk expanded along the road arm by the car's half
/// length plus `CROSSWALK_CAR_CLEARANCE`, and across the road by its half width.
/// False for sidewalk links.
pub fn car_in_crosswalk_kind(
    cg: &CornerGraph,
    link: usize,
    car_pos: Vec3,
    kind: VehicleKind,
) -> bool {
    let PedLinkKind::Crossing { road_axis, .. } = cg.links[link].kind else {
        return false;
    };
    let dims = kind.dims();
    let center = link_midpoint(cg, link);
    let (along, lateral) = match road_axis {
        RoadAxis::X => ((car_pos.x - center.x).abs(), (car_pos.z - center.z).abs()),
        RoadAxis::Z => ((car_pos.z - center.z).abs(), (car_pos.x - center.x).abs()),
    };
    along <= CROSSWALK_WIDTH * 0.5 + dims.half_length() + CROSSWALK_CAR_CLEARANCE
        && lateral <= ROAD_HALF_WIDTH + dims.width * 0.5
}

/// True when a sedan-sized car at `car_pos` is inside the crosswalk area of
/// crossing link `link`.
pub fn car_in_crosswalk(cg: &CornerGraph, link: usize, car_pos: Vec3) -> bool {
    car_in_crosswalk_kind(cg, link, car_pos, VehicleKind::Sedan)
}

/// Ground pose of a walker from its current link, direction and progress.
pub fn walker_pose(cg: &CornerGraph, walker: &PedWalker) -> PedPose {
    let link = &cg.links[walker.link];
    let (start_corner, end_corner) = if walker.forward {
        (link.a, link.b)
    } else {
        (link.b, link.a)
    };
    let start = cg.corners[start_corner];
    let end = cg.corners[end_corner];
    let len = link.length.max(1e-4);
    let frac = (walker.progress / len).clamp(0.0, 1.0);
    let dir = (end - start) / len;
    let mut pos = start + (end - start) * frac;
    match link.kind {
        PedLinkKind::Sidewalk => {
            if frac > 0.0 && frac < 1.0 {
                // Smooth lateral drift that vanishes at both corners.
                let perp = Vec3::new(-dir.z, 0.0, dir.x);
                pos += perp * (walker.jitter * JITTER_MAX * (PI * frac).sin());
            }
            pos.y = SIDEWALK_TOP;
        }
        PedLinkKind::Crossing { road_axis, .. } => {
            // Midpoint of the two corners lies on the crossed road centerline.
            let road_center = match road_axis {
                RoadAxis::X => (start.z + end.z) * 0.5,
                RoadAxis::Z => (start.x + end.x) * 0.5,
            };
            let off_center = match road_axis {
                RoadAxis::X => (pos.z - road_center).abs(),
                RoadAxis::Z => (pos.x - road_center).abs(),
            };
            pos.y = if off_center < ROAD_HALF_WIDTH {
                ASPHALT_TOP
            } else {
                SIDEWALK_TOP
            };
        }
    }
    // While waiting at the corner, face the direction of the crossing about to start.
    let mut forward = dir;
    if walker.waiting && frac >= 1.0 - 1e-5 {
        if let Some(next) = walker.next {
            let next_link = &cg.links[next];
            let (next_start, next_end) = if next_link.a == end_corner {
                (next_link.a, next_link.b)
            } else {
                (next_link.b, next_link.a)
            };
            if let Some(next_dir) = (cg.corners[next_end] - cg.corners[next_start]).try_normalize()
            {
                forward = next_dir;
            }
        }
    }
    PedPose {
        position: pos,
        forward,
    }
}

/// Pure step function: advances one walker by dt seconds at world time now,
/// choosing the next link at corners with rng_choice, waiting at a corner until
/// roads.crossing_allowed(node, road_axis, now) allows the start and no car is in
/// the crosswalk (crossing_blocked), then crossing at PED_CROSS_SPEED without
/// stopping once started.
pub fn advance_walker(
    cg: &CornerGraph,
    roads: &RoadGraph,
    walker: &mut PedWalker,
    dt: f32,
    now: f32,
    mut crossing_blocked: impl FnMut(usize) -> bool,
    rng_choice: &mut impl RngExt,
) -> PedPose {
    let mut left = dt.max(0.0);
    if left > 0.0 {
        for _ in 0..3 {
            let link_len = cg.links[walker.link].length.max(1e-4);
            if walker.progress >= link_len - 1e-4 {
                walker.progress = link_len;
                let link = &cg.links[walker.link];
                let end_corner = if walker.forward { link.b } else { link.a };
                let next = match walker.next {
                    Some(next) => next,
                    None => {
                        let picked = cg.choose_next_link(walker.link, end_corner, rng_choice);
                        walker.next = Some(picked);
                        picked
                    }
                };
                if let Some((node, axis)) = cg.crossing_of(next) {
                    if !roads.crossing_allowed(node, axis, now) || crossing_blocked(next) {
                        walker.waiting = true;
                        break;
                    }
                }
                walker.waiting = false;
                let next_link = &cg.links[next];
                walker.link = next;
                walker.next = None;
                walker.forward = next_link.a == end_corner;
                walker.progress = 0.0;
            }
            let link_len = cg.links[walker.link].length.max(1e-4);
            let speed = match cg.links[walker.link].kind {
                PedLinkKind::Sidewalk => walker.speed,
                PedLinkKind::Crossing { .. } => PED_CROSS_SPEED,
            };
            let advance = speed * left;
            if walker.progress + advance < link_len - 1e-4 {
                walker.progress += advance;
                break;
            }
            left = (walker.progress + advance - link_len) / speed.max(1e-3);
            walker.progress = link_len;
            if left <= 1e-6 {
                break;
            }
        }
    }
    walker_pose(cg, walker)
}

/// Spawns pedestrians on sidewalk links of active chunks up to the per-chunk
/// target and despawns pedestrians whose current chunk is no longer active.
#[allow(clippy::too_many_arguments)]
pub fn pedestrian_spawn_system(
    mut commands: Commands,
    roads: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    peds: Query<(Entity, &Transform), With<Pedestrian>>,
    player: Query<&Transform, (With<Player>, Without<Pedestrian>)>,
    corner_graph: Option<Res<CornerGraph>>,
    assets: Option<Res<PedestrianAssets>>,
    caps: Option<Res<NpcPopulationCaps>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cache: Local<Option<SpawnCache>>,
    mut rng: Local<Option<StdRng>>,
) {
    let caps = caps.as_deref().copied().unwrap_or_default();
    let graph_owned: CornerGraph;
    let cg: &CornerGraph = match &corner_graph {
        Some(existing) => existing,
        None => {
            graph_owned = CornerGraph::build(&roads);
            commands.insert_resource(graph_owned.clone());
            &graph_owned
        }
    };
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(SPAWN_SEED));

    let mut alive = 0usize;
    for (entity, transform) in &peds {
        if !active.0.contains(&chunk_of(transform.translation)) {
            commands.entity(entity).despawn();
            continue;
        }
        alive += 1;
    }
    let target = (active.0.len() * PEDS_PER_CHUNK).min(caps.peds);
    if alive >= target {
        return;
    }

    let chunks_changed = cache.as_ref().is_none_or(|c| c.chunks != active.0);
    if chunks_changed {
        let sidewalk_links: Vec<usize> = (0..cg.links.len())
            .filter(|&i| cg.links[i].kind == PedLinkKind::Sidewalk)
            .filter(|&i| active.0.contains(&chunk_of(link_midpoint(cg, i))))
            .collect();
        *cache = Some(SpawnCache {
            chunks: active.0.clone(),
            sidewalk_links,
        });
    }
    let Some(cache) = cache.as_ref() else {
        return;
    };
    if cache.sidewalk_links.is_empty() {
        return;
    }

    let player_positions: Vec<Vec3> = player.iter().map(|tf| tf.translation).collect();

    let assets_owned: PedestrianAssets;
    let assets: &PedestrianAssets = match &assets {
        Some(existing) => existing,
        None => {
            assets_owned = PedestrianAssets::build(&mut meshes, &mut materials);
            commands.insert_resource(assets_owned.clone());
            &assets_owned
        }
    };

    let mut spawned = 0usize;
    for _ in 0..SPAWN_TRIES_PER_FRAME {
        if alive >= target || spawned >= SPAWN_PER_FRAME {
            break;
        }
        let link = cache.sidewalk_links[rng.random_range(0..cache.sidewalk_links.len())];
        let len = cg.links[link].length;
        let progress: f32 = rng.random_range(0.5..(len - 0.5).max(0.6));
        let forward = rng.random_range(0u8..2) == 0;
        let speed: f32 = rng.random_range(WALK_SPEED_MIN..=WALK_SPEED_MAX);
        let jitter: f32 = rng.random_range(-1.0..=1.0);
        let phase: f32 = rng.random_range(0.0..TAU);
        let proto = PedWalker {
            link,
            forward,
            progress,
            speed,
            jitter,
            phase,
            swing: 0.0,
            next: None,
            waiting: false,
        };
        let pose = walker_pose(cg, &proto);
        if !active.0.contains(&chunk_of(pose.position)) {
            continue;
        }
        if player_positions.iter().any(|pp| {
            let dx = pose.position.x - pp.x;
            let dz = pose.position.z - pp.z;
            dx * dx + dz * dz < PLAYER_SPAWN_CLEARANCE * PLAYER_SPAWN_CLEARANCE
        }) {
            continue;
        }
        let look = rng.random_range(0..assets.shirt_materials.len()) as u8;
        spawn_pedestrian(&mut commands, assets, look, proto, pose);
        alive += 1;
        spawned += 1;
    }
}

pub struct SpawnCache {
    chunks: HashSet<IVec2>,
    sidewalk_links: Vec<usize>,
}

fn link_midpoint(cg: &CornerGraph, link: usize) -> Vec3 {
    let l = &cg.links[link];
    (cg.corners[l.a] + cg.corners[l.b]) * 0.5
}

/// Builds the humanoid root and shared children (torso, head with nose, two
/// swinging legs). Returns the root and the leg handles; the caller inserts
/// its walker or puppet state.
fn spawn_pedestrian_visual(
    commands: &mut Commands,
    assets: &PedestrianAssets,
    look: u8,
    position: Vec3,
    rotation: Quat,
    swing: f32,
) -> (Entity, Option<PedLegs>) {
    let root = commands
        .spawn((
            Name::new("npc-pedestrian"),
            Pedestrian,
            Transform::from_translation(position).with_rotation(rotation),
            Visibility::Inherited,
        ))
        .id();
    if let Some(real) = &assets.real {
        attach_person_model(commands, root, real, look);
        return (root, None);
    }
    commands.spawn((
        Mesh3d(assets.torso_mesh.clone()),
        MeshMaterial3d(assets.shirt(look).clone()),
        Transform::from_xyz(0.0, TORSO_CENTER_Y, 0.0),
        Visibility::Inherited,
        NotShadowCaster,
        ChildOf(root),
    ));
    commands.spawn((
        Mesh3d(assets.head_mesh.clone()),
        MeshMaterial3d(assets.skin_material.clone()),
        Transform::from_xyz(0.0, HEAD_CENTER_Y, 0.0),
        Visibility::Inherited,
        NotShadowCaster,
        ChildOf(root),
    ));
    // Small nose on +Z so the walking direction reads from the front.
    commands.spawn((
        Mesh3d(assets.head_mesh.clone()),
        MeshMaterial3d(assets.skin_material.clone()),
        Transform::from_xyz(0.0, HEAD_CENTER_Y - 0.01, HEAD_RADIUS * 0.95)
            .with_scale(Vec3::splat(0.28)),
        Visibility::Inherited,
        NotShadowCaster,
        ChildOf(root),
    ));
    let mut left_tf = Transform::IDENTITY;
    set_leg_transform(&mut left_tf, HIP_X, swing);
    let left = commands
        .spawn((
            Mesh3d(assets.leg_mesh.clone()),
            MeshMaterial3d(assets.pants_material.clone()),
            left_tf,
            Visibility::Inherited,
            NotShadowCaster,
            PedLeg,
            ChildOf(root),
        ))
        .id();
    let mut right_tf = Transform::IDENTITY;
    set_leg_transform(&mut right_tf, -HIP_X, -swing);
    let right = commands
        .spawn((
            Mesh3d(assets.leg_mesh.clone()),
            MeshMaterial3d(assets.pants_material.clone()),
            right_tf,
            Visibility::Inherited,
            NotShadowCaster,
            PedLeg,
            ChildOf(root),
        ))
        .id();
    (root, Some(PedLegs { left, right }))
}

/// Builds one humanoid root (capsule torso, sphere head with a nose marker for
/// facing, two swinging capsule legs) sharing the cached assets. No colliders.
fn spawn_pedestrian(
    commands: &mut Commands,
    assets: &PedestrianAssets,
    look: u8,
    walker: PedWalker,
    pose: PedPose,
) {
    let (root, legs) = spawn_pedestrian_visual(
        commands,
        assets,
        look,
        pose.position,
        yaw_rotation(pose.forward),
        walker.swing,
    );
    let mut root = commands.entity(root);
    root.insert((walker, PedLook(look)));
    if let Some(legs) = legs {
        root.insert(legs);
    }
}

/// Spawns the visual body of a remote pedestrian puppet with no walker state.
pub(crate) fn spawn_ped_puppet_entity(
    commands: &mut Commands,
    assets: &PedestrianAssets,
    pose: NpcPedPose,
) -> Entity {
    let roll = pose.roll.clamp(-1.0, 1.0);
    let rotation = Quat::from_rotation_y(pose.yaw) * Quat::from_rotation_z(-roll * FRAC_PI_2);
    let swing = pose.swing.clamp(-1.0, 1.0) * LEG_SWING;
    let (root, legs) = spawn_pedestrian_visual(
        commands,
        assets,
        pose.look.min(PED_LOOKS - 1),
        pose.position,
        rotation,
        swing,
    );
    let mut root_commands = commands.entity(root);
    root_commands.insert(pose);
    if let Some(legs) = legs {
        root_commands.insert(legs);
    }
    root
}

/// Broad-phase footprint and knock-back values of one moving player-driven car.
struct PlayerCarFootprint {
    position: Vec3,
    forward: Vec3,
    right: Vec3,
    half_length: f32,
    half_width: f32,
    /// Squared radius of the rectangle's bounding circle plus a small pad.
    filter_radius_sq: f32,
    push_dir: Vec3,
    push_distance: f32,
}

impl PedKnockdown {
    fn new(transform: &Transform, footprint: &PlayerCarFootprint, lateral: f32) -> Self {
        Self {
            elapsed: 0.0,
            hit_position: transform.translation,
            push_dir: footprint.push_dir,
            push_distance: footprint.push_distance,
            fall_side: if lateral >= 0.0 { 1.0 } else { -1.0 },
            upright_rotation: transform.rotation,
            rise_from: Vec3::ZERO,
            rise_to: Vec3::ZERO,
            rise_rotation_to: transform.rotation,
            rising: false,
        }
    }
}

fn flat_xz(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Horizontal forward and right axes of a car rotation. Pitch and roll are
/// projected away so the footprint stays a flat rotated rectangle.
fn horizontal_car_axes(transform: &Transform) -> (Vec3, Vec3) {
    let forward = flat_xz(transform.rotation * Vec3::Z)
        .try_normalize()
        .unwrap_or(Vec3::Z);
    let right = flat_xz(transform.rotation * Vec3::X)
        .try_normalize()
        .unwrap_or_else(|| forward.cross(Vec3::Y).normalize_or_zero());
    let right = (right - forward * right.dot(forward))
        .try_normalize()
        .unwrap_or_else(|| forward.cross(Vec3::Y).normalize_or_zero());
    (forward, right)
}

/// First moving car rectangle containing the foot point `ped_pos`, with the
/// pedestrian's lateral coordinate in that rectangle. A squared-distance broad
/// phase rejects pedestrians far from the car before any rectangle work.
fn player_car_overlapping(
    footprints: &[PlayerCarFootprint],
    ped_pos: Vec3,
) -> Option<(&PlayerCarFootprint, f32)> {
    for footprint in footprints {
        let dx = ped_pos.x - footprint.position.x;
        let dz = ped_pos.z - footprint.position.z;
        if dx * dx + dz * dz > footprint.filter_radius_sq {
            continue;
        }
        let offset = Vec3::new(dx, 0.0, dz);
        let along = offset.dot(footprint.forward);
        let lateral = offset.dot(footprint.right);
        if along.abs() <= footprint.half_length && lateral.abs() <= footprint.half_width {
            return Some((footprint, lateral));
        }
    }
    None
}

/// Advances one knocked-down pedestrian through fall, lie and rise. Returns true
/// on the frame the pedestrian is upright again and the component can be removed.
fn advance_knockdown(
    walker: &mut PedWalker,
    down: &mut PedKnockdown,
    transform: &mut Transform,
    cg: &CornerGraph,
    dt: f32,
) -> bool {
    down.elapsed += dt;
    let fall_end = KNOCK_FALL_TIME;
    let lie_end = fall_end + KNOCK_LIE_TIME;
    let rise_end = lie_end + KNOCK_RISE_TIME;
    let lying_rotation = down.upright_rotation * Quat::from_rotation_z(-down.fall_side * FRAC_PI_2);
    // Ground point where the pedestrian lies. The root rises by PED_LYING_LIFT * sin(tilt)
    // so the lowest body point touches the ground at every angle of the fall and rise.
    let pushed = down.hit_position + down.push_dir * down.push_distance;

    if down.elapsed < fall_end {
        let t = smoothstep(down.elapsed / KNOCK_FALL_TIME);
        let ground = down.hit_position.lerp(pushed, t);
        transform.translation = ground + Vec3::Y * PED_LYING_LIFT * (t * FRAC_PI_2).sin();
        transform.rotation = down.upright_rotation.slerp(lying_rotation, t);
        return false;
    }
    if down.elapsed < lie_end {
        transform.translation = pushed + Vec3::Y * PED_LYING_LIFT;
        transform.rotation = lying_rotation;
        return false;
    }
    if !down.rising {
        down.rising = true;
        down.rise_from = pushed;
        // While getting up, slide back onto the walkway and re-anchor the walker
        // there so the next walking frame continues without a teleport. A walker
        // waiting at a corner keeps its end-of-link progress and stays waiting.
        let link = &cg.links[walker.link];
        if !walker.waiting {
            let (start_corner, end_corner) = if walker.forward {
                (link.a, link.b)
            } else {
                (link.b, link.a)
            };
            let a = cg.corners[start_corner];
            let b = cg.corners[end_corner];
            let ab = flat_xz(b - a);
            let t = (flat_xz(pushed - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            walker.progress = t * link.length;
        }
        let pose = walker_pose(cg, walker);
        down.rise_to = pose.position;
        down.rise_rotation_to = yaw_rotation(pose.forward);
    }
    let t = smoothstep(((down.elapsed - lie_end) / KNOCK_RISE_TIME).clamp(0.0, 1.0));
    let ground = down.rise_from.lerp(down.rise_to, t);
    transform.translation = ground + Vec3::Y * PED_LYING_LIFT * ((1.0 - t) * FRAC_PI_2).sin();
    transform.rotation = lying_rotation.slerp(down.rise_rotation_to, t);
    down.elapsed >= rise_end
}

/// Walks pedestrians along the corner graph, obeys crossing signals, and swings
/// their legs. Uses the same Res<Time> base as traffic_drive_system. Also knocks
/// down pedestrians caught inside a moving player-driven car's rotated footprint.
/// Pedestrians advanced by the walking system.
type PedestrianWalkPedsQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut PedWalker,
        Option<&'static PedLegs>,
        &'static mut Transform,
        Option<&'static mut PedKnockdown>,
    ),
    (With<Pedestrian>, Without<NpcCar>),
>;
/// Leg transforms swung by the walking system.
type PedestrianLegsQuery<'w, 's> =
    Query<'w, 's, &'static mut Transform, (With<PedLeg>, Without<Pedestrian>, Without<NpcCar>)>;
/// NPC cars that can knock down pedestrians.
type PedestrianCarsQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Transform, Option<&'static VehicleKind>),
    (With<NpcCar>, Without<Pedestrian>, Without<PedLeg>),
>;
/// Player-driven cars that can knock down pedestrians.
type PedestrianPlayerCarsQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Transform,
        Option<&'static Velocity>,
        Option<&'static VehicleKind>,
    ),
    (
        With<Car>,
        With<Player>,
        Without<Pedestrian>,
        Without<NpcCar>,
        Without<PedLeg>,
    ),
>;

#[allow(clippy::too_many_arguments)]
pub fn pedestrian_walk_system(
    mut commands: Commands,
    time: Res<Time>,
    clock: Res<SignalClockOffset>,
    roads: Res<RoadGraph>,
    corner_graph: Option<Res<CornerGraph>>,
    mut peds: PedestrianWalkPedsQuery,
    mut legs: PedestrianLegsQuery,
    cars: PedestrianCarsQuery,
    player_cars: PedestrianPlayerCarsQuery,
    mut rng: Local<Option<StdRng>>,
) {
    // Same real-time clock as the signals: no dt clamp, so slow frames move
    // pedestrians as far as the signal clock advanced.
    let dt = time.delta_secs();
    if dt <= 0.0 || peds.is_empty() {
        return;
    }
    let Some(cg) = corner_graph else {
        return;
    };
    let now = clock.signal_time(time.elapsed_secs_f64());
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(WALK_SEED));

    // Only moving player-driven cars (including hijacked ones) can hit anyone.
    // The footprint is rebuilt once per frame; pedestrians are filtered by
    // squared distance before the rotated rectangle test.
    let mut footprints: Vec<PlayerCarFootprint> = Vec::new();
    for (car_transform, velocity, kind) in &player_cars {
        let Some(velocity) = velocity else {
            continue;
        };
        let horizontal = flat_xz(velocity.linear);
        let speed = horizontal.length();
        if speed < KNOCK_SPEED_THRESHOLD {
            continue;
        }
        let (length, width) = match kind {
            Some(kind) => {
                let dims = kind.dims();
                (dims.length, dims.width)
            }
            None => (DEFAULT_CAR_LENGTH, DEFAULT_CAR_WIDTH),
        };
        let half_length = length * 0.5;
        let half_width = width * 0.5;
        let (forward, right) = horizontal_car_axes(car_transform);
        footprints.push(PlayerCarFootprint {
            position: car_transform.translation,
            forward,
            right,
            half_length,
            half_width,
            filter_radius_sq: half_length * half_length
                + half_width * half_width
                + KNOCK_FILTER_PAD,
            push_dir: horizontal / speed,
            push_distance: (speed * KNOCK_PUSH_PER_SPEED).min(KNOCK_PUSH_MAX),
        });
    }

    for (entity, mut walker, ped_legs, mut transform, knockdown) in &mut peds {
        if let Some(mut down) = knockdown {
            if advance_knockdown(&mut walker, &mut down, &mut transform, &cg, dt) {
                commands.entity(entity).remove::<PedKnockdown>();
            }
            continue;
        }
        let previous = transform.translation;
        let pose = advance_walker(
            &cg,
            &roads,
            &mut walker,
            dt,
            now,
            |link| {
                cars.iter().any(|(car, kind)| {
                    car_in_crosswalk_kind(
                        &cg,
                        link,
                        car.translation,
                        kind.copied().unwrap_or(VehicleKind::Sedan),
                    )
                })
            },
            &mut *rng,
        );
        let waiting = walker.waiting;
        let moved = Vec2::new(pose.position.x - previous.x, pose.position.z - previous.z).length();
        let rotation = yaw_rotation(pose.forward);
        if transform.translation != pose.position || transform.rotation != rotation {
            transform.translation = pose.position;
            transform.rotation = rotation;
        }
        let animate_legs = if waiting {
            // Settle the legs to rest once, then leave the transforms alone.
            if walker.swing != 0.0 {
                walker.swing += (0.0 - walker.swing) * (dt * 10.0).min(1.0);
                if walker.swing.abs() < 1e-3 {
                    walker.swing = 0.0;
                }
                true
            } else {
                false
            }
        } else {
            if moved > 1e-6 {
                walker.phase = (walker.phase + moved * TAU / STRIDE_LENGTH).rem_euclid(TAU);
                walker.swing = walker.phase.sin() * LEG_SWING;
            } else {
                walker.swing += (0.0 - walker.swing) * (dt * 10.0).min(1.0);
                if walker.swing.abs() < 1e-3 {
                    walker.swing = 0.0;
                }
            }
            true
        };
        if let (true, Some(ped_legs)) = (animate_legs, ped_legs) {
            if let Ok(mut leg) = legs.get_mut(ped_legs.left) {
                set_leg_transform(&mut leg, HIP_X, walker.swing);
            }
            if let Ok(mut leg) = legs.get_mut(ped_legs.right) {
                set_leg_transform(&mut leg, -HIP_X, -walker.swing);
            }
        }

        if footprints.is_empty() {
            continue;
        }
        if let Some((footprint, lateral)) =
            player_car_overlapping(&footprints, transform.translation)
        {
            walker.swing = 0.0;
            if let Some(ped_legs) = ped_legs {
                if let Ok(mut leg) = legs.get_mut(ped_legs.left) {
                    set_leg_transform(&mut leg, HIP_X, 0.0);
                }
                if let Ok(mut leg) = legs.get_mut(ped_legs.right) {
                    set_leg_transform(&mut leg, -HIP_X, 0.0);
                }
            }
            commands
                .entity(entity)
                .insert(PedKnockdown::new(&transform, footprint, lateral));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BLOCK, PED_CROSS_TIME, SIGNAL_CYCLE};

    fn test_graph() -> (RoadGraph, CornerGraph) {
        let roads = RoadGraph::grid(3, BLOCK);
        let cg = CornerGraph::build(&roads);
        (roads, cg)
    }

    fn test_walker(link: usize, forward: bool, progress: f32) -> PedWalker {
        PedWalker {
            link,
            forward,
            progress,
            speed: 1.3,
            jitter: 0.0,
            phase: 0.0,
            swing: 0.0,
            next: None,
            waiting: false,
        }
    }

    /// Nearest road centerline distance on the grid (distance to any road
    /// centerline segment between two intersections).
    fn road_centerline_distance(roads: &RoadGraph, p: Vec3) -> f32 {
        let mut best = f32::INFINITY;
        for e in &roads.edges {
            let a = roads.nodes[e.a].xz();
            let b = roads.nodes[e.b].xz();
            let q = p.xz();
            let ab = b - a;
            let t = ((q - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
            best = best.min(q.distance(a + ab * t));
        }
        best
    }

    #[test]
    fn corner_graph_shape_matches_roads() {
        let n = 3usize;
        let (roads, cg) = test_graph();
        assert_eq!(cg.corners.len(), 4 * n * n);

        for node in 0..roads.nodes.len() {
            let p = roads.nodes[node];
            for sx in [-1i8, 1] {
                for sz in [-1i8, 1] {
                    let c = cg.corners[CornerGraph::corner_index(node, sx, sz)];
                    let expected =
                        p + Vec3::new(sx as f32 * SIDEWALK_CENTER, 0., sz as f32 * SIDEWALK_CENTER);
                    assert!((c - expected).length() < 1e-4);
                }
            }
            // One crossing per road arm at each intersection.
            let node_crossings = cg
                .links
                .iter()
                .filter(|l| matches!(l.kind, PedLinkKind::Crossing { node: m, .. } if m == node))
                .count();
            assert_eq!(node_crossings, roads.node_edges[node].len());
        }

        let crossings = cg
            .links
            .iter()
            .filter(|l| matches!(l.kind, PedLinkKind::Crossing { .. }))
            .count();
        let plain_sidewalk = cg
            .links
            .iter()
            .filter(|l| l.kind == PedLinkKind::Sidewalk)
            .count();
        assert_eq!(crossings, 2 * roads.edges.len(), "crossing count = arms");
        // Grid-border corners without a road arm get plain sidewalk ring links.
        let border_links = 4 * n;
        assert_eq!(
            plain_sidewalk,
            2 * roads.edges.len() + border_links,
            "road sidewalk links + border links"
        );
        assert_eq!(cg.links.len(), 4 * n * n + 2 * roads.edges.len());

        for (i, link) in cg.links.iter().enumerate() {
            assert!(link.length > 0.0);
            assert!(link.a != link.b);
            assert!(cg.corner_links[link.a].contains(&i));
            assert!(cg.corner_links[link.b].contains(&i));
        }
        for (corner, incident) in cg.corner_links.iter().enumerate() {
            assert!(incident.len() >= 2, "corner {corner} is connected");
            for &link in incident {
                let l = &cg.links[link];
                assert!(l.a == corner || l.b == corner);
            }
        }
    }

    #[test]
    fn crossing_waits_until_allowed_then_starts_and_keeps_going() {
        let (roads, cg) = test_graph();
        // Center node of the 3x3 grid has crossings on both axes.
        let node = 4usize;
        let crossing = cg
            .links
            .iter()
            .position(|l| matches!(l.kind, PedLinkKind::Crossing { node: n, .. } if n == node))
            .expect("interior node has crossings");
        let (cross_node, axis) = cg.crossing_of(crossing).unwrap();
        let corner = cg.links[crossing].a;
        let approach = *cg.corner_links[corner]
            .iter()
            .find(|&&l| l != crossing)
            .unwrap();
        let forward = cg.links[approach].b == corner;
        let len = cg.links[approach].length;

        let mut blocked_t = None;
        let mut allowed_t = None;
        let mut t = 0.0_f32;
        while t < SIGNAL_CYCLE * 2.0 {
            if roads.crossing_allowed(cross_node, axis, t) {
                if allowed_t.is_none() {
                    allowed_t = Some(t);
                }
            } else if blocked_t.is_none() {
                blocked_t = Some(t);
            }
            t += 0.05;
        }
        let blocked_t = blocked_t.unwrap();
        let allowed_t = allowed_t.unwrap();

        let mut rng = StdRng::seed_from_u64(1234);
        let mut walker = test_walker(approach, forward, len);
        walker.next = Some(crossing);
        walker.jitter = 0.8;
        let corner_pos = cg.corners[corner];
        let cross_other = cg.other_end(crossing, corner);
        let crossing_dir = (cg.corners[cross_other] - corner_pos).normalize();
        let dt = 1.0 / 60.0;

        // Not allowed: stand at the corner, facing the crossing direction, no progress.
        for _ in 0..30 {
            let pose = advance_walker(&cg, &roads, &mut walker, dt, blocked_t, |_| false, &mut rng);
            assert!(walker.waiting);
            assert_eq!(walker.link, approach);
            assert_eq!(walker.next, Some(crossing));
            let flat = Vec2::new(
                pose.position.x - corner_pos.x,
                pose.position.z - corner_pos.z,
            );
            assert!(flat.length() < 1e-4);
            assert!((pose.position.y - SIDEWALK_TOP).abs() < 1e-4);
            assert!(
                pose.forward.dot(crossing_dir) > 0.999,
                "waiting walker faces the crossing"
            );
        }

        // Allowed: enters the crossing link and advances at PED_CROSS_SPEED.
        let pose = advance_walker(&cg, &roads, &mut walker, dt, allowed_t, |_| false, &mut rng);
        assert!(!walker.waiting);
        assert_eq!(walker.link, crossing);
        assert_eq!(walker.next, None);
        let expected = PED_CROSS_SPEED * dt;
        let step = Vec2::new(
            pose.position.x - corner_pos.x,
            pose.position.z - corner_pos.z,
        );
        assert!((step.length() - expected).abs() < 1e-4);
        assert!(
            step.normalize()
                .dot(Vec2::new(pose.forward.x, pose.forward.z))
                > 0.999
        );

        // Once on the crosswalk, a red signal does not stop the walker.
        let before = walker.progress;
        let pose = advance_walker(&cg, &roads, &mut walker, dt, blocked_t, |_| false, &mut rng);
        assert_eq!(walker.link, crossing);
        assert!(!walker.waiting);
        assert!((walker.progress - before - PED_CROSS_SPEED * dt).abs() < 1e-4);
        assert!(pose.forward.length() > 0.99);

        // Finishes the crossing at constant crossing speed.
        let crossing_len = cg.links[crossing].length;
        let mut steps = 0;
        while walker.link == crossing && steps < 2000 {
            let before = walker.progress;
            advance_walker(&cg, &roads, &mut walker, dt, blocked_t, |_| false, &mut rng);
            if walker.link == crossing {
                assert!((walker.progress - before - PED_CROSS_SPEED * dt).abs() < 1e-4);
            } else {
                assert!((crossing_len - before) <= PED_CROSS_SPEED * dt + 1e-3);
            }
            steps += 1;
        }
        assert_ne!(walker.link, crossing, "crossing completes");
    }

    #[test]
    fn car_in_crosswalk_geometry_and_blocked_start() {
        let (roads, cg) = test_graph();
        let node = 4usize;
        let node_crossings: Vec<usize> = cg
            .links
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                matches!(l.kind, PedLinkKind::Crossing { node: n, .. } if n == node).then_some(i)
            })
            .collect();
        assert_eq!(node_crossings.len(), 4);
        let sedan = VehicleKind::Sedan;
        let sedan_dims = sedan.dims();
        let along_limit =
            CROSSWALK_WIDTH * 0.5 + sedan_dims.half_length() + CROSSWALK_CAR_CLEARANCE;
        let across_limit = ROAD_HALF_WIDTH + sedan_dims.width * 0.5;
        let bus = VehicleKind::Bus;
        let bus_dims = bus.dims();
        let bus_along_limit =
            CROSSWALK_WIDTH * 0.5 + bus_dims.half_length() + CROSSWALK_CAR_CLEARANCE;
        let bus_across_limit = ROAD_HALF_WIDTH + bus_dims.width * 0.5;
        let mut saw_x = false;
        let mut saw_z = false;
        for &crossing in &node_crossings {
            let (_, axis) = cg.crossing_of(crossing).unwrap();
            let center = link_midpoint(&cg, crossing);
            let (arm, across) = match axis {
                RoadAxis::X => {
                    saw_x = true;
                    (Vec3::X, Vec3::Z)
                }
                RoadAxis::Z => {
                    saw_z = true;
                    (Vec3::Z, Vec3::X)
                }
            };
            assert!(car_in_crosswalk(&cg, crossing, center));
            assert!(car_in_crosswalk(
                &cg,
                crossing,
                center + arm * (along_limit - 0.1)
            ));
            assert!(car_in_crosswalk(
                &cg,
                crossing,
                center - arm * (along_limit - 0.1)
            ));
            assert!(!car_in_crosswalk(
                &cg,
                crossing,
                center + arm * (along_limit + 0.1)
            ));
            assert!(car_in_crosswalk(
                &cg,
                crossing,
                center + across * (across_limit - 0.1)
            ));
            assert!(!car_in_crosswalk(
                &cg,
                crossing,
                center + across * (across_limit + 0.1)
            ));
            // A bus reaches farther: a point clear of a sedan still counts for the bus.
            let bus_reach = along_limit + 0.5;
            assert!(!car_in_crosswalk(&cg, crossing, center + arm * bus_reach));
            assert!(car_in_crosswalk_kind(
                &cg,
                crossing,
                center + arm * bus_reach,
                bus
            ));
            assert!(car_in_crosswalk_kind(
                &cg,
                crossing,
                center + arm * (bus_along_limit - 0.1),
                bus
            ));
            assert!(!car_in_crosswalk_kind(
                &cg,
                crossing,
                center + arm * (bus_along_limit + 0.1),
                bus
            ));
            assert!(car_in_crosswalk_kind(
                &cg,
                crossing,
                center + across * (bus_across_limit - 0.1),
                bus
            ));
            assert!(!car_in_crosswalk_kind(
                &cg,
                crossing,
                center + across * (bus_across_limit + 0.1),
                bus
            ));
            // A bus stopped just behind the stop line leaves the crosswalk free.
            let stop_along = crate::STOP_LINE_OFFSET - SIDEWALK_CENTER
                + CROSSWALK_WIDTH * 0.5
                + 0.5
                + bus_dims.half_length();
            assert!(!car_in_crosswalk_kind(
                &cg,
                crossing,
                center + arm * stop_along,
                bus
            ));
        }
        assert!(saw_x && saw_z);
        let sidewalk = cg
            .links
            .iter()
            .position(|l| l.kind == PedLinkKind::Sidewalk)
            .unwrap();
        assert!(!car_in_crosswalk(
            &cg,
            sidewalk,
            cg.corners[cg.links[sidewalk].a]
        ));

        // Allowed signal but a car in the crosswalk keeps the walker waiting.
        let crossing = node_crossings[0];
        let (cross_node, axis) = cg.crossing_of(crossing).unwrap();
        let corner = cg.links[crossing].a;
        let approach = *cg.corner_links[corner]
            .iter()
            .find(|&&l| l != crossing)
            .unwrap();
        let forward = cg.links[approach].b == corner;
        let len = cg.links[approach].length;
        let allowed_t = (0..((SIGNAL_CYCLE * 2.0) / 0.05) as usize)
            .map(|i| i as f32 * 0.05)
            .find(|&t| roads.crossing_allowed(cross_node, axis, t))
            .unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut walker = test_walker(approach, forward, len);
        walker.next = Some(crossing);
        let corner_pos = cg.corners[corner];
        let dt = 1.0 / 60.0;
        for _ in 0..10 {
            let pose = advance_walker(
                &cg,
                &roads,
                &mut walker,
                dt,
                allowed_t,
                |l| l == crossing,
                &mut rng,
            );
            assert!(walker.waiting, "car in crosswalk blocks the start");
            assert_eq!(walker.link, approach);
            assert_eq!(walker.next, Some(crossing));
            let flat = Vec2::new(
                pose.position.x - corner_pos.x,
                pose.position.z - corner_pos.z,
            );
            assert!(flat.length() < 1e-4);
        }
        let pose = advance_walker(&cg, &roads, &mut walker, dt, allowed_t, |_| false, &mut rng);
        assert!(!walker.waiting, "starts once the crosswalk is clear");
        assert_eq!(walker.link, crossing);
        assert!(walker.progress > 0.0);
        let flat = Vec2::new(
            pose.position.x - corner_pos.x,
            pose.position.z - corner_pos.z,
        );
        assert!((flat.length() - PED_CROSS_SPEED * dt).abs() < 1e-4);
    }

    #[test]
    fn walk_system_large_dt_finishes_crossing_within_ped_cross_time() {
        use bevy::app::App;
        use std::time::Duration;

        let (roads, cg) = test_graph();
        let node = 4usize;
        let crossing = cg
            .links
            .iter()
            .position(|l| matches!(l.kind, PedLinkKind::Crossing { node: n, .. } if n == node))
            .expect("interior node has crossings");
        let (cross_node, axis) = cg.crossing_of(crossing).unwrap();
        let corner = cg.links[crossing].a;
        let approach = *cg.corner_links[corner]
            .iter()
            .find(|&&l| l != crossing)
            .unwrap();
        let forward = cg.links[approach].b == corner;
        let len = cg.links[approach].length;
        let crossing_len = cg.links[crossing].length;
        assert!((crossing_len / PED_CROSS_SPEED - PED_CROSS_TIME).abs() < 1e-4);

        // Large frame steps: a quarter of the whole crossing time per frame (4 fps).
        let dt = PED_CROSS_TIME / 4.0;
        let t_start = (1..((SIGNAL_CYCLE * 4.0) / 0.05) as usize)
            .map(|i| i as f32 * 0.05)
            .find(|&t| t >= dt && roads.crossing_allowed(cross_node, axis, t))
            .expect("a legal start time exists");

        let mut app = App::new();
        app.insert_resource(roads)
            .insert_resource(cg)
            .insert_resource(Time::<()>::default());
        let left = app.world_mut().spawn((PedLeg, Transform::default())).id();
        let right = app.world_mut().spawn((PedLeg, Transform::default())).id();
        let walker = PedWalker {
            link: approach,
            forward,
            progress: len,
            speed: 1.3,
            jitter: 0.0,
            phase: 0.0,
            swing: 0.0,
            next: Some(crossing),
            waiting: false,
        };
        app.world_mut().spawn((
            Pedestrian,
            Transform::default(),
            walker,
            PedLegs { left, right },
        ));
        app.init_resource::<SignalClockOffset>();
        app.add_systems(Update, pedestrian_walk_system);
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_to(Duration::from_secs_f32(t_start - dt));

        let step = Duration::from_secs_f32(dt);
        let mut crossing_elapsed = 0.0f32;
        let mut finished = false;
        for frame in 0..8 {
            app.world_mut().resource_mut::<Time<()>>().advance_by(step);
            app.update();
            let (link, progress, waiting) = {
                let world = app.world_mut();
                let mut q = world.query_filtered::<&PedWalker, With<Pedestrian>>();
                let w = q.iter(world).next().expect("one pedestrian");
                (w.link, w.progress, w.waiting)
            };
            if frame == 0 {
                assert_eq!(link, crossing, "starts crossing at the allowed time");
                assert!(!waiting);
            }
            crossing_elapsed += dt;
            if link != crossing || progress >= crossing_len - 1e-4 {
                finished = true;
                break;
            }
        }
        assert!(finished, "crossing must finish in real time");
        assert!(
            crossing_elapsed <= PED_CROSS_TIME + 1e-3,
            "crossing took {crossing_elapsed}s > PED_CROSS_TIME {PED_CROSS_TIME}s"
        );
    }

    #[test]
    fn walkers_stay_on_sidewalks_and_crosswalks() {
        let (roads, cg) = test_graph();
        let mut rng = StdRng::seed_from_u64(99);
        let sidewalk_links: Vec<usize> = (0..cg.links.len())
            .filter(|&i| cg.links[i].kind == PedLinkKind::Sidewalk)
            .collect();
        let mut walkers: Vec<PedWalker> = (0..24)
            .map(|i| {
                let link = sidewalk_links[i % sidewalk_links.len()];
                let mut w = test_walker(link, i % 2 == 0, 1.0);
                w.speed = 1.1 + 0.02 * i as f32;
                w.jitter = ((i as f32 * 0.37).fract() * 2.0) - 1.0;
                w
            })
            .collect();
        let dt = 1.0 / 30.0;
        let mut t = 0.0_f32;
        let mut crossings_started = 0usize;

        for _ in 0..4000 {
            t += dt;
            for walker in &mut walkers {
                let prev_link = walker.link;
                let pose = advance_walker(&cg, &roads, walker, dt, t, |_| false, &mut rng);
                assert!((pose.forward.length() - 1.0).abs() < 1e-4);
                assert!(pose.forward.y.abs() < 1e-5);
                if walker.link != prev_link {
                    // Random walk never takes an immediate U-turn on this grid.
                    assert_ne!(walker.link, prev_link);
                }
                let link = &cg.links[walker.link];
                match link.kind {
                    PedLinkKind::Sidewalk => {
                        let d = road_centerline_distance(&roads, pose.position);
                        assert!(
                            d >= ROAD_HALF_WIDTH,
                            "sidewalk walker stepped onto the road: d={d} pos={:?}",
                            pose.position
                        );
                        assert!((pose.position.y - SIDEWALK_TOP).abs() < 1e-4);
                    }
                    PedLinkKind::Crossing { node, road_axis } => {
                        if prev_link != walker.link {
                            crossings_started += 1;
                        }
                        let p = roads.nodes[node];
                        match road_axis {
                            RoadAxis::X => {
                                // Stripe centered SIDEWALK_CENTER along X, spanning the road in Z.
                                assert!(
                                    ((pose.position.x - p.x).abs() - SIDEWALK_CENTER).abs()
                                        <= CROSSWALK_WIDTH * 0.5 + 1e-4
                                );
                                assert!((pose.position.z - p.z).abs() <= SIDEWALK_CENTER + 1e-4);
                            }
                            RoadAxis::Z => {
                                assert!(
                                    ((pose.position.z - p.z).abs() - SIDEWALK_CENTER).abs()
                                        <= CROSSWALK_WIDTH * 0.5 + 1e-4
                                );
                                assert!((pose.position.x - p.x).abs() <= SIDEWALK_CENTER + 1e-4);
                            }
                        }
                        let on_road =
                            road_centerline_distance(&roads, pose.position) < ROAD_HALF_WIDTH;
                        let expected_y = if on_road { ASPHALT_TOP } else { SIDEWALK_TOP };
                        assert!((pose.position.y - expected_y).abs() < 1e-4);
                    }
                }
            }
        }
        assert!(crossings_started > 0, "pedestrians should use crosswalks");
    }

    #[test]
    fn spawn_walk_despawn_systems_headless() {
        use bevy::app::App;
        use std::time::Duration;

        let mut app = App::new();
        let mut chunks = HashSet::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                chunks.insert(IVec2::new(cx, cz));
            }
        }
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(RoadGraph::grid(crate::GRID, BLOCK))
            .insert_resource(Time::<()>::default())
            .insert_resource(ActiveChunks(chunks));
        app.world_mut().spawn((Player, Transform::default()));
        app.add_systems(Update, pedestrian_spawn_system);

        let dt = Duration::from_secs_f32(1.0 / 60.0);
        for _ in 0..200 {
            app.world_mut().resource_mut::<Time<()>>().advance_by(dt);
            app.update();
        }
        let world = app.world_mut();
        let mut q = world.query_filtered::<(Entity, &Transform), With<Pedestrian>>();
        let spawned: Vec<(Entity, Vec3)> = q.iter(world).map(|(e, t)| (e, t.translation)).collect();
        assert_eq!(spawned.len(), MAX_PEDS, "25 chunks x 12 = 300 cap");
        for (_, pos) in &spawned {
            let d = Vec2::new(pos.x, pos.z).length();
            assert!(
                d >= PLAYER_SPAWN_CLEARANCE - 1e-3,
                "spawn too close to player: {d}"
            );
            assert!(pos.y >= ASPHALT_TOP - 1e-4);
            let c = chunk_of(*pos);
            assert!(((-2..=2).contains(&c.x)) && ((-2..=2).contains(&c.y)));
        }

        // Walk for a while: pedestrians move and swing their legs.
        app.init_resource::<SignalClockOffset>();
        app.add_systems(
            Update,
            pedestrian_walk_system.after(pedestrian_spawn_system),
        );
        for _ in 0..120 {
            app.world_mut().resource_mut::<Time<()>>().advance_by(dt);
            app.update();
        }
        let world = app.world_mut();
        let mut q = world.query_filtered::<(Entity, &Transform), With<Pedestrian>>();
        let after: Vec<(Entity, Vec3)> = q.iter(world).map(|(e, t)| (e, t.translation)).collect();
        assert!(after.len() >= MAX_PEDS - 8, "cap holds: {}", after.len());
        let moved = after
            .iter()
            .filter(|(e, p)| {
                spawned
                    .iter()
                    .any(|(e0, p0)| e0 == e && p0.distance(*p) > 0.1)
            })
            .count();
        assert!(moved > after.len() / 2, "walkers should move: {moved}");
        let mut legs = world.query_filtered::<&Transform, With<PedLeg>>();
        let swinging = legs
            .iter(world)
            .filter(|t| t.rotation.x.abs() > 1e-3)
            .count();
        assert!(swinging > 0, "legs should swing while walking");

        // Shrinking the active set despawns pedestrians in unloaded chunks.
        let kept: HashSet<IVec2> = [IVec2::new(-1, -1), IVec2::new(-1, 0)]
            .into_iter()
            .collect();
        app.world_mut().resource_mut::<ActiveChunks>().0 = kept.clone();
        for _ in 0..60 {
            app.world_mut().resource_mut::<Time<()>>().advance_by(dt);
            app.update();
        }
        let world = app.world_mut();
        let mut q = world.query_filtered::<&Transform, With<Pedestrian>>();
        let mut count = 0usize;
        for tf in q.iter(world) {
            assert!(kept.contains(&chunk_of(tf.translation)));
            count += 1;
        }
        assert_eq!(count, 2 * PEDS_PER_CHUNK);
    }

    fn knockdown_app(
        speed: f32,
        kind: Option<VehicleKind>,
        car_offset: Vec3,
        car_yaw: f32,
    ) -> (App, Entity, Entity) {
        use bevy::app::App;

        let (roads, cg) = test_graph();
        let sidewalk = cg
            .links
            .iter()
            .position(|l| l.kind == PedLinkKind::Sidewalk)
            .expect("sidewalk link");
        let len = cg.links[sidewalk].length;
        let walker = test_walker(sidewalk, true, len * 0.5);
        let pose = walker_pose(&cg, &walker);
        let car_pos = pose.position + car_offset;
        let forward = Quat::from_rotation_y(car_yaw) * Vec3::Z;
        let mut app = App::new();
        app.insert_resource(roads)
            .insert_resource(cg)
            .insert_resource(Time::<()>::default());
        let left = app.world_mut().spawn((PedLeg, Transform::default())).id();
        let right = app.world_mut().spawn((PedLeg, Transform::default())).id();
        let ped = app
            .world_mut()
            .spawn((
                Pedestrian,
                Transform::from_translation(pose.position)
                    .with_rotation(yaw_rotation(pose.forward)),
                walker,
                PedLegs { left, right },
            ))
            .id();
        let mut car = app.world_mut().spawn((
            Car::default(),
            Player,
            Transform::from_translation(Vec3::new(car_pos.x, 0.47, car_pos.z))
                .with_rotation(Quat::from_rotation_y(car_yaw)),
            Velocity {
                linear: forward * speed,
                angular: Vec3::ZERO,
            },
        ));
        if let Some(kind) = kind {
            car.insert(kind);
        }
        let car = car.id();
        app.init_resource::<SignalClockOffset>();
        app.add_systems(Update, pedestrian_walk_system);
        (app, ped, car)
    }

    fn step(app: &mut App, dt: f32) {
        use std::time::Duration;
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs_f32(dt));
        app.update();
    }

    /// Advances one frame and moves the car root by its linear velocity first,
    /// standing in for the physics step so the car really passes over the pedestrian.
    fn step_car(app: &mut App, car: Entity, dt: f32) {
        let velocity = app.world().entity(car).get::<Velocity>().unwrap().linear;
        app.world_mut()
            .entity_mut(car)
            .get_mut::<Transform>()
            .unwrap()
            .translation += velocity * dt;
        step(app, dt);
    }

    #[test]
    fn fast_player_car_knocks_pedestrian_down_and_pedestrian_recovers() {
        let dt = 1.0 / 60.0;
        let (mut app, ped, car) = knockdown_app(3.0, None, Vec3::ZERO, 0.0);
        step_car(&mut app, car, dt);
        assert!(
            app.world().entity(ped).get::<PedKnockdown>().is_some(),
            "3 m/s car inside the footprint must knock the pedestrian down"
        );
        let hit = *app.world().entity(ped).get::<Transform>().unwrap();

        // 0.5 s after the hit: lying sideways after sliding in the car's travel direction (+Z).
        // The car keeps moving through the pedestrian; the knockdown ignores further hits.
        for _ in 0..29 {
            step_car(&mut app, car, dt);
        }
        let lying = *app.world().entity(ped).get::<Transform>().unwrap();
        let body_up = lying.rotation * Vec3::Y;
        assert!(
            body_up.y.abs() < 0.05,
            "pedestrian lies sideways: up={body_up:?}"
        );
        assert!(
            lying.translation.z - hit.translation.z > 0.5,
            "pedestrian is pushed along car travel: hit={:?} lying={:?}",
            hit.translation,
            lying.translation
        );
        assert!(
            (lying.translation.y - (hit.translation.y + PED_LYING_LIFT)).abs() < 0.05,
            "lying body rests on the ground: y={}",
            lying.translation.y
        );

        // Around 4 s of lying: position and rotation stay put, the walk system does
        // not overwrite them and the knockdown timer keeps running.
        for _ in 0..60 {
            step_car(&mut app, car, dt);
        }
        let still = *app.world().entity(ped).get::<Transform>().unwrap();
        assert!(still.translation.abs_diff_eq(lying.translation, 1e-4));
        assert!(still.rotation.abs_diff_eq(lying.rotation, 1e-4));
        let down = app.world().entity(ped).get::<PedKnockdown>().unwrap();
        assert!(
            (down.elapsed - 1.5).abs() < 0.05,
            "elapsed {}",
            down.elapsed
        );

        // After fall + lie + rise (4.8 s) has passed, the pedestrian stands up and walks again.
        for _ in 0..240 {
            step_car(&mut app, car, dt);
        }
        assert!(
            app.world().entity(ped).get::<PedKnockdown>().is_none(),
            "pedestrian gets back up after about 4 s"
        );
        let upright = *app.world().entity(ped).get::<Transform>().unwrap();
        assert!(
            (upright.rotation * Vec3::Y).y > 0.999,
            "upright root rotation restored: {:?}",
            upright.rotation * Vec3::Y
        );
        let before_walk = upright.translation;
        for _ in 0..30 {
            step_car(&mut app, car, dt);
        }
        let after_walk = app
            .world()
            .entity(ped)
            .get::<Transform>()
            .unwrap()
            .translation;
        assert!(
            after_walk.distance(before_walk) > 0.4,
            "walking resumes: before={before_walk:?} after={after_walk:?}"
        );
        assert!(
            after_walk.y < hit.translation.y + 0.05,
            "feet back on the walkway: y={}",
            after_walk.y
        );
    }

    #[test]
    fn slow_player_car_does_not_knock_pedestrian_down() {
        let dt = 1.0 / 60.0;
        let (mut app, ped, car) = knockdown_app(0.5, None, Vec3::ZERO, 0.0);
        let start = app
            .world()
            .entity(ped)
            .get::<Transform>()
            .unwrap()
            .translation;
        for _ in 0..120 {
            step_car(&mut app, car, dt);
            assert!(
                app.world().entity(ped).get::<PedKnockdown>().is_none(),
                "0.5 m/s car must not knock the pedestrian down"
            );
        }
        let end = *app.world().entity(ped).get::<Transform>().unwrap();
        assert!((end.rotation * Vec3::Y).y > 0.999);
        assert!(
            end.translation.distance(start) > 1.0,
            "pedestrian keeps walking: start={start:?} end={:?}",
            end.translation
        );
    }

    #[test]
    fn knockdown_uses_rotated_footprint_and_vehicle_kind_length() {
        let dt = 1.0 / 60.0;
        // Sedan rotated 90 degrees (forward +X), pedestrian 2.0 m ahead of center:
        // inside the 4.6 m length (2.3 half) only when rotation is applied.
        let (mut rotated, ped, _) = knockdown_app(3.0, None, Vec3::new(-2.0, 0.0, 0.0), FRAC_PI_2);
        step(&mut rotated, dt);
        assert!(
            rotated.world().entity(ped).get::<PedKnockdown>().is_some(),
            "rotated car footprint must hit"
        );

        // 4.0 m ahead: outside the default 4.6 m car, inside an 11.5 m Bus.
        let (mut sedan, ped, _) = knockdown_app(5.0, None, Vec3::new(-4.0, 0.0, 0.0), FRAC_PI_2);
        step(&mut sedan, dt);
        assert!(sedan.world().entity(ped).get::<PedKnockdown>().is_none());
        let (mut bus, ped, _) = knockdown_app(
            5.0,
            Some(VehicleKind::Bus),
            Vec3::new(-4.0, 0.0, 0.0),
            FRAC_PI_2,
        );
        step(&mut bus, dt);
        assert!(
            bus.world().entity(ped).get::<PedKnockdown>().is_some(),
            "Bus footprint uses VehicleKind::dims()"
        );
    }
}
