// 오픈월드 인도를 걷고 횡단보도에서 신호를 지켜 건너는 NPC 보행자 시스템
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy_garage_car::Player;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashSet;
use std::f32::consts::{PI, TAU};

use crate::{
    chunk_of, ActiveChunks, NpcCar, Pedestrian, RoadAxis, RoadGraph, VehicleKind,
    CROSSWALK_WIDTH, PED_CROSS_SPEED, ROAD_HALF_WIDTH, SIDEWALK_CENTER,
};

/// Pedestrians targeted per active chunk.
const PEDS_PER_CHUNK: usize = 12;
/// Upper bound on simultaneously live pedestrians.
const MAX_PEDS: usize = 300;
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
const STRIDE_LENGTH: f32 = 1.4;
/// Maximum leg swing angle (radians).
const LEG_SWING: f32 = 0.45;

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
const HIP_X: f32 = 0.12;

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
        for node in 0..node_count {
            let p = graph.nodes[node];
            for sz in [-1i8, 1] {
                for sx in [-1i8, 1] {
                    corners.push(
                        p + Vec3::new(
                            sx as f32 * SIDEWALK_CENTER,
                            0.,
                            sz as f32 * SIDEWALK_CENTER,
                        ),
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
        for node in 0..node_count {
            for (sx0, sz0, sx1, sz1, arm, axis) in sides {
                let a = Self::corner_index(node, sx0, sz0);
                let b = Self::corner_index(node, sx1, sz1);
                let kind = if arms[node][arm] {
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

/// Shared meshes and materials for pedestrians, built lazily on first spawn.
#[derive(Resource, Clone)]
pub struct PedestrianAssets {
    torso_mesh: Handle<Mesh>,
    head_mesh: Handle<Mesh>,
    leg_mesh: Handle<Mesh>,
    shirt_materials: Vec<Handle<StandardMaterial>>,
    pants_material: Handle<StandardMaterial>,
    skin_material: Handle<StandardMaterial>,
}

impl PedestrianAssets {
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
        }
    }
}

fn yaw_rotation(forward: Vec3) -> Quat {
    Quat::from_rotation_y(forward.x.atan2(forward.z))
}

fn set_leg_transform(transform: &mut Transform, x: f32, swing: f32) {
    let rot = Quat::from_rotation_x(swing);
    transform.rotation = rot;
    transform.translation = Vec3::new(x, HIP_Y, 0.0) + rot * Vec3::new(0.0, -LEG_CENTER_OFFSET, 0.0);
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
            if let Some(next_dir) = (cg.corners[next_end] - cg.corners[next_start]).try_normalize() {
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
pub fn pedestrian_spawn_system(
    mut commands: Commands,
    roads: Res<RoadGraph>,
    active: Res<ActiveChunks>,
    peds: Query<(Entity, &Transform), With<Pedestrian>>,
    player: Query<&Transform, (With<Player>, Without<Pedestrian>)>,
    corner_graph: Option<Res<CornerGraph>>,
    assets: Option<Res<PedestrianAssets>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cache: Local<Option<SpawnCache>>,
    mut rng: Local<Option<StdRng>>,
) {
    let graph_owned: CornerGraph;
    let cg: &CornerGraph = match &corner_graph {
        Some(existing) => &**existing,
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
    let target = (active.0.len() * PEDS_PER_CHUNK).min(MAX_PEDS);
    if alive >= target {
        return;
    }

    let chunks_changed = cache.as_ref().map_or(true, |c| c.chunks != active.0);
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

    let player_pos = player.single().ok().map(|tf| tf.translation);

    let assets_owned: PedestrianAssets;
    let assets: &PedestrianAssets = match &assets {
        Some(existing) => &**existing,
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
        if let Some(pp) = player_pos {
            let dx = pose.position.x - pp.x;
            let dz = pose.position.z - pp.z;
            if dx * dx + dz * dz < PLAYER_SPAWN_CLEARANCE * PLAYER_SPAWN_CLEARANCE {
                continue;
            }
        }
        let shirt = &assets.shirt_materials[rng.random_range(0..assets.shirt_materials.len())];
        spawn_pedestrian(&mut commands, assets, shirt, proto, pose);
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

/// Builds one humanoid root (capsule torso, sphere head with a nose marker for
/// facing, two swinging capsule legs) sharing the cached assets. No colliders.
fn spawn_pedestrian(
    commands: &mut Commands,
    assets: &PedestrianAssets,
    shirt: &Handle<StandardMaterial>,
    walker: PedWalker,
    pose: PedPose,
) {
    let root = commands
        .spawn((
            Name::new("npc-pedestrian"),
            Pedestrian,
            Transform::from_translation(pose.position).with_rotation(yaw_rotation(pose.forward)),
            Visibility::Inherited,
        ))
        .id();
    commands.spawn((
        Mesh3d(assets.torso_mesh.clone()),
        MeshMaterial3d(shirt.clone()),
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
    set_leg_transform(&mut left_tf, HIP_X, walker.swing);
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
    set_leg_transform(&mut right_tf, -HIP_X, -walker.swing);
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
    commands.entity(root).insert((walker, PedLegs { left, right }));
}

/// Walks pedestrians along the corner graph, obeys crossing signals, and swings
/// their legs. Uses the same Res<Time> base as traffic_drive_system.
pub fn pedestrian_walk_system(
    time: Res<Time>,
    roads: Res<RoadGraph>,
    corner_graph: Option<Res<CornerGraph>>,
    mut peds: Query<
        (&mut PedWalker, &PedLegs, &mut Transform),
        (With<Pedestrian>, Without<NpcCar>),
    >,
    mut legs: Query<&mut Transform, (With<PedLeg>, Without<Pedestrian>, Without<NpcCar>)>,
    cars: Query<(&Transform, Option<&VehicleKind>), (With<NpcCar>, Without<Pedestrian>, Without<PedLeg>)>,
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
    let now = time.elapsed_secs();
    let rng = rng.get_or_insert_with(|| StdRng::seed_from_u64(WALK_SEED));

    for (mut walker, ped_legs, mut transform) in &mut peds {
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
        if animate_legs {
            if let Ok(mut leg) = legs.get_mut(ped_legs.left) {
                set_leg_transform(&mut leg, HIP_X, walker.swing);
            }
            if let Ok(mut leg) = legs.get_mut(ped_legs.right) {
                set_leg_transform(&mut leg, -HIP_X, -walker.swing);
            }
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
                    let expected = p
                        + Vec3::new(
                            sx as f32 * SIDEWALK_CENTER,
                            0.,
                            sz as f32 * SIDEWALK_CENTER,
                        );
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
        let approach = *cg
            .corner_links[corner]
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
            let flat = Vec2::new(pose.position.x - corner_pos.x, pose.position.z - corner_pos.z);
            assert!(flat.length() < 1e-4);
            assert!((pose.position.y - SIDEWALK_TOP).abs() < 1e-4);
            assert!(pose.forward.dot(crossing_dir) > 0.999, "waiting walker faces the crossing");
        }

        // Allowed: enters the crossing link and advances at PED_CROSS_SPEED.
        let pose = advance_walker(&cg, &roads, &mut walker, dt, allowed_t, |_| false, &mut rng);
        assert!(!walker.waiting);
        assert_eq!(walker.link, crossing);
        assert_eq!(walker.next, None);
        let expected = PED_CROSS_SPEED * dt;
        let step = Vec2::new(pose.position.x - corner_pos.x, pose.position.z - corner_pos.z);
        assert!((step.length() - expected).abs() < 1e-4);
        assert!(step.normalize().dot(Vec2::new(pose.forward.x, pose.forward.z)) > 0.999);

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
            assert!(car_in_crosswalk(&cg, crossing, center + arm * (along_limit - 0.1)));
            assert!(car_in_crosswalk(&cg, crossing, center - arm * (along_limit - 0.1)));
            assert!(!car_in_crosswalk(&cg, crossing, center + arm * (along_limit + 0.1)));
            assert!(car_in_crosswalk(&cg, crossing, center + across * (across_limit - 0.1)));
            assert!(!car_in_crosswalk(&cg, crossing, center + across * (across_limit + 0.1)));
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
        assert!(!car_in_crosswalk(&cg, sidewalk, cg.corners[cg.links[sidewalk].a]));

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
            let pose =
                advance_walker(&cg, &roads, &mut walker, dt, allowed_t, |l| l == crossing, &mut rng);
            assert!(walker.waiting, "car in crosswalk blocks the start");
            assert_eq!(walker.link, approach);
            assert_eq!(walker.next, Some(crossing));
            let flat = Vec2::new(pose.position.x - corner_pos.x, pose.position.z - corner_pos.z);
            assert!(flat.length() < 1e-4);
        }
        let pose = advance_walker(&cg, &roads, &mut walker, dt, allowed_t, |_| false, &mut rng);
        assert!(!walker.waiting, "starts once the crosswalk is clear");
        assert_eq!(walker.link, crossing);
        assert!(walker.progress > 0.0);
        let flat = Vec2::new(pose.position.x - corner_pos.x, pose.position.z - corner_pos.z);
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
                                assert!(((pose.position.x - p.x).abs() - SIDEWALK_CENTER).abs()
                                    <= CROSSWALK_WIDTH * 0.5 + 1e-4);
                                assert!((pose.position.z - p.z).abs() <= SIDEWALK_CENTER + 1e-4);
                            }
                            RoadAxis::Z => {
                                assert!(((pose.position.z - p.z).abs() - SIDEWALK_CENTER).abs()
                                    <= CROSSWALK_WIDTH * 0.5 + 1e-4);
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
            assert!(d >= PLAYER_SPAWN_CLEARANCE - 1e-3, "spawn too close to player: {d}");
            assert!(pos.y >= ASPHALT_TOP - 1e-4);
            let c = chunk_of(*pos);
            assert!(((-2..=2).contains(&c.x)) && ((-2..=2).contains(&c.y)));
        }

        // Walk for a while: pedestrians move and swing their legs.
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
}
