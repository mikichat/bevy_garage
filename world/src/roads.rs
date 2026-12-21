// 지면·청크별 도로/인도/빌딩/신호등 메시를 생성하고 신호등 색을 갱신하는 시스템
use crate::{
    chunk_bounds, chunk_of, ChunkLoaded, ChunkMember, RoadAxis, RoadGraph, Signal,
    SignalClockOffset, BLOCK, CROSSWALK_WIDTH, GRID, LANE_LENGTH, LANE_OFFSET, ROAD_HALF_WIDTH,
    SIDEWALK_CENTER, SIDEWALK_WIDTH, STOP_LINE_OFFSET,
};
use bevy::asset::RenderAssetUsages;
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy_garage_car::STATIC_GROUP;
use bevy_rapier3d::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;

/// Top surface of the ground collider and mesh (y = 0).
const GROUND_THICKNESS: f32 = 1.0;
/// Top surface of asphalt (slightly above ground to avoid z-fighting).
const ASPHALT_TOP: f32 = 0.01;
/// Top surface of painted lane markings.
const MARKING_TOP: f32 = 0.02;
/// Thickness of flat overlays (asphalt, markings, park floors).
const FLAT_THICKNESS: f32 = 0.02;
/// Curb height of sidewalks.
const SIDEWALK_HEIGHT: f32 = 0.15;
/// Top surface of a park floor.
const PARK_TOP: f32 = 0.02;
const CENTER_LINE_WIDTH: f32 = 0.18;
/// Stop line thickness along the travel direction. Chosen with
/// `STOP_LINE_SETBACK` so the far edge lands on the lane end while the near
/// edge stays ahead of an NPC bumper stopped at lane end - 0.5 m.
const STOP_LINE_THICKNESS: f32 = 0.3;
/// Gap between the stop line center and the edge of the intersection square.
const STOP_LINE_SETBACK: f32 = 0.15;
/// Stop line length across the lane, centered on `LANE_OFFSET`.
const STOP_LINE_LENGTH: f32 = 4.0;
/// Width of one white zebra bar across the traffic direction.
const CROSSWALK_BAR_WIDTH: f32 = 0.5;
/// Gap between neighbouring zebra bars.
const CROSSWALK_BAR_GAP: f32 = 0.5;
const SIGNAL_POLE_HEIGHT: f32 = 4.2;
const SIGNAL_POLE_THICKNESS: f32 = 0.22;
const SIGNAL_LAMP_SIZE: f32 = 0.5;

/// Building lots keep this margin inside the buildable block area.
const BLOCK_MARGIN: f32 = 2.0;
/// Gap between building lots.
const BUILDING_GAP: f32 = 2.0;
/// Smallest parcel dimension produced by block splitting.
const MIN_PARCEL: f32 = 8.0;
/// Number of shared building materials.
const BUILDING_STYLE_COUNT: usize = 8;

/// Component on a signal lamp box, tying it to a graph node and approach axis.
#[derive(Component, Clone, Copy, Debug)]
pub struct SignalLamp {
    pub node: usize,
    pub axis: RoadAxis,
}

/// Shared mesh and material handles, created once in `world_ground_start_system`
/// and inserted as a resource so chunks never allocate new assets.
#[derive(Resource)]
pub struct WorldAssets {
    cube: Handle<Mesh>,
    /// Merged zebra crosswalk meshes, built once per arm-set pattern (relative to
    /// the node center) and shared by every node with that arm set.
    crosswalk_meshes: HashMap<CrosswalkArmSet, Handle<Mesh>>,
    ground: Handle<StandardMaterial>,
    asphalt: Handle<StandardMaterial>,
    lane_yellow: Handle<StandardMaterial>,
    stop_white: Handle<StandardMaterial>,
    sidewalk: Handle<StandardMaterial>,
    park: Handle<StandardMaterial>,
    pole: Handle<StandardMaterial>,
    signal_red: Handle<StandardMaterial>,
    signal_yellow: Handle<StandardMaterial>,
    signal_green: Handle<StandardMaterial>,
    buildings: [Handle<StandardMaterial>; BUILDING_STYLE_COUNT],
}

impl WorldAssets {
    fn signal_material(&self, signal: Signal) -> &Handle<StandardMaterial> {
        match signal {
            Signal::Red => &self.signal_red,
            Signal::Yellow => &self.signal_yellow,
            Signal::Green => &self.signal_green,
        }
    }

    /// Shared material handle for a merged chunk mesh surface slot.
    fn surface_material(&self, surface: usize) -> &Handle<StandardMaterial> {
        match surface {
            SURF_ASPHALT => &self.asphalt,
            SURF_LANE_YELLOW => &self.lane_yellow,
            SURF_STOP_WHITE => &self.stop_white,
            SURF_SIDEWALK => &self.sidewalk,
            SURF_PARK => &self.park,
            SURF_POLE => &self.pole,
            other => &self.buildings[other - SURF_BUILDING_BASE],
        }
    }

    /// Merged zebra crosswalk mesh for `node`, built once per arm-set pattern.
    fn crosswalk_mesh(
        &mut self,
        graph: &RoadGraph,
        node: usize,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let key = crosswalk_arm_set(graph, node);
        if let Some(handle) = self.crosswalk_meshes.get(&key) {
            return handle.clone();
        }
        let bars = crosswalk_bars(graph, node);
        let handle = meshes.add(crosswalk_mesh(&bars, graph.nodes[node]));
        self.crosswalk_meshes.insert(key, handle.clone());
        handle
    }
}

fn building_materials(
    materials: &mut Assets<StandardMaterial>,
) -> [Handle<StandardMaterial>; BUILDING_STYLE_COUNT] {
    // (hex color, roughness, metallic)
    let palette: [(&str, f32, f32); BUILDING_STYLE_COUNT] = [
        ("c9c4b8", 0.85, 0.0),  // light concrete
        ("8d8a83", 0.88, 0.0),  // mid concrete
        ("a8624d", 0.9, 0.0),   // brick
        ("d0b083", 0.85, 0.0),  // sandstone
        ("6f9bc4", 0.25, 0.15), // glass blue
        ("5fa8a3", 0.22, 0.12), // glass teal
        ("556880", 0.18, 0.2),  // glass slate
        ("b08f63", 0.35, 0.15), // bronze
    ];
    palette.map(|(hex, roughness, metallic)| {
        materials.add(StandardMaterial {
            base_color: Srgba::hex(hex).unwrap().into(),
            perceptual_roughness: roughness,
            metallic,
            ..default()
        })
    })
}

fn build_world_assets(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> WorldAssets {
    let cube = meshes.add(Cuboid::new(1., 1., 1.));
    let ground = materials.add(StandardMaterial {
        base_color: Srgba::hex("61784f").unwrap().into(),
        perceptual_roughness: 0.95,
        ..default()
    });
    let asphalt = materials.add(StandardMaterial {
        base_color: Srgba::hex("2d3034").unwrap().into(),
        perceptual_roughness: 0.9,
        ..default()
    });
    let lane_yellow = materials.add(StandardMaterial {
        base_color: Srgba::hex("e2b93b").unwrap().into(),
        perceptual_roughness: 0.8,
        ..default()
    });
    let stop_white = materials.add(StandardMaterial {
        base_color: Srgba::hex("eeeeE6").unwrap().into(),
        perceptual_roughness: 0.8,
        ..default()
    });
    let sidewalk = materials.add(StandardMaterial {
        base_color: Srgba::hex("9b9b93").unwrap().into(),
        perceptual_roughness: 0.92,
        ..default()
    });
    let park = materials.add(StandardMaterial {
        base_color: Srgba::hex("4d8b48").unwrap().into(),
        perceptual_roughness: 0.95,
        ..default()
    });
    let pole = materials.add(StandardMaterial {
        base_color: Srgba::hex("33373c").unwrap().into(),
        perceptual_roughness: 0.6,
        metallic: 0.2,
        ..default()
    });
    let signal_red = materials.add(StandardMaterial {
        base_color: Color::srgb(1., 0.12, 0.08),
        emissive: LinearRgba::rgb(14., 0.8, 0.4),
        perceptual_roughness: 0.4,
        ..default()
    });
    let signal_yellow = materials.add(StandardMaterial {
        base_color: Color::srgb(1., 0.78, 0.1),
        emissive: LinearRgba::rgb(14., 9., 0.4),
        perceptual_roughness: 0.4,
        ..default()
    });
    let signal_green = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 1., 0.3),
        emissive: LinearRgba::rgb(0.5, 12., 2.2),
        perceptual_roughness: 0.4,
        ..default()
    });
    WorldAssets {
        cube,
        crosswalk_meshes: HashMap::new(),
        ground,
        asphalt,
        lane_yellow,
        stop_white,
        sidewalk,
        park,
        pole,
        signal_red,
        signal_yellow,
        signal_green,
        buildings: building_materials(materials),
    }
}

/// Spawns the always-loaded flat ground collider (and a ground mesh) covering `RoadGraph::bounds`.
pub fn world_ground_start_system(
    mut commands: Commands,
    graph: Res<RoadGraph>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let assets = build_world_assets(&mut meshes, &mut materials);
    let (min, max) = graph.bounds();
    let size = max - min;
    let center = (min + max) * 0.5;
    let half = Vec3::new(size.x * 0.5, GROUND_THICKNESS * 0.5, size.y * 0.5);
    let translation = Vec3::new(center.x, -GROUND_THICKNESS * 0.5, center.y);

    commands.spawn((
        Name::new("world-ground"),
        Mesh3d(assets.cube.clone()),
        MeshMaterial3d(assets.ground.clone()),
        Transform {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::new(size.x, GROUND_THICKNESS, size.y),
        },
        RigidBody::Fixed,
        Collider::cuboid(half.x, half.y, half.z),
        ColliderScale::Absolute(Vec3::ONE),
        CollisionGroups::new(STATIC_GROUP, Group::ALL),
        Friction::coefficient(3.),
        Restitution::coefficient(0.),
    ));
    commands.insert_resource(assets);

    // The main sun light travels in the YZ plane, so vertical walls facing +/-X
    // (the sides of north-south streets) only get weak ambient light. Two soft
    // shadowless fill lights from the sides keep the street canyon readable.
    for dir in [Vec3::new(-0.8, -0.5, 0.2), Vec3::new(0.8, -0.5, 0.2)] {
        commands.spawn((
            Name::new("world-fill-light"),
            DirectionalLight {
                illuminance: 3500.,
                shadow_maps_enabled: false,
                ..default()
            },
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::from_rotation_arc(Vec3::NEG_Z, dir.normalize()),
                scale: Vec3::ONE,
            },
        ));
    }
}

/// Chunk owning graph node `node` (by intersection position).
pub fn chunk_for_node(graph: &RoadGraph, node: usize) -> IVec2 {
    chunk_of(graph.nodes[node])
}

/// Chunk owning road `edge` (by segment midpoint).
pub fn chunk_for_edge(graph: &RoadGraph, edge: usize) -> IVec2 {
    let e = &graph.edges[edge];
    chunk_of((graph.nodes[e.a] + graph.nodes[e.b]) * 0.5)
}

/// Center of block `(ix, iz)`, the square enclosed by four intersections.
pub fn block_center(ix: usize, iz: usize) -> Vec3 {
    let half = (GRID as f32 - 1.) * 0.5;
    Vec3::new(
        (ix as f32 + 0.5 - half) * BLOCK,
        0.,
        (iz as f32 + 0.5 - half) * BLOCK,
    )
}

/// Chunk owning block `(ix, iz)` (by block center).
pub fn chunk_for_block(ix: usize, iz: usize) -> IVec2 {
    chunk_of(block_center(ix, iz))
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic seed derived from block grid coordinates.
fn block_seed(ix: usize, iz: usize) -> u64 {
    let key = (ix as u64) | ((iz as u64) << 32);
    mix64(key ^ 0x9E37_79B9_7F4A_7C15)
}

/// Roughly one block in eight is a park (no buildings, green floor).
fn block_is_park(ix: usize, iz: usize) -> bool {
    (mix64(block_seed(ix, iz) ^ 0xA5A5_5A5A_1234_5678) % 100) < 12
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Parcel {
    cx: f32,
    cz: f32,
    w: f32,
    d: f32,
}

impl Parcel {
    fn area(&self) -> f32 {
        self.w * self.d
    }
}

/// Deterministic building inside one block, relative to world axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildingPlan {
    /// Center on the x/z plane (y = 0).
    pub center: Vec2,
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    /// Index into the shared building material palette.
    pub style: usize,
}

/// Deterministic result for one block: either a park or 2..=6 buildings.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockPlan {
    pub center: Vec2,
    pub park: bool,
    pub buildings: Vec<BuildingPlan>,
}

fn split_largest(parcels: &mut Vec<Parcel>, rng: &mut StdRng, target: usize) {
    while parcels.len() < target {
        let Some(idx) =
            (0..parcels.len()).max_by(|&a, &b| parcels[a].area().total_cmp(&parcels[b].area()))
        else {
            break;
        };
        let r = parcels.swap_remove(idx);
        if r.w.max(r.d) < 2. * MIN_PARCEL + BUILDING_GAP {
            parcels.push(r);
            break;
        }
        let split_w = if r.w > r.d * 1.15 {
            true
        } else if r.d > r.w * 1.15 {
            false
        } else {
            rng.random_range(0u8..2) == 0
        };
        let frac: f32 = rng.random_range(0.36..0.64);
        if split_w {
            let a_w = r.w * frac - BUILDING_GAP * 0.5;
            let b_w = r.w * (1. - frac) - BUILDING_GAP * 0.5;
            if a_w < MIN_PARCEL || b_w < MIN_PARCEL {
                parcels.push(r);
                break;
            }
            parcels.push(Parcel {
                cx: r.cx - r.w * 0.5 + a_w * 0.5,
                cz: r.cz,
                w: a_w,
                d: r.d,
            });
            parcels.push(Parcel {
                cx: r.cx + r.w * 0.5 - b_w * 0.5,
                cz: r.cz,
                w: b_w,
                d: r.d,
            });
        } else {
            let a_d = r.d * frac - BUILDING_GAP * 0.5;
            let b_d = r.d * (1. - frac) - BUILDING_GAP * 0.5;
            if a_d < MIN_PARCEL || b_d < MIN_PARCEL {
                parcels.push(r);
                break;
            }
            parcels.push(Parcel {
                cx: r.cx,
                cz: r.cz - r.d * 0.5 + a_d * 0.5,
                w: r.w,
                d: a_d,
            });
            parcels.push(Parcel {
                cx: r.cx,
                cz: r.cz + r.d * 0.5 - b_d * 0.5,
                w: r.w,
                d: b_d,
            });
        }
    }
}

/// Pure, deterministic plan for block `(ix, iz)`. The same coordinates always
/// produce the same buildings, so reloading a chunk restores the same skyline.
pub fn plan_block(ix: usize, iz: usize) -> BlockPlan {
    let center3 = block_center(ix, iz);
    let center = center3.xz();
    if block_is_park(ix, iz) {
        return BlockPlan {
            center,
            park: true,
            buildings: vec![],
        };
    }

    let mut rng = StdRng::seed_from_u64(block_seed(ix, iz));
    let inner = BLOCK * 0.5 - ROAD_HALF_WIDTH - SIDEWALK_WIDTH - BLOCK_MARGIN;
    let mut parcels = vec![Parcel {
        cx: 0.,
        cz: 0.,
        w: inner * 2.,
        d: inner * 2.,
    }];
    let target = 2 + rng.random_range(0usize..5); // 2..=6
    split_largest(&mut parcels, &mut rng, target);

    let buildings = parcels
        .into_iter()
        .map(|p| {
            let roll: f32 = rng.random_range(0.0..1.0);
            let height = if roll < 0.10 {
                rng.random_range(55.0..90.0)
            } else {
                let roll_low: f32 = rng.random_range(0.0..1.0);
                8.0 + roll_low.powf(1.6) * 38.0
            };
            let glass = height > 36.0 && rng.random_range(0.0..1.0) < 0.6;
            let style = if glass {
                4 + rng.random_range(0usize..4usize)
            } else {
                rng.random_range(0usize..4usize)
            };
            BuildingPlan {
                center: center + Vec2::new(p.cx, p.cz),
                width: p.w,
                depth: p.d,
                height,
                style,
            }
        })
        .collect();

    BlockPlan {
        center,
        park: false,
        buildings,
    }
}

/// Signal pole placement for one approaching direction at an intersection.
#[derive(Clone, Copy, Debug)]
struct SignalPlan {
    node: usize,
    axis: RoadAxis,
    /// Pole base on the sidewalk (y = 0).
    base: Vec3,
    /// Unit travel direction of traffic approaching the node.
    dir: Vec3,
}

/// One signal plan per approaching edge for a four-way (degree 4) intersection.
fn signal_plans_for_node(graph: &RoadGraph, node: usize) -> Vec<SignalPlan> {
    if graph.node_edges[node].len() != 4 {
        return Vec::new();
    }
    let p = graph.nodes[node];
    let corner = ROAD_HALF_WIDTH + SIDEWALK_WIDTH * 0.5;
    let mut plans = Vec::with_capacity(4);
    for &edge_idx in &graph.node_edges[node] {
        let other = graph.other(edge_idx, node);
        let dir = (p - graph.nodes[other]).normalize();
        let right = dir.cross(Vec3::Y);
        let base = Vec3::new(
            p.x - dir.x * corner + right.x * corner,
            0.,
            p.z - dir.z * corner + right.z * corner,
        );
        plans.push(SignalPlan {
            node,
            axis: graph.edges[edge_idx].axis,
            base,
            dir,
        });
    }
    plans
}

/// Material slots of the merged per-chunk static meshes.
const SURF_ASPHALT: usize = 0;
const SURF_LANE_YELLOW: usize = 1;
const SURF_STOP_WHITE: usize = 2;
const SURF_SIDEWALK: usize = 3;
const SURF_PARK: usize = 4;
const SURF_POLE: usize = 5;
const SURF_BUILDING_BASE: usize = 6;
const SURF_COUNT: usize = SURF_BUILDING_BASE + BUILDING_STYLE_COUNT;

/// Accumulates axis-aligned cuboids of one material into a single mesh.
#[derive(Default)]
struct ChunkMeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl ChunkMeshBuilder {
    fn push_box(&mut self, center: Vec3, size: Vec3) {
        let half = size * 0.5;
        for (normal, corners) in CUBOID_FACES {
            let face_base = self.positions.len() as u32;
            for (k, corner) in corners.iter().enumerate() {
                let p = center
                    + Vec3::new(
                        corner[0] * half.x,
                        corner[1] * half.y,
                        corner[2] * half.z,
                    );
                self.positions.push(p.to_array());
                self.normals.push(normal);
                self.uvs.push(QUAD_UVS[k]);
            }
            self.indices.extend_from_slice(&[
                face_base,
                face_base + 1,
                face_base + 2,
                face_base,
                face_base + 2,
                face_base + 3,
            ]);
        }
    }

    fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    fn into_mesh(self) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        mesh.insert_indices(Indices::U32(self.indices));
        mesh
    }
}

/// Static geometry of one chunk collected before spawning: one merged mesh per
/// material surface, vertices relative to the chunk center, plus the building
/// collision shapes relative to the same origin.
struct ChunkGeometry {
    origin: Vec3,
    surfaces: [ChunkMeshBuilder; SURF_COUNT],
    building_colliders: Vec<(Vec3, Quat, Collider)>,
}

impl ChunkGeometry {
    fn new(chunk: IVec2) -> Self {
        let (cmin, cmax) = chunk_bounds(chunk);
        Self {
            origin: Vec3::new((cmin.x + cmax.x) * 0.5, 0., (cmin.y + cmax.y) * 0.5),
            surfaces: std::array::from_fn(|_| ChunkMeshBuilder::default()),
            building_colliders: Vec::new(),
        }
    }

    /// Flat overlay box with top surface at `top_y` and `thickness` height.
    fn push_flat(&mut self, surface: usize, center: Vec2, size: Vec2, top_y: f32, thickness: f32) {
        let center = Vec3::new(center.x, top_y - thickness * 0.5, center.y) - self.origin;
        self.surfaces[surface].push_box(center, Vec3::new(size.x, thickness, size.y));
    }

    /// Upright box from its world-space center and full size.
    fn push_box(&mut self, surface: usize, translation: Vec3, scale: Vec3) {
        self.surfaces[surface].push_box(translation - self.origin, scale);
    }
}

fn spawn_signal(
    commands: &mut Commands,
    assets: &WorldAssets,
    chunk: IVec2,
    plan: SignalPlan,
    geom: &mut ChunkGeometry,
) {
    let pole_center = plan.base + Vec3::Y * (SIDEWALK_HEIGHT + SIGNAL_POLE_HEIGHT * 0.5);
    geom.push_box(
        SURF_POLE,
        pole_center,
        Vec3::new(
            SIGNAL_POLE_THICKNESS,
            SIGNAL_POLE_HEIGHT,
            SIGNAL_POLE_THICKNESS,
        ),
    );

    // Lamp box on the traffic-facing side of the pole. Lamps keep their own
    // entity because their material is swapped as the signal changes.
    let lamp_center =
        plan.base + Vec3::Y * (SIDEWALK_HEIGHT + SIGNAL_POLE_HEIGHT - 0.25) - plan.dir * 0.28;
    let lamp = commands
        .spawn((
            Name::new(format!("signal-lamp-{}", plan.node)),
            ChunkMember(chunk),
            Mesh3d(assets.cube.clone()),
            MeshMaterial3d(assets.signal_red.clone()),
            Transform {
                translation: lamp_center,
                rotation: Quat::IDENTITY,
                scale: Vec3::splat(SIGNAL_LAMP_SIZE),
            },
        ))
        .id();
    commands.entity(lamp).insert(SignalLamp {
        node: plan.node,
        axis: plan.axis,
    });
}

fn spawn_intersection(
    commands: &mut Commands,
    assets: &WorldAssets,
    graph: &RoadGraph,
    node: usize,
    chunk: IVec2,
    crosswalk_mesh: Handle<Mesh>,
    geom: &mut ChunkGeometry,
) {
    let p = graph.nodes[node];
    geom.push_flat(
        SURF_ASPHALT,
        p.xz(),
        Vec2::splat(2. * ROAD_HALF_WIDTH),
        ASPHALT_TOP,
        FLAT_THICKNESS,
    );

    for plan in signal_plans_for_node(graph, node) {
        spawn_signal(commands, assets, chunk, plan, geom);
    }

    spawn_crosswalks(commands, assets, node, p, chunk, crosswalk_mesh);

    // X-edge sidewalk strips cover the corner squares at both ends, except on
    // the city border where a node lacks an X edge on one side. Fill those
    // missing corners with sidewalk patches.
    let corner = ROAD_HALF_WIDTH + SIDEWALK_WIDTH * 0.5;
    let col = node % GRID;
    let mut xs = Vec::new();
    if col == 0 {
        xs.push(p.x - corner);
    }
    if col == GRID - 1 {
        xs.push(p.x + corner);
    }
    for x in xs {
        for side in [-1., 1.] {
            geom.push_flat(
                SURF_SIDEWALK,
                Vec2::new(x, p.z + side * corner),
                Vec2::splat(SIDEWALK_WIDTH),
                SIDEWALK_HEIGHT,
                SIDEWALK_HEIGHT,
            );
        }
    }
}

/// One white stripe of a zebra crosswalk: entity translation and footprint in x/z.
#[derive(Clone, Copy, Debug)]
struct CrosswalkBar {
    center: Vec3,
    size: Vec2,
}

/// Zebra bars for every road arm at intersection `node`. Each arm gets a
/// crosswalk centered `SIDEWALK_CENTER` from the node along the arm,
/// `CROSSWALK_WIDTH` long along the road, spanning the full road width. Bars run
/// parallel to the traffic direction and are laid out across the road with
/// `CROSSWALK_BAR_WIDTH` stripes separated by `CROSSWALK_BAR_GAP`, centered so
/// the row sits symmetrically inside the road edges.
fn crosswalk_bars(graph: &RoadGraph, node: usize) -> Vec<CrosswalkBar> {
    let p = graph.nodes[node];
    let road_width = 2. * ROAD_HALF_WIDTH;
    let pitch = CROSSWALK_BAR_WIDTH + CROSSWALK_BAR_GAP;
    let count = ((road_width + CROSSWALK_BAR_GAP) / pitch).floor() as usize;
    if count == 0 {
        return Vec::new();
    }
    let span = count as f32 * CROSSWALK_BAR_WIDTH + (count - 1) as f32 * CROSSWALK_BAR_GAP;
    let first = -span * 0.5 + CROSSWALK_BAR_WIDTH * 0.5;
    let y = MARKING_TOP - FLAT_THICKNESS * 0.5;
    let mut bars = Vec::with_capacity(graph.node_edges[node].len() * count);
    for &edge_idx in &graph.node_edges[node] {
        let e = graph.edges[edge_idx];
        let other = graph.other(edge_idx, node);
        let dir = (graph.nodes[other] - p).normalize();
        let right = dir.cross(Vec3::Y);
        let arm_center = p + dir * SIDEWALK_CENTER;
        let size = match e.axis {
            RoadAxis::X => Vec2::new(CROSSWALK_WIDTH, CROSSWALK_BAR_WIDTH),
            RoadAxis::Z => Vec2::new(CROSSWALK_BAR_WIDTH, CROSSWALK_WIDTH),
        };
        for i in 0..count {
            let lateral = right * (first + i as f32 * pitch);
            let center = arm_center + lateral;
            bars.push(CrosswalkBar {
                center: Vec3::new(center.x, y, center.z),
                size,
            });
        }
    }
    bars
}

/// Arm directions around a node packed into a 4-bit mask (+X, -X, +Z, -Z).
/// Nodes with the same mask share the same crosswalk layout relative to the node
/// center, so one merged mesh can be reused for all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CrosswalkArmSet(u8);

fn crosswalk_arm_set(graph: &RoadGraph, node: usize) -> CrosswalkArmSet {
    let p = graph.nodes[node];
    let mut mask = 0u8;
    for &edge_idx in &graph.node_edges[node] {
        let other = graph.other(edge_idx, node);
        let d = graph.nodes[other] - p;
        let bit = if d.x > 0.5 {
            0
        } else if d.x < -0.5 {
            1
        } else if d.z > 0.5 {
            2
        } else {
            3
        };
        mask |= 1 << bit;
    }
    CrosswalkArmSet(mask)
}

/// Outward-facing cuboid faces: (normal, corners CCW seen from outside) with
/// corner signs multiplying the half extents in x/y/z order.
const CUBOID_FACES: [([f32; 3], [[f32; 3]; 4]); 6] = [
    ([0., 1., 0.], [[-1., 1., 1.], [1., 1., 1.], [1., 1., -1.], [-1., 1., -1.]]),
    ([0., -1., 0.], [[-1., -1., -1.], [1., -1., -1.], [1., -1., 1.], [-1., -1., 1.]]),
    ([1., 0., 0.], [[1., -1., 1.], [1., -1., -1.], [1., 1., -1.], [1., 1., 1.]]),
    ([-1., 0., 0.], [[-1., -1., -1.], [-1., -1., 1.], [-1., 1., 1.], [-1., 1., -1.]]),
    ([0., 0., 1.], [[-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]]),
    ([0., 0., -1.], [[1., -1., -1.], [-1., -1., -1.], [-1., 1., -1.], [1., 1., -1.]]),
];
const QUAD_UVS: [[f32; 2]; 4] = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];

/// Merged zebra mesh for `bars`, expressed relative to `origin` (the node center).
/// Each bar is a 24-vertex, 36-index cuboid; the entity is placed at `origin` so
/// every bar lands on the same world position and size as `crosswalk_bars`.
fn crosswalk_mesh(bars: &[CrosswalkBar], origin: Vec3) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(bars.len() * 24);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(bars.len() * 24);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(bars.len() * 24);
    let mut indices: Vec<u32> = Vec::with_capacity(bars.len() * 36);
    let half_y = FLAT_THICKNESS * 0.5;
    for bar in bars {
        let center = bar.center - origin;
        let half = Vec3::new(bar.size.x * 0.5, half_y, bar.size.y * 0.5);
        for (normal, corners) in CUBOID_FACES {
            let face_base = positions.len() as u32;
            for (k, corner) in corners.iter().enumerate() {
                let p = center
                    + Vec3::new(
                        corner[0] * half.x,
                        corner[1] * half.y,
                        corner[2] * half.z,
                    );
                positions.push(p.to_array());
                normals.push(normal);
                uvs.push(QUAD_UVS[k]);
            }
            indices.extend_from_slice(&[
                face_base,
                face_base + 1,
                face_base + 2,
                face_base,
                face_base + 2,
                face_base + 3,
            ]);
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Spawns one merged crosswalk entity for `node` at its center, reusing the
/// cached merged mesh for the node's arm-set pattern.
fn spawn_crosswalks(
    commands: &mut Commands,
    assets: &WorldAssets,
    node: usize,
    origin: Vec3,
    chunk: IVec2,
    mesh: Handle<Mesh>,
) {
    commands.spawn((
        Name::new(format!("crosswalk-{node}")),
        ChunkMember(chunk),
        Mesh3d(mesh),
        MeshMaterial3d(assets.stop_white.clone()),
        Transform::from_translation(origin),
        NotShadowCaster,
    ));
}

/// Stop line placement for traffic approaching node `from`'s neighbour along `edge`.
#[derive(Clone, Copy, Debug)]
struct StopLinePlan {
    /// Center of the painted rectangle on the ground.
    center: Vec3,
    /// Footprint size in world x/z.
    size: Vec2,
}

fn stop_line_plan(graph: &RoadGraph, edge_idx: usize, from: usize) -> StopLinePlan {
    let e = graph.edges[edge_idx];
    let to = graph.other(edge_idx, from);
    let from_p = graph.nodes[from];
    let to_p = graph.nodes[to];
    let dir = (to_p - from_p).normalize();
    let right = dir.cross(Vec3::Y);
    let center = to_p - dir * (STOP_LINE_OFFSET + STOP_LINE_SETBACK) + right * LANE_OFFSET;
    let size = match e.axis {
        RoadAxis::X => Vec2::new(STOP_LINE_THICKNESS, STOP_LINE_LENGTH),
        RoadAxis::Z => Vec2::new(STOP_LINE_LENGTH, STOP_LINE_THICKNESS),
    };
    StopLinePlan { center, size }
}

fn spawn_edge(graph: &RoadGraph, edge_idx: usize, geom: &mut ChunkGeometry) {
    let e = graph.edges[edge_idx];
    let a = graph.nodes[e.a];
    let b = graph.nodes[e.b];
    let mid = (a + b) * 0.5;
    let road_len = BLOCK - 2. * ROAD_HALF_WIDTH;
    let road_width = 2. * ROAD_HALF_WIDTH;

    // The center line spans the driving lane only (stop line to stop line) so it
    // never runs through the crosswalks or the intersection squares.
    let (road_size, center_size) = match e.axis {
        RoadAxis::X => (
            Vec2::new(road_len, road_width),
            Vec2::new(LANE_LENGTH, CENTER_LINE_WIDTH),
        ),
        RoadAxis::Z => (
            Vec2::new(road_width, road_len),
            Vec2::new(CENTER_LINE_WIDTH, LANE_LENGTH),
        ),
    };
    geom.push_flat(SURF_ASPHALT, mid.xz(), road_size, ASPHALT_TOP, FLAT_THICKNESS);
    geom.push_flat(
        SURF_LANE_YELLOW,
        mid.xz(),
        center_size,
        MARKING_TOP,
        FLAT_THICKNESS,
    );

    // Stop lines sit on the right-hand approach lane before each intersection.
    for from in [e.a, e.b] {
        let plan = stop_line_plan(graph, edge_idx, from);
        geom.push_flat(
            SURF_STOP_WHITE,
            plan.center.xz(),
            plan.size,
            MARKING_TOP,
            FLAT_THICKNESS,
        );
    }

    // Sidewalks on both sides. X-edge strips run the full gap between
    // intersection squares and cover the corner squares; Z-edge strips are
    // trimmed by SIDEWALK_WIDTH so the corners are not duplicated.
    let offset = ROAD_HALF_WIDTH + SIDEWALK_WIDTH * 0.5;
    match e.axis {
        RoadAxis::X => {
            for side in [-1., 1.] {
                geom.push_flat(
                    SURF_SIDEWALK,
                    Vec2::new(mid.x, mid.z + side * offset),
                    Vec2::new(road_len, SIDEWALK_WIDTH),
                    SIDEWALK_HEIGHT,
                    SIDEWALK_HEIGHT,
                );
            }
        }
        RoadAxis::Z => {
            let len = BLOCK - 2. * (ROAD_HALF_WIDTH + SIDEWALK_WIDTH);
            for side in [-1., 1.] {
                geom.push_flat(
                    SURF_SIDEWALK,
                    Vec2::new(mid.x + side * offset, mid.z),
                    Vec2::new(SIDEWALK_WIDTH, len),
                    SIDEWALK_HEIGHT,
                    SIDEWALK_HEIGHT,
                );
            }
        }
    }
}

fn spawn_block(geom: &mut ChunkGeometry, ix: usize, iz: usize) {
    let plan = plan_block(ix, iz);
    if plan.park {
        let size = BLOCK - 2. * (ROAD_HALF_WIDTH + SIDEWALK_WIDTH);
        geom.push_flat(
            SURF_PARK,
            plan.center,
            Vec2::splat(size),
            PARK_TOP,
            FLAT_THICKNESS,
        );
        return;
    }

    let origin = geom.origin;
    for b in &plan.buildings {
        let center = Vec3::new(b.center.x, b.height * 0.5, b.center.y);
        geom.push_box(
            SURF_BUILDING_BASE + b.style,
            center,
            Vec3::new(b.width, b.height, b.depth),
        );
        geom.building_colliders.push((
            center - origin,
            Quat::IDENTITY,
            Collider::cuboid(b.width * 0.5, b.height * 0.5, b.depth * 0.5),
        ));
    }
}

/// Builds one chunk's static visuals: one merged mesh per material and a single
/// compound collider for every building in the chunk.
fn spawn_chunk_geometry(
    commands: &mut Commands,
    assets: &WorldAssets,
    meshes: &mut Assets<Mesh>,
    chunk: IVec2,
    geom: ChunkGeometry,
) {
    let ChunkGeometry {
        origin,
        surfaces,
        building_colliders,
    } = geom;
    for (surface, builder) in surfaces.into_iter().enumerate() {
        if builder.is_empty() {
            continue;
        }
        // Poles and buildings cast shadows; flat overlays do not.
        let casts_shadow = surface == SURF_POLE || surface >= SURF_BUILDING_BASE;
        let mut entity = commands.spawn((
            Name::new(format!("chunk-mesh-{}-{surface}", chunk)),
            ChunkMember(chunk),
            Mesh3d(meshes.add(builder.into_mesh())),
            MeshMaterial3d(assets.surface_material(surface).clone()),
            Transform::from_translation(origin),
        ));
        if !casts_shadow {
            entity.insert(NotShadowCaster);
        }
    }
    if !building_colliders.is_empty() {
        commands.spawn((
            Name::new(format!("chunk-buildings-{}", chunk)),
            ChunkMember(chunk),
            Transform::from_translation(origin),
            RigidBody::Fixed,
            Collider::compound(building_colliders),
            ColliderScale::Absolute(Vec3::ONE),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));
    }
}

/// Chunk-to-content index built once so loading a chunk only touches its own
/// nodes, edges and blocks instead of scanning the whole graph.
#[derive(Default)]
pub struct ChunkIndex {
    nodes: HashMap<IVec2, Vec<usize>>,
    edges: HashMap<IVec2, Vec<usize>>,
    blocks: HashMap<IVec2, Vec<(usize, usize)>>,
}

impl ChunkIndex {
    fn build(graph: &RoadGraph) -> Self {
        let mut index = ChunkIndex::default();
        for node in 0..graph.nodes.len() {
            index
                .nodes
                .entry(chunk_for_node(graph, node))
                .or_default()
                .push(node);
        }
        for edge in 0..graph.edges.len() {
            index
                .edges
                .entry(chunk_for_edge(graph, edge))
                .or_default()
                .push(edge);
        }
        for iz in 0..GRID - 1 {
            for ix in 0..GRID - 1 {
                index
                    .blocks
                    .entry(chunk_for_block(ix, iz))
                    .or_default()
                    .push((ix, iz));
            }
        }
        index
    }
}

/// Spawns road surfaces, lane markings, sidewalks, buildings and signal lights for each
/// `ChunkLoaded`, tagging every entity with `ChunkMember`.
pub fn spawn_chunk_system(
    mut commands: Commands,
    mut chunk_events: MessageReader<ChunkLoaded>,
    graph: Res<RoadGraph>,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Option<ResMut<WorldAssets>>,
    mut chunk_index: Local<Option<ChunkIndex>>,
) {
    let Some(mut assets) = assets else {
        return;
    };
    let chunk_index = chunk_index.get_or_insert_with(|| ChunkIndex::build(&graph));
    for ev in chunk_events.read() {
        let chunk = ev.0;
        let mut geom = ChunkGeometry::new(chunk);
        if let Some(nodes) = chunk_index.nodes.get(&chunk) {
            for &node in nodes {
                let crosswalk_mesh = assets.crosswalk_mesh(&graph, node, &mut meshes);
                spawn_intersection(
                    &mut commands,
                    &assets,
                    &graph,
                    node,
                    chunk,
                    crosswalk_mesh,
                    &mut geom,
                );
            }
        }
        if let Some(edges) = chunk_index.edges.get(&chunk) {
            for &edge in edges {
                spawn_edge(&graph, edge, &mut geom);
            }
        }
        if let Some(blocks) = chunk_index.blocks.get(&chunk) {
            for &(ix, iz) in blocks {
                spawn_block(&mut geom, ix, iz);
            }
        }
        spawn_chunk_geometry(&mut commands, &assets, &mut meshes, chunk, geom);
    }
}

/// Updates signal light visuals from `RoadGraph::signal`.
pub fn signal_light_system(
    time: Res<Time>,
    clock: Res<SignalClockOffset>,
    graph: Res<RoadGraph>,
    assets: Option<Res<WorldAssets>>,
    mut lamps: Query<(&SignalLamp, &mut MeshMaterial3d<StandardMaterial>)>,
) {
    let Some(assets) = assets else {
        return;
    };
    let t = clock.signal_time(time.elapsed_secs_f64());
    for (lamp, mut material) in &mut lamps {
        let signal = graph.signal(lamp.node, lamp.axis, t);
        let wanted = assets.signal_material(signal);
        if material.0 != *wanted {
            material.0 = wanted.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk_bounds;
    use bevy::mesh::VertexAttributeValues;
    use std::collections::HashSet;

    #[test]
    fn nodes_edges_and_blocks_partition_into_chunks() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let (min, max) = graph.bounds();
        let cmin = chunk_of(Vec3::new(min.x, 0., min.y));
        let cmax = chunk_of(Vec3::new(max.x, 0., max.y));
        let mut seen_nodes = HashSet::new();
        let mut seen_edges = HashSet::new();
        let mut seen_blocks = HashSet::new();

        for cz in cmin.y..=cmax.y {
            for cx in cmin.x..=cmax.x {
                let chunk = IVec2::new(cx, cz);
                for node in 0..graph.nodes.len() {
                    if chunk_for_node(&graph, node) == chunk {
                        assert!(seen_nodes.insert(node), "node {node} assigned twice");
                    }
                }
                for edge in 0..graph.edges.len() {
                    if chunk_for_edge(&graph, edge) == chunk {
                        assert!(seen_edges.insert(edge), "edge {edge} assigned twice");
                    }
                }
                for iz in 0..GRID - 1 {
                    for ix in 0..GRID - 1 {
                        if chunk_for_block(ix, iz) == chunk {
                            assert!(
                                seen_blocks.insert((ix, iz)),
                                "block {ix},{iz} assigned twice"
                            );
                        }
                    }
                }
            }
        }

        assert_eq!(seen_nodes.len(), graph.nodes.len());
        assert_eq!(seen_edges.len(), graph.edges.len());
        assert_eq!(seen_blocks.len(), (GRID - 1) * (GRID - 1));
    }

    #[test]
    fn block_centers_match_their_four_intersections() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        for iz in 0..GRID - 1 {
            for ix in 0..GRID - 1 {
                let corners = [
                    graph.nodes[iz * GRID + ix],
                    graph.nodes[iz * GRID + ix + 1],
                    graph.nodes[(iz + 1) * GRID + ix],
                    graph.nodes[(iz + 1) * GRID + ix + 1],
                ];
                let avg = corners.iter().copied().sum::<Vec3>() * 0.25;
                let center = block_center(ix, iz);
                assert!((avg.xz() - center.xz()).length() < 1e-4);
            }
        }
    }

    #[test]
    fn block_plans_are_deterministic_inside_the_block() {
        let mut parks = 0;
        let mut urban = 0;
        let mut styles = HashSet::new();
        let mut min_height = f32::MAX;
        let mut max_height = f32::MIN;
        let buildable = BLOCK * 0.5 - ROAD_HALF_WIDTH - SIDEWALK_WIDTH;

        for iz in 0..GRID - 1 {
            for ix in 0..GRID - 1 {
                let plan = plan_block(ix, iz);
                assert_eq!(plan, plan_block(ix, iz), "plan for {ix},{iz} changed");
                let center = block_center(ix, iz).xz();
                assert!((plan.center - center).length() < 1e-4);
                if plan.park {
                    parks += 1;
                    assert!(plan.buildings.is_empty());
                    continue;
                }
                urban += 1;
                assert!(
                    (2..=6).contains(&plan.buildings.len()),
                    "block {ix},{iz} has {} buildings",
                    plan.buildings.len()
                );
                for b in &plan.buildings {
                    assert!(b.width >= MIN_PARCEL && b.depth >= MIN_PARCEL);
                    assert!(b.center.x - b.width * 0.5 >= center.x - buildable - 1e-3);
                    assert!(b.center.x + b.width * 0.5 <= center.x + buildable + 1e-3);
                    assert!(b.center.y - b.depth * 0.5 >= center.y - buildable - 1e-3);
                    assert!(b.center.y + b.depth * 0.5 <= center.y + buildable + 1e-3);
                    assert!((8.0..=90.0).contains(&b.height));
                    assert!(b.style < BUILDING_STYLE_COUNT);
                    styles.insert(b.style);
                    min_height = min_height.min(b.height);
                    max_height = max_height.max(b.height);
                }
                for i in 0..plan.buildings.len() {
                    for j in i + 1..plan.buildings.len() {
                        let a = plan.buildings[i];
                        let b = plan.buildings[j];
                        let overlap_x =
                            (a.center.x - b.center.x).abs() < (a.width + b.width) * 0.5 - 1e-3;
                        let overlap_z =
                            (a.center.y - b.center.y).abs() < (a.depth + b.depth) * 0.5 - 1e-3;
                        assert!(!(overlap_x && overlap_z), "buildings overlap in {ix},{iz}");
                    }
                }
            }
        }

        assert!(parks > 0, "expected some park blocks");
        assert!(urban > 0);
        assert!(
            max_height - min_height > 30.,
            "building heights should vary ({min_height}..{max_height})"
        );
        assert!(styles.len() >= 5, "expected varied building colors");
    }

    #[test]
    fn interior_intersections_have_four_signal_plans() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let corner = ROAD_HALF_WIDTH + SIDEWALK_WIDTH * 0.5;
        let mut lamp_count = 0;
        for node in 0..graph.nodes.len() {
            let plans = signal_plans_for_node(&graph, node);
            let interior = graph.node_edges[node].len() == 4;
            if !interior {
                assert!(plans.is_empty());
                continue;
            }
            assert_eq!(plans.len(), 4);
            let mut axes_x = 0;
            let mut axes_z = 0;
            for plan in &plans {
                assert_eq!(plan.node, node);
                match plan.axis {
                    RoadAxis::X => axes_x += 1,
                    RoadAxis::Z => axes_z += 1,
                }
                // The pole base is on the sidewalk at the corner: 8 m along and
                // 8 m to the right of the approaching traffic direction.
                let offset = plan.base.xz() - graph.nodes[node].xz();
                assert!((offset.dot(plan.dir.xz()) + corner).abs() < 1e-3);
                let right = plan.dir.cross(Vec3::Y);
                assert!((offset.dot(right.xz()) - corner).abs() < 1e-3);
                lamp_count += 1;
            }
            assert_eq!(axes_x, 2);
            assert_eq!(axes_z, 2);
            for i in 0..plans.len() {
                for j in i + 1..plans.len() {
                    assert!(plans[i].base.distance(plans[j].base) > 1.);
                }
            }
        }
        assert_eq!(lamp_count, (GRID - 2) * (GRID - 2) * 4);
    }

    #[test]
    fn stop_lines_align_with_lanes_and_clear_npc_bumper() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let lane_len = crate::LANE_LENGTH;
        // Mirrors world/src/traffic.rs: NPC car length 4.4 m; stopped car centre
        // is lane_end - 2.7 m, so its front bumper is lane_end - 0.5 m.
        const NPC_HALF_LENGTH: f32 = 2.2;
        const NPC_STOP_MARGIN: f32 = NPC_HALF_LENGTH + 0.5;
        let car_center_progress = lane_len - NPC_STOP_MARGIN;
        let bumper_progress = car_center_progress + NPC_HALF_LENGTH;
        assert!((bumper_progress - (lane_len - 0.5)).abs() < 1e-5);

        for edge_idx in 0..graph.edges.len() {
            let e = graph.edges[edge_idx];
            for from in [e.a, e.b] {
                let plan = stop_line_plan(&graph, edge_idx, from);
                let to = graph.other(edge_idx, from);
                let from_p = graph.nodes[from];
                let to_p = graph.nodes[to];
                let dir = (to_p - from_p).normalize();
                let right = dir.cross(Vec3::Y);

                // Lateral center sits on the lane centre, not the road half-width.
                let rel = plan.center - to_p;
                assert!(
                    (rel.dot(right) - LANE_OFFSET).abs() < 1e-4,
                    "stop line lateral offset on edge {edge_idx}"
                );

                // The near edge (facing the approaching car) must be ahead of the
                // NPC bumper, and the far edge must not cross the lane end.
                let lane_start = from_p + dir * STOP_LINE_OFFSET + right * LANE_OFFSET;
                let progress = |p: Vec3| (p - lane_start).dot(dir);
                let center_progress = progress(plan.center);
                assert!((center_progress - (lane_len - STOP_LINE_SETBACK)).abs() < 1e-4);
                assert!(center_progress > car_center_progress);
                let near_progress = center_progress - STOP_LINE_THICKNESS * 0.5;
                let far_progress = center_progress + STOP_LINE_THICKNESS * 0.5;
                assert!(
                    near_progress > bumper_progress + 1e-3,
                    "edge {edge_idx}: stop line near edge {near_progress} is not ahead of bumper {bumper_progress}"
                );
                assert!(far_progress <= lane_len + 1e-4);

                // The painted stripe stays inside the right-hand lane and never
                // crosses the yellow center line.
                let lateral_half = STOP_LINE_LENGTH * 0.5;
                assert!(LANE_OFFSET - lateral_half > 0.);
                assert!(LANE_OFFSET + lateral_half < ROAD_HALF_WIDTH);

                match e.axis {
                    RoadAxis::X => {
                        assert!((plan.size.x - STOP_LINE_THICKNESS).abs() < 1e-5);
                        assert!((plan.size.y - STOP_LINE_LENGTH).abs() < 1e-5);
                    }
                    RoadAxis::Z => {
                        assert!((plan.size.x - STOP_LINE_LENGTH).abs() < 1e-5);
                        assert!((plan.size.y - STOP_LINE_THICKNESS).abs() < 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn crosswalks_have_one_arm_per_edge_and_stay_off_the_intersection() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let pitch = CROSSWALK_BAR_WIDTH + CROSSWALK_BAR_GAP;
        let bars_per_arm = ((2. * ROAD_HALF_WIDTH + CROSSWALK_BAR_GAP) / pitch).floor() as usize;
        assert!(bars_per_arm > 0);
        let marking_y = MARKING_TOP - FLAT_THICKNESS * 0.5;
        let crosswalk_near = SIDEWALK_CENTER - CROSSWALK_WIDTH * 0.5;
        let crosswalk_far = SIDEWALK_CENTER + CROSSWALK_WIDTH * 0.5;
        // Crosswalk ends before the stop line and does not enter the intersection box.
        assert!(crosswalk_far < STOP_LINE_OFFSET, "crosswalk overlaps stop line");
        assert!(crosswalk_near >= ROAD_HALF_WIDTH, "crosswalk enters intersection box");

        for node in 0..graph.nodes.len() {
            let p = graph.nodes[node];
            let arms = graph.node_edges[node].len();
            let bars = crosswalk_bars(&graph, node);
            assert_eq!(bars.len(), arms * bars_per_arm, "node {node}");

            for &edge_idx in &graph.node_edges[node] {
                let e = graph.edges[edge_idx];
                let other = graph.other(edge_idx, node);
                let dir = (graph.nodes[other] - p).normalize();
                let right = dir.cross(Vec3::Y);
                let along_size = CROSSWALK_WIDTH;
                let across_size = CROSSWALK_BAR_WIDTH;
                let arm: Vec<CrosswalkBar> = bars
                    .iter()
                    .copied()
                    .filter(|b| {
                        let rel = b.center - p;
                        rel.dot(dir) > ROAD_HALF_WIDTH && rel.dot(right).abs() < ROAD_HALF_WIDTH
                    })
                    .collect();
                assert_eq!(arm.len(), bars_per_arm, "node {node} edge {edge_idx}");

                let mut laterals = Vec::with_capacity(arm.len());
                for b in &arm {
                    let rel = b.center - p;
                    // Bar centers sit on the crosswalk centerline, SIDEWALK_CENTER from node.
                    assert!((rel.dot(dir) - SIDEWALK_CENTER).abs() < 1e-4);
                    // The crosswalk ends before the stop line and clears the intersection box.
                    let near = rel.dot(dir) - along_size * 0.5;
                    let far = rel.dot(dir) + along_size * 0.5;
                    assert!(near >= ROAD_HALF_WIDTH - 1e-4);
                    assert!(far <= STOP_LINE_OFFSET + 1e-4);
                    // Bars stay inside the road width across it.
                    let lateral = rel.dot(right);
                    assert!(lateral.abs() + across_size * 0.5 <= ROAD_HALF_WIDTH + 1e-4);
                    laterals.push(lateral);

                    // Bar footprint and marking height match the shared bar meshes.
                    assert!((b.center.y - marking_y).abs() < 1e-5);
                    match e.axis {
                        RoadAxis::X => {
                            assert!((b.size.x - CROSSWALK_WIDTH).abs() < 1e-5);
                            assert!((b.size.y - CROSSWALK_BAR_WIDTH).abs() < 1e-5);
                        }
                        RoadAxis::Z => {
                            assert!((b.size.x - CROSSWALK_BAR_WIDTH).abs() < 1e-5);
                            assert!((b.size.y - CROSSWALK_WIDTH).abs() < 1e-5);
                        }
                    }
                }

                laterals.sort_by(f32::total_cmp);
                for pair in laterals.windows(2) {
                    let gap = pair[1] - pair[0] - CROSSWALK_BAR_WIDTH;
                    assert!((gap - CROSSWALK_BAR_GAP).abs() < 1e-4, "bar gap on node {node}");
                }
                // The bar row is symmetric about the road centerline.
                let mean = laterals.iter().sum::<f32>() / laterals.len() as f32;
                assert!(mean.abs() < 1e-4);
            }
        }
    }

    #[test]
    fn merged_crosswalk_mesh_has_24_vertices_per_bar_for_an_interior_node() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let node = GRID + 1;
        assert_eq!(graph.node_edges[node].len(), 4, "expected an interior node");
        let origin = graph.nodes[node];
        let bars = crosswalk_bars(&graph, node);
        assert_eq!(bars.len(), 48);

        let mesh = crosswalk_mesh(&bars, origin);
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() {
            VertexAttributeValues::Float32x3(v) => v,
            other => panic!("unexpected positions: {other:?}"),
        };
        let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() {
            VertexAttributeValues::Float32x3(v) => v,
            other => panic!("unexpected normals: {other:?}"),
        };
        assert_eq!(positions.len(), bars.len() * 24);
        assert_eq!(normals.len(), bars.len() * 24);
        assert_eq!(mesh.indices().unwrap().len(), bars.len() * 36);

        // Each 24-vertex block is one bar: face 0 is the +Y top face, and the
        // local extents place the bar exactly at its world center and size.
        for (i, bar) in bars.iter().enumerate() {
            let base = i * 24;
            let local_center = bar.center - origin;
            let half = Vec3::new(
                bar.size.x * 0.5,
                FLAT_THICKNESS * 0.5,
                bar.size.y * 0.5,
            );
            for k in 0..4 {
                let p = Vec3::from(positions[base + k]);
                assert_eq!(normals[base + k], [0., 1., 0.]);
                assert!(((p.x - local_center.x).abs() - half.x).abs() < 1e-5);
                assert!(((p.z - local_center.z).abs() - half.z).abs() < 1e-5);
                let world_top = origin.y + p.y;
                assert!((world_top - MARKING_TOP).abs() < 1e-5);
            }
        }
        // Indices stay inside the merged vertex buffer and cover whole triangles.
        if let Some(Indices::U32(idx)) = mesh.indices() {
            assert_eq!(idx.len() % 3, 0);
            assert!(idx.iter().all(|&v| (v as usize) < positions.len()));
        } else {
            panic!("expected U32 indices");
        }
    }

    #[test]
    fn crosswalk_arm_sets_group_nodes_with_identical_layouts() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let interior_a = GRID + 1;
        let interior_b = 2 * GRID + 2;
        assert_eq!(
            crosswalk_arm_set(&graph, interior_a),
            crosswalk_arm_set(&graph, interior_b)
        );
        assert_ne!(crosswalk_arm_set(&graph, 0), crosswalk_arm_set(&graph, interior_a));

        let relative = |node: usize| {
            let p = graph.nodes[node];
            let mut layout: Vec<(Vec2, Vec2)> = crosswalk_bars(&graph, node)
                .iter()
                .map(|b| ((b.center - p).xz(), b.size))
                .collect();
            layout.sort_by(|a, b| {
                a.0.x.total_cmp(&b.0.x)
                    .then(a.0.y.total_cmp(&b.0.y))
                    .then(a.1.x.total_cmp(&b.1.x))
            });
            layout
        };
        assert_eq!(relative(interior_a), relative(interior_b));
    }

    #[test]
    fn center_line_stops_at_lane_ends_before_crosswalks() {
        // The center line is spawned with length LANE_LENGTH centered on the edge
        // midpoint, so each end lands STOP_LINE_OFFSET from the node: at the stop
        // line and clear of the crosswalk.
        let half = LANE_LENGTH * 0.5;
        let lane_end_offset = BLOCK * 0.5 - half;
        assert!((lane_end_offset - STOP_LINE_OFFSET).abs() < 1e-4);
        assert!(lane_end_offset > SIDEWALK_CENTER + CROSSWALK_WIDTH * 0.5);
    }

    #[test]
    fn blocks_and_road_segments_do_not_straddle_chunk_boundaries() {
        let graph = RoadGraph::grid(GRID, BLOCK);
        let buildable = BLOCK * 0.5 - ROAD_HALF_WIDTH - SIDEWALK_WIDTH;
        let eps = 1e-3;
        let mut boundary_aligned_edges = 0usize;
        let mut interior_edges = 0usize;

        // Blocks: the buildable area (and every building footprint) lies strictly
        // inside the chunk owning the block center. No block is cut by a boundary.
        for iz in 0..GRID - 1 {
            for ix in 0..GRID - 1 {
                let chunk = chunk_for_block(ix, iz);
                let (cmin, cmax) = chunk_bounds(chunk);
                let center = block_center(ix, iz).xz();
                assert!(
                    center.x - buildable > cmin.x + eps && center.x + buildable < cmax.x - eps,
                    "block {ix},{iz} crosses a vertical chunk boundary"
                );
                assert!(
                    center.y - buildable > cmin.y + eps && center.y + buildable < cmax.y - eps,
                    "block {ix},{iz} crosses a horizontal chunk boundary"
                );
                let plan = plan_block(ix, iz);
                for b in &plan.buildings {
                    assert!(b.center.x - b.width * 0.5 > cmin.x + eps);
                    assert!(b.center.x + b.width * 0.5 < cmax.x - eps);
                    assert!(b.center.y - b.depth * 0.5 > cmin.y + eps);
                    assert!(b.center.y + b.depth * 0.5 < cmax.y - eps);
                }
            }
        }

        // Road segments: each edge's longitudinal span (intersection edge to
        // intersection edge) stays inside the chunk owning its midpoint, so no
        // boundary cuts a segment across its length. Transversely, a segment
        // either fits wholly in its chunk or its centerline lies exactly on one
        // chunk boundary (GRID = 25 puts every other road row/column on a
        // boundary, shared symmetrically by the two adjacent chunks).
        let road_half_len = (BLOCK - 2. * ROAD_HALF_WIDTH) * 0.5;
        let road_half_width = ROAD_HALF_WIDTH + SIDEWALK_WIDTH;
        for edge_idx in 0..graph.edges.len() {
            let e = graph.edges[edge_idx];
            let chunk = chunk_for_edge(&graph, edge_idx);
            let (cmin, cmax) = chunk_bounds(chunk);
            let mid = (graph.nodes[e.a] + graph.nodes[e.b]) * 0.5;
            match e.axis {
                RoadAxis::X => {
                    assert!(
                        mid.x - road_half_len > cmin.x + eps
                            && mid.x + road_half_len < cmax.x - eps,
                        "edge {edge_idx} crosses a vertical chunk boundary lengthwise"
                    );
                    let on_boundary = (mid.z - cmin.y).abs() < eps || (mid.z - cmax.y).abs() < eps;
                    if on_boundary {
                        boundary_aligned_edges += 1;
                    } else {
                        interior_edges += 1;
                        assert!(
                            mid.z - road_half_width > cmin.y + eps
                                && mid.z + road_half_width < cmax.y - eps,
                            "edge {edge_idx} crosses a horizontal chunk boundary"
                        );
                    }
                }
                RoadAxis::Z => {
                    assert!(
                        mid.z - road_half_len > cmin.y + eps
                            && mid.z + road_half_len < cmax.y - eps,
                        "edge {edge_idx} crosses a horizontal chunk boundary lengthwise"
                    );
                    let on_boundary = (mid.x - cmin.x).abs() < eps || (mid.x - cmax.x).abs() < eps;
                    if on_boundary {
                        boundary_aligned_edges += 1;
                    } else {
                        interior_edges += 1;
                        assert!(
                            mid.x - road_half_width > cmin.x + eps
                                && mid.x + road_half_width < cmax.x - eps,
                            "edge {edge_idx} crosses a vertical chunk boundary"
                        );
                    }
                }
            }
        }
        assert!(interior_edges > 0);
        // GRID = 25 has 13 road rows/columns on chunk boundaries, each with
        // GRID - 1 segments.
        assert_eq!(boundary_aligned_edges, 13 * (GRID - 1) * 2);
    }
}
