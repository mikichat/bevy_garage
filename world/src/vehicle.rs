// NPC·탈취 차량의 차종(세단·SUV·버스·화물차 등) 치수와 차종별 외형 메시를 만드는 모듈
use bevy::prelude::*;

/// Vehicle body type. Stored as a component on every NPC car and on a physical
/// car created by hijacking an NPC (the player's original car has none).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VehicleKind {
    Sedan,
    Hatchback,
    Suv,
    Van,
    Bus,
    Truck,
}

/// Outer body size in metres. Length along local +Z (forward), width along X,
/// height from the ground to the roof top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleDims {
    pub length: f32,
    pub width: f32,
    pub height: f32,
}

impl VehicleDims {
    pub fn half_length(&self) -> f32 {
        self.length * 0.5
    }
}

/// Positions and size of a kind's wheels in its visual frame: ground plane
/// y = 0, forward +Z, centred on X. The NPC visual mesh and the physical
/// (hijacked) car both derive their wheels from this table so they line up
/// at the moment of hijacking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelLayout {
    /// Z of the front axle (relative to the vehicle origin).
    pub front_z: f32,
    /// Z of each rear axle; the Truck has two rear axles.
    pub rear_z: &'static [f32],
    /// Distance from the centreline to each wheel's centre.
    pub half_track: f32,
    /// Wheel radius in metres.
    pub radius: f32,
    /// Wheel width (thickness along X) in metres.
    pub width: f32,
}

impl WheelLayout {
    /// Z of the single rear axle on the 4-wheel physical car: the midpoint of
    /// all visual rear axles (identical to the only axle for single-axle kinds).
    pub fn physical_rear_z(&self) -> f32 {
        let sum: f32 = self.rear_z.iter().sum();
        sum / self.rear_z.len() as f32
    }
}

impl VehicleKind {
    pub const ALL: [VehicleKind; 6] = [
        VehicleKind::Sedan,
        VehicleKind::Hatchback,
        VehicleKind::Suv,
        VehicleKind::Van,
        VehicleKind::Bus,
        VehicleKind::Truck,
    ];

    pub fn dims(self) -> VehicleDims {
        let (length, width, height) = match self {
            VehicleKind::Sedan => (4.6, 1.8, 1.45),
            VehicleKind::Hatchback => (3.9, 1.75, 1.5),
            VehicleKind::Suv => (4.8, 1.95, 1.8),
            VehicleKind::Van => (5.2, 2.0, 2.3),
            VehicleKind::Bus => (11.5, 2.5, 3.2),
            VehicleKind::Truck => (7.5, 2.4, 3.0),
        };
        VehicleDims {
            length,
            width,
            height,
        }
    }

    /// Wheel centres, radius and width for this kind. Both the visual wheels
    /// and the hijacked physical car's wheel mounts use these values.
    pub fn wheel_layout(self) -> WheelLayout {
        let (front_z, rear_z, radius, width): (f32, &'static [f32], f32, f32) = match self {
            VehicleKind::Sedan => (1.40, &[-1.45], 0.33, 0.22),
            VehicleKind::Hatchback => (1.15, &[-1.25], 0.31, 0.20),
            VehicleKind::Suv => (1.45, &[-1.48], 0.39, 0.24),
            VehicleKind::Van => (1.65, &[-1.70], 0.40, 0.24),
            VehicleKind::Bus => (3.60, &[-3.40], 0.50, 0.30),
            VehicleKind::Truck => (2.35, &[-1.35, -2.55], 0.48, 0.30),
        };
        // Keep each wheel's outer face 0.02 m inside the body width, matching
        // the rule the visual mesh used before the table existed.
        let half_track = self.dims().width * 0.5 - width * 0.5 - 0.02;
        WheelLayout {
            front_z,
            rear_z,
            half_track,
            radius,
            width,
        }
    }

    /// Relative spawn frequency among NPC cars.
    pub fn spawn_weight(self) -> u32 {
        match self {
            VehicleKind::Sedan => 35,
            VehicleKind::Hatchback => 20,
            VehicleKind::Suv => 20,
            VehicleKind::Van => 10,
            VehicleKind::Bus => 6,
            VehicleKind::Truck => 9,
        }
    }

    /// NPC cruising speed range (min, max) in m/s.
    pub fn cruise_range(self) -> (f32, f32) {
        match self {
            VehicleKind::Sedan | VehicleKind::Hatchback => (11.0, 14.0),
            VehicleKind::Suv => (10.5, 13.5),
            VehicleKind::Van => (10.0, 12.5),
            VehicleKind::Bus => (8.5, 10.5),
            VehicleKind::Truck => (9.0, 11.0),
        }
    }

    /// Mass in kg used when the kind becomes a physical (hijacked) car.
    pub fn mass(self) -> f32 {
        match self {
            VehicleKind::Sedan => 1300.,
            VehicleKind::Hatchback => 1100.,
            VehicleKind::Suv => 1900.,
            VehicleKind::Van => 2300.,
            VehicleKind::Bus => 11000.,
            VehicleKind::Truck => 7000.,
        }
    }

    /// Picks a kind from a uniform sample `roll` in `[0, 1)` by `spawn_weight`.
    pub fn from_roll(roll: f32) -> VehicleKind {
        let total: u32 = Self::ALL.iter().map(|k| k.spawn_weight()).sum();
        let mut target = roll.clamp(0., 0.999_999) * total as f32;
        for kind in Self::ALL {
            let w = kind.spawn_weight() as f32;
            if target < w {
                return kind;
            }
            target -= w;
        }
        VehicleKind::Sedan
    }
}

/// Selectable body paint colors (`color_index` is taken modulo this).
pub const BODY_COLORS: [&str; 8] = [
    "c0392b", "2e86de", "ecf0f1", "2d3436", "27ae60", "f39c12", "8e44ad", "16a085",
];

/// Buses ignore `color_index` and always use this body paint.
const BUS_PAINT_INDEX: usize = 1;

/// Material groups merged into one mesh (and one child entity) per vehicle.
const PART_BODY: usize = 0;
const PART_GLASS: usize = 1;
const PART_TRIM: usize = 2;
const PART_HEADLIGHT: usize = 3;
const PART_TAILLIGHT: usize = 4;
const PART_WHEEL: usize = 5;
const PART_CARGO: usize = 6;
const PART_SIGN: usize = 7;
const PART_COUNT: usize = 8;

/// Merged meshes of one vehicle kind, one per spawned child part.
#[derive(Clone)]
struct KindMeshes {
    body: Handle<Mesh>,
    glass: Handle<Mesh>,
    trim: Handle<Mesh>,
    headlight: Handle<Mesh>,
    taillight: Handle<Mesh>,
    wheels: Option<Handle<Mesh>>,
    cargo: Option<Handle<Mesh>>,
    sign: Option<Handle<Mesh>>,
}

/// Shared mesh/material handles for every vehicle kind, built once.
#[derive(Resource, Clone)]
pub struct VehicleModels {
    kinds: Vec<(VehicleKind, KindMeshes)>,
    body_colors: Vec<Handle<StandardMaterial>>,
    glass_material: Handle<StandardMaterial>,
    trim_material: Handle<StandardMaterial>,
    tire_material: Handle<StandardMaterial>,
    headlight_material: Handle<StandardMaterial>,
    taillight_material: Handle<StandardMaterial>,
    sign_material: Handle<StandardMaterial>,
    cargo_material: Handle<StandardMaterial>,
    /// Real car scenes once their GLBs are loaded. `None` uses the box meshes above, which
    /// is also what headless apps get because they never load assets.
    pub(crate) real: Option<crate::npc_models::NpcModelAssets>,
}

impl VehicleModels {
    pub fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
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
        let glass_material = materials.add(StandardMaterial {
            base_color: Srgba::hex("16222c").unwrap().into(),
            perceptual_roughness: 0.12,
            metallic: 0.55,
            ..default()
        });
        let trim_material = materials.add(StandardMaterial {
            base_color: Srgba::hex("1c1e22").unwrap().into(),
            perceptual_roughness: 0.8,
            metallic: 0.15,
            ..default()
        });
        let tire_material = materials.add(StandardMaterial {
            base_color: Srgba::hex("0b0b0c").unwrap().into(),
            perceptual_roughness: 0.92,
            ..default()
        });
        let headlight_material = materials.add(StandardMaterial {
            base_color: Color::srgb(1., 0.96, 0.86),
            emissive: LinearRgba::rgb(2.4, 2.2, 1.8),
            perceptual_roughness: 0.3,
            ..default()
        });
        let taillight_material = materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.08, 0.05),
            emissive: LinearRgba::rgb(2.6, 0.18, 0.12),
            perceptual_roughness: 0.3,
            ..default()
        });
        let sign_material = materials.add(StandardMaterial {
            base_color: Color::srgb(0.25, 0.2, 0.08),
            emissive: LinearRgba::rgb(3., 2., 0.45),
            perceptual_roughness: 0.4,
            ..default()
        });
        let cargo_material = materials.add(StandardMaterial {
            base_color: Srgba::hex("d6d9dd").unwrap().into(),
            perceptual_roughness: 0.7,
            metallic: 0.15,
            ..default()
        });
        let kinds = VehicleKind::ALL
            .iter()
            .map(|&kind| {
                let mut parts = build_kind_parts(kind).into_iter();
                let body = take_part_mesh(&mut parts, meshes).expect("vehicle body mesh");
                let glass = take_part_mesh(&mut parts, meshes).expect("vehicle glass mesh");
                let trim = take_part_mesh(&mut parts, meshes).expect("vehicle trim mesh");
                let headlight = take_part_mesh(&mut parts, meshes).expect("vehicle headlight mesh");
                let taillight = take_part_mesh(&mut parts, meshes).expect("vehicle taillight mesh");
                let wheels = take_part_mesh(&mut parts, meshes);
                let cargo = take_part_mesh(&mut parts, meshes);
                let sign = take_part_mesh(&mut parts, meshes);
                (
                    kind,
                    KindMeshes {
                        body,
                        glass,
                        trim,
                        headlight,
                        taillight,
                        wheels,
                        cargo,
                        sign,
                    },
                )
            })
            .collect();
        Self {
            kinds,
            body_colors,
            glass_material,
            trim_material,
            tire_material,
            headlight_material,
            taillight_material,
            sign_material,
            cargo_material,
            real: None,
        }
    }

    /// Number of selectable body paint colors (`color_index` is taken modulo this).
    pub fn color_count(&self) -> usize {
        self.body_colors.len()
    }

    /// The same models with the real car scenes switched off, so cars use the box meshes.
    pub fn capsule_only(&self) -> Self {
        Self {
            real: None,
            ..self.clone()
        }
    }

    fn meshes_for(&self, kind: VehicleKind) -> &KindMeshes {
        self.kinds
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, meshes)| meshes)
            .expect("every VehicleKind has cached meshes")
    }
}

fn take_part_mesh(
    parts: &mut std::array::IntoIter<Vec<Mesh>, PART_COUNT>,
    meshes: &mut Assets<Mesh>,
) -> Option<Handle<Mesh>> {
    parts.next().and_then(merge_parts).map(|m| meshes.add(m))
}

/// Merges all parts of one material group into a single mesh.
fn merge_parts(parts: Vec<Mesh>) -> Option<Mesh> {
    let mut iter = parts.into_iter();
    let mut merged = iter.next()?;
    for part in iter {
        assert!(
            merged.merge(&part).is_ok(),
            "vehicle part meshes must share the same vertex layout"
        );
    }
    Some(merged)
}

/// Accumulates boxes and wheel cylinders per material group for one kind.
struct PartBuilder {
    parts: [Vec<Mesh>; PART_COUNT],
}

impl PartBuilder {
    fn new() -> Self {
        Self {
            parts: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Adds an axis-aligned box spanning the given local coordinate ranges.
    fn block(&mut self, part: usize, x: (f32, f32), y: (f32, f32), z: (f32, f32)) {
        let center = Vec3::new((x.0 + x.1) * 0.5, (y.0 + y.1) * 0.5, (z.0 + z.1) * 0.5);
        let size = Vec3::new(x.1 - x.0, y.1 - y.0, z.1 - z.0);
        assert!(
            size.min_element() > 0.,
            "vehicle part must have positive size"
        );
        let mesh = Mesh::from(Cuboid::new(size.x, size.y, size.z))
            .transformed_by(Transform::from_xyz(center.x, center.y, center.z));
        self.parts[part].push(mesh);
    }

    /// Adds a left/right mirrored pair of boxes.
    fn mirrored_pair(
        &mut self,
        part: usize,
        inner_x: f32,
        outer_x: f32,
        y: (f32, f32),
        z: (f32, f32),
    ) {
        self.block(part, (inner_x, outer_x), y, z);
        self.block(part, (-outer_x, -inner_x), y, z);
    }

    /// Adds a left/right pair of wheels per axle from `layout`, resting on y = 0.
    fn axle_wheels(&mut self, layout: &WheelLayout) {
        let axles_z = std::iter::once(layout.front_z).chain(layout.rear_z.iter().copied());
        for z in axles_z {
            for side in [-1., 1.] {
                let mesh = Mesh::from(Cylinder::new(layout.radius, layout.width)).transformed_by(
                    Transform::from_xyz(side * layout.half_track, layout.radius, z)
                        .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                );
                self.parts[PART_WHEEL].push(mesh);
            }
        }
    }
}

/// Builds the local-space geometry of one kind, split by material group.
/// Ground plane is y = 0, forward is +Z, and every part stays inside `dims()`.
fn build_kind_parts(kind: VehicleKind) -> [Vec<Mesh>; PART_COUNT] {
    let d = kind.dims();
    let w = d.width * 0.5;
    let l = d.length * 0.5;
    let mut b = PartBuilder::new();
    match kind {
        VehicleKind::Sedan => {
            // Lower body with a hood in front and a trunk shelf behind the cabin.
            b.block(
                PART_BODY,
                (-(w - 0.01), w - 0.01),
                (0.30, 0.86),
                (-(l - 0.05), l - 0.05),
            );
            b.block(PART_BODY, (-0.80, 0.80), (0.86, 1.42), (-1.05, 0.75));
            b.block(PART_BODY, (-0.86, 0.86), (0.86, 0.92), (-(l - 0.08), -1.10));
            b.block(PART_BODY, (-0.86, 0.86), (0.86, 0.90), (0.80, l - 0.10));
            b.block(PART_GLASS, (-0.815, 0.815), (0.98, 1.34), (-1.07, 0.77));
            b.block(PART_TRIM, (-w, w), (0.26, 0.40), (-(l - 0.04), l - 0.04));
            b.block(PART_TRIM, (-w, w), (0.32, 0.56), (2.20, l));
            b.block(PART_TRIM, (-w, w), (0.32, 0.56), (-l, -2.20));
            b.mirrored_pair(PART_HEADLIGHT, 0.45, 0.75, (0.60, 0.74), (2.22, l - 0.01));
            b.mirrored_pair(
                PART_TAILLIGHT,
                0.46,
                0.78,
                (0.64, 0.78),
                (-(l - 0.01), -2.22),
            );
        }
        VehicleKind::Hatchback => {
            // Short body with the cabin carried all the way to the rear.
            b.block(
                PART_BODY,
                (-(w - 0.01), w - 0.01),
                (0.30, 0.88),
                (-(l - 0.03), l - 0.03),
            );
            b.block(PART_BODY, (-0.79, 0.79), (0.88, 1.48), (-1.88, 0.55));
            b.block(PART_GLASS, (-0.805, 0.805), (0.99, 1.37), (-1.90, 0.57));
            b.block(PART_TRIM, (-w, w), (0.27, 0.39), (-(l - 0.02), l - 0.02));
            b.block(PART_TRIM, (-w, w), (0.32, 0.54), (1.83, l));
            b.block(PART_TRIM, (-w, w), (0.32, 0.54), (-l, -1.83));
            b.mirrored_pair(PART_HEADLIGHT, 0.42, 0.70, (0.64, 0.78), (1.88, l - 0.01));
            b.mirrored_pair(
                PART_TAILLIGHT,
                0.46,
                0.72,
                (0.68, 0.84),
                (-(l - 0.01), -1.88),
            );
        }
        VehicleKind::Suv => {
            b.block(
                PART_BODY,
                (-(w - 0.01), w - 0.01),
                (0.42, 1.04),
                (-2.35, 2.35),
            );
            b.block(PART_BODY, (-0.88, 0.88), (1.04, 1.72), (-2.05, 0.95));
            b.block(PART_GLASS, (-0.90, 0.90), (1.16, 1.58), (-2.07, 0.97));
            // Roof rack rails and cross bars.
            b.mirrored_pair(PART_TRIM, 0.66, 0.72, (1.71, 1.79), (-1.55, 0.45));
            b.block(PART_TRIM, (-0.72, 0.72), (1.73, 1.78), (-1.25, -1.19));
            b.block(PART_TRIM, (-0.72, 0.72), (1.73, 1.78), (0.05, 0.11));
            b.block(PART_TRIM, (-w, w), (0.38, 0.56), (-(l - 0.04), l - 0.04));
            b.block(PART_TRIM, (-w, w), (0.46, 0.72), (2.28, l));
            b.block(PART_TRIM, (-w, w), (0.46, 0.72), (-l, -2.28));
            b.mirrored_pair(PART_HEADLIGHT, 0.50, 0.82, (0.78, 0.94), (2.31, 2.37));
            b.mirrored_pair(PART_TAILLIGHT, 0.56, 0.84, (0.80, 0.98), (-2.37, -2.31));
        }
        VehicleKind::Van => {
            // Tall cargo box with a short low bonnet in front.
            b.block(PART_BODY, (-0.99, 0.99), (0.40, 2.26), (-2.55, 2.00));
            b.block(PART_BODY, (-0.96, 0.96), (0.40, 1.20), (1.95, 2.55));
            b.block(PART_GLASS, (-0.85, 0.85), (1.38, 2.03), (1.99, 2.04));
            b.mirrored_pair(PART_GLASS, 0.98, w, (1.45, 1.95), (-0.70, 1.50));
            b.block(
                PART_GLASS,
                (-0.70, 0.70),
                (1.50, 2.00),
                (-(l - 0.01), -2.54),
            );
            b.block(PART_TRIM, (-w, w), (0.40, 0.54), (-2.56, 2.12));
            b.block(PART_TRIM, (-w, w), (0.38, 0.64), (2.46, l));
            b.block(PART_TRIM, (-w, w), (0.38, 0.64), (-l, -2.46));
            b.mirrored_pair(PART_HEADLIGHT, 0.52, 0.84, (0.86, 1.02), (2.51, 2.57));
            b.mirrored_pair(PART_TAILLIGHT, 0.72, 0.92, (0.94, 1.24), (-2.59, -2.53));
        }
        VehicleKind::Bus => {
            // Long fixed-paint body with window strips, doors and a lit destination sign.
            b.block(
                PART_BODY,
                (-(w - 0.03), w - 0.03),
                (0.45, 3.15),
                (-(l - 0.05), l - 0.05),
            );
            b.mirrored_pair(PART_GLASS, 1.21, w, (1.82, 2.68), (-5.10, 4.90));
            b.block(PART_GLASS, (-1.05, 1.05), (1.65, 2.85), (5.68, 5.73));
            b.block(PART_GLASS, (-0.95, 0.95), (1.95, 2.75), (-5.73, -5.68));
            b.mirrored_pair(PART_GLASS, 1.21, w, (0.65, 2.40), (4.00, 5.10));
            b.block(PART_TRIM, (-1.24, 1.24), (0.43, 0.61), (-5.60, 5.60));
            b.block(PART_TRIM, (-1.24, 1.24), (0.40, 0.70), (5.61, l));
            b.block(PART_TRIM, (-1.24, 1.24), (0.40, 0.70), (-l, -5.61));
            b.block(PART_TRIM, (-0.70, 0.70), (3.11, 3.19), (-2.10, 0.10));
            b.mirrored_pair(PART_HEADLIGHT, 0.55, 0.87, (0.86, 1.04), (5.70, l));
            b.mirrored_pair(PART_TAILLIGHT, 0.81, 1.09, (0.92, 1.18), (-l, -5.70));
            #[allow(clippy::approx_constant)]
            b.block(PART_SIGN, (-0.90, 0.90), (2.86, 3.14), (5.68, 5.73));
        }
        VehicleKind::Truck => {
            // Painted driving cab up front, separate light-gray cargo box behind a gap.
            b.block(PART_BODY, (-1.18, 1.18), (0.55, 2.60), (1.75, 3.65));
            b.block(PART_CARGO, (-1.19, 1.19), (0.86, 2.95), (-3.70, 0.95));
            b.block(PART_GLASS, (-1.00, 1.00), (1.80, 2.50), (3.64, 3.68));
            b.mirrored_pair(PART_GLASS, 1.17, w, (1.85, 2.45), (2.15, 3.35));
            b.block(PART_TRIM, (-0.85, 0.85), (0.58, 0.86), (-3.55, 3.40));
            b.block(PART_TRIM, (-1.19, 1.19), (0.48, 0.78), (3.65, l));
            b.block(PART_TRIM, (-1.19, 1.19), (0.55, 0.75), (-l, -3.65));
            b.mirrored_pair(PART_HEADLIGHT, 0.52, 0.86, (0.96, 1.14), (3.66, 3.72));
            b.mirrored_pair(PART_TAILLIGHT, 0.68, 0.96, (1.08, 1.24), (-3.74, -3.68));
        }
    }
    b.axle_wheels(&kind.wheel_layout());
    b.parts
}

/// Builds the shared `VehicleModels` resource once at startup, so traffic and
/// hijack systems can take it as `Res<VehicleModels>`.
pub fn vehicle_models_start_system(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(VehicleModels::build(&mut meshes, &mut materials));
}

fn spawn_visual_part(
    commands: &mut Commands,
    root: Entity,
    mesh: &Handle<Mesh>,
    material: &Handle<StandardMaterial>,
) {
    commands.spawn((
        Mesh3d(mesh.clone()),
        MeshMaterial3d(material.clone()),
        Transform::IDENTITY,
        ChildOf(root),
    ));
}

/// Spawns the visual parts of `kind` as children of `parent`.
///
/// Visual frame: one child root at `(0, -ground_offset, 0)` relative to `parent`, so
/// the vehicle's ground contact plane is `ground_offset` below the parent origin;
/// the body is centered on X/Z, faces local +Z, and spans `kind.dims()`.
/// `with_wheels`: NPC cars draw their own wheels; a physical hijacked car passes
/// `false` because its physics wheels render themselves.
/// Returns the visual root entity.
pub fn spawn_vehicle_visual(
    commands: &mut Commands,
    parent: Entity,
    models: &VehicleModels,
    kind: VehicleKind,
    color_index: usize,
    ground_offset: f32,
    with_wheels: bool,
) -> Entity {
    if let Some(real) = &models.real {
        return crate::npc_models::spawn_car_model(
            commands,
            parent,
            real,
            kind,
            color_index,
            ground_offset,
            with_wheels,
        );
    }
    let root = commands
        .spawn((
            Name::new("vehicle-visual"),
            Transform::from_xyz(0., -ground_offset, 0.),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id();
    let parts = models.meshes_for(kind);
    let paint_index = match kind {
        VehicleKind::Bus => BUS_PAINT_INDEX % models.body_colors.len(),
        _ => color_index % models.body_colors.len(),
    };
    let paint = &models.body_colors[paint_index];
    spawn_visual_part(commands, root, &parts.body, paint);
    spawn_visual_part(commands, root, &parts.glass, &models.glass_material);
    spawn_visual_part(commands, root, &parts.trim, &models.trim_material);
    spawn_visual_part(commands, root, &parts.headlight, &models.headlight_material);
    spawn_visual_part(commands, root, &parts.taillight, &models.taillight_material);
    if let Some(cargo) = &parts.cargo {
        spawn_visual_part(commands, root, cargo, &models.cargo_material);
    }
    if let Some(sign) = &parts.sign {
        spawn_visual_part(commands, root, sign, &models.sign_material);
    }
    if with_wheels {
        if let Some(wheels) = &parts.wheels {
            spawn_visual_part(commands, root, wheels, &models.tire_material);
        }
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Parent height above the ground plane used by the spawn contract tests.
    const TEST_GROUND_OFFSET: f32 = 0.7;

    #[derive(Resource)]
    struct SpawnRequest {
        parent: Entity,
        kind: VehicleKind,
        color_index: usize,
        ground_offset: f32,
        with_wheels: bool,
    }

    #[derive(Resource, Default)]
    struct SpawnedRoot(Option<Entity>);

    fn test_spawn_system(
        mut commands: Commands,
        models: Res<VehicleModels>,
        request: Res<SpawnRequest>,
        mut root: ResMut<SpawnedRoot>,
    ) {
        root.0 = Some(spawn_vehicle_visual(
            &mut commands,
            request.parent,
            &models,
            request.kind,
            request.color_index,
            request.ground_offset,
            request.with_wheels,
        ));
    }

    struct TestVehicle {
        app: App,
        models: VehicleModels,
        parent: Entity,
        root: Entity,
        parent_tf: Transform,
    }

    impl TestVehicle {
        fn spawn(kind: VehicleKind, color_index: usize, with_wheels: bool) -> Self {
            let mut app = App::new();
            app.init_resource::<Assets<Mesh>>()
                .init_resource::<Assets<StandardMaterial>>();
            let models = app
                .world_mut()
                .resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
                    VehicleModels::build(&mut meshes, &mut materials)
                });
            let parent_tf = Transform::from_xyz(0., TEST_GROUND_OFFSET, 0.);
            let parent = app.world_mut().spawn(parent_tf).id();
            app.insert_resource(models.clone())
                .insert_resource(SpawnRequest {
                    parent,
                    kind,
                    color_index,
                    ground_offset: TEST_GROUND_OFFSET,
                    with_wheels,
                })
                .insert_resource(SpawnedRoot::default())
                .add_systems(Update, test_spawn_system);
            app.update();
            let root = app
                .world()
                .resource::<SpawnedRoot>()
                .0
                .expect("visual root");
            Self {
                app,
                models,
                parent,
                root,
                parent_tf,
            }
        }

        /// Vertices of one mesh transformed into parent space (root included).
        fn part_bounds(&self, tf: &Transform, mesh_handle: &Handle<Mesh>) -> Option<(Vec3, Vec3)> {
            let meshes = self.app.world().resource::<Assets<Mesh>>();
            let mesh = meshes.get(mesh_handle)?;
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .and_then(|attr| attr.as_float3())
                .expect("mesh vertex positions");
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for p in positions {
                let v = tf.transform_point(Vec3::from_array(*p));
                min = min.min(v);
                max = max.max(v);
            }
            Some((min, max))
        }

        /// Mesh children of the visual root with their transform in parent space.
        fn mesh_children(&mut self) -> Vec<(Transform, Handle<Mesh>, Handle<StandardMaterial>)> {
            let root_tf = *self
                .app
                .world()
                .entity(self.root)
                .get::<Transform>()
                .expect("visual root transform");
            let parent_tf = self.parent_tf;
            let root = self.root;
            let world = self.app.world_mut();
            let mut query = world.query::<(
                &ChildOf,
                &Transform,
                &Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            )>();
            let parts = query
                .iter(world)
                .filter(|(child_of, ..)| child_of.parent() == root)
                .map(|(_, tf, mesh, material)| {
                    (
                        parent_tf.mul_transform(root_tf).mul_transform(*tf),
                        mesh.0.clone(),
                        material.0.clone(),
                    )
                })
                .collect();
            parts
        }

        /// Every entity spawned for one vehicle under its parent (root included).
        fn spawned_entity_count(&mut self) -> usize {
            let world = self.app.world_mut();
            let mut query = world.query::<(Entity, &ChildOf)>();
            let mut children: HashMap<Entity, Vec<Entity>> = HashMap::new();
            for (entity, child_of) in query.iter(world) {
                children.entry(child_of.parent()).or_default().push(entity);
            }
            let mut count = 0;
            let mut stack = children.get(&self.parent).cloned().unwrap_or_default();
            while let Some(entity) = stack.pop() {
                count += 1;
                if let Some(kids) = children.get(&entity) {
                    stack.extend(kids.iter().copied());
                }
            }
            count
        }

        /// Body paint color applied to the spawned body mesh child.
        fn body_paint(&mut self) -> Color {
            let paint_handles = self.models.body_colors.clone();
            let material_handle = self
                .mesh_children()
                .into_iter()
                .map(|(_, _, material)| material)
                .find(|material| paint_handles.contains(material))
                .expect("body paint material child");
            let materials = self.app.world().resource::<Assets<StandardMaterial>>();
            materials
                .get(&material_handle)
                .expect("body material asset")
                .base_color
        }
    }

    #[test]
    fn every_kind_fits_inside_dims_with_grounded_wheels() {
        for kind in VehicleKind::ALL {
            let d = kind.dims();
            let mut vehicle = TestVehicle::spawn(kind, 2, true);
            let parts = vehicle.mesh_children();
            assert!(!parts.is_empty(), "{kind:?} has no mesh parts");

            let root_world = vehicle.parent_tf.mul_transform(
                *vehicle
                    .app
                    .world()
                    .entity(vehicle.root)
                    .get::<Transform>()
                    .unwrap(),
            );
            assert!(
                root_world.translation.y.abs() < 1e-5,
                "{kind:?} visual root is not on the ground plane"
            );
            assert!(
                root_world.translation.x.abs() < 1e-5 && root_world.translation.z.abs() < 1e-5,
                "{kind:?} visual root is not centered on X/Z"
            );

            let mut wheel_min_y = f32::INFINITY;
            for (tf, mesh_handle, material) in &parts {
                let (min, max) = vehicle
                    .part_bounds(tf, mesh_handle)
                    .expect("part mesh asset");
                assert!(
                    min.x >= -d.width * 0.5 - 0.05 && max.x <= d.width * 0.5 + 0.05,
                    "{kind:?} part exceeds width: x {min:?}..{max:?} outside ±{}",
                    d.width * 0.5
                );
                assert!(
                    min.y >= -0.05 && max.y <= d.height + 0.05,
                    "{kind:?} part exceeds height: y {min:?}..{max:?} outside 0..{}",
                    d.height
                );
                assert!(
                    min.z >= -d.length * 0.5 - 0.05 && max.z <= d.length * 0.5 + 0.05,
                    "{kind:?} part exceeds length: z {min:?}..{max:?} outside ±{}",
                    d.length * 0.5
                );
                if *material == vehicle.models.tire_material {
                    wheel_min_y = wheel_min_y.min(min.y);
                }
            }
            assert!(
                wheel_min_y.is_finite(),
                "{kind:?} has no wheel mesh with with_wheels=true"
            );
            assert!(
                wheel_min_y.abs() < 0.05,
                "{kind:?} wheel bottom y={wheel_min_y}"
            );
        }
    }

    #[test]
    fn child_entity_count_per_vehicle_is_at_most_eight() {
        for kind in VehicleKind::ALL {
            for with_wheels in [true, false] {
                let mut vehicle = TestVehicle::spawn(kind, 0, with_wheels);
                let count = vehicle.spawned_entity_count();
                assert!(
                    count <= 8,
                    "{kind:?} with_wheels={with_wheels} spawned {count} entities"
                );
            }
        }
    }

    #[test]
    fn wheel_layout_matches_visual_wheel_meshes() {
        for kind in VehicleKind::ALL {
            let layout = kind.wheel_layout();
            let axles: Vec<f32> = std::iter::once(layout.front_z)
                .chain(layout.rear_z.iter().copied())
                .collect();
            let mut expected = Vec::new();
            for z in &axles {
                for side in [-1., 1.] {
                    expected.push(Vec3::new(side * layout.half_track, layout.radius, *z));
                }
            }
            let parts = build_kind_parts(kind);
            let wheels = &parts[PART_WHEEL];
            assert_eq!(wheels.len(), expected.len(), "{kind:?} visual wheel count");
            let mut centers = Vec::new();
            for wheel in wheels {
                let positions = wheel
                    .attribute(Mesh::ATTRIBUTE_POSITION)
                    .and_then(|attr| attr.as_float3())
                    .expect("wheel mesh positions");
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for p in positions {
                    let v = Vec3::from_array(*p);
                    min = min.min(v);
                    max = max.max(v);
                }
                let size = max - min;
                assert!(
                    (size.x - layout.width).abs() < 1e-4
                        && (size.y - layout.radius * 2.).abs() < 1e-4
                        && (size.z - layout.radius * 2.).abs() < 1e-4,
                    "{kind:?} wheel size {size:?} vs layout width {} radius {}",
                    layout.width,
                    layout.radius
                );
                centers.push((min + max) * 0.5);
            }
            for e in &expected {
                assert!(
                    centers.iter().any(|c| c.distance(*e) < 1e-4),
                    "{kind:?} visual wheel missing at {e:?}; got {centers:?}"
                );
            }
        }
    }

    #[test]
    fn truck_rear_axles_use_their_midpoint_for_the_physical_axle() {
        let truck = VehicleKind::Truck.wheel_layout();
        assert_eq!(truck.rear_z, &[-1.35, -2.55]);
        assert!((truck.physical_rear_z() - (-1.95)).abs() < 1e-5);
        for kind in VehicleKind::ALL {
            let layout = kind.wheel_layout();
            let expected_rear_axles = if kind == VehicleKind::Truck { 2 } else { 1 };
            assert_eq!(layout.rear_z.len(), expected_rear_axles, "{kind:?}");
            if layout.rear_z.len() == 1 {
                assert!((layout.physical_rear_z() - layout.rear_z[0]).abs() < 1e-6);
            }
            assert!(layout.half_track > 0. && layout.radius > 0. && layout.width > 0.);
            // Wheel outer faces stay inside the kind's half-width.
            assert!(layout.half_track + layout.width * 0.5 <= kind.dims().width * 0.5);
        }
    }

    #[test]
    fn with_wheels_false_omits_wheels() {
        for kind in VehicleKind::ALL {
            let mut with_wheels = TestVehicle::spawn(kind, 0, true);
            let tire_material = with_wheels.models.tire_material.clone();
            let has_tires = with_wheels
                .mesh_children()
                .iter()
                .any(|(_, _, material)| *material == tire_material);
            assert!(
                has_tires,
                "{kind:?} should draw wheels when with_wheels=true"
            );

            let mut without_wheels = TestVehicle::spawn(kind, 0, false);
            let tire_material = without_wheels.models.tire_material.clone();
            let has_tires = without_wheels
                .mesh_children()
                .iter()
                .any(|(_, _, material)| *material == tire_material);
            assert!(
                !has_tires,
                "{kind:?} must not draw wheels when with_wheels=false"
            );
        }
    }

    #[test]
    fn body_palette_has_six_to_eight_colors_and_bus_ignores_color_index() {
        let mut sedan_red = TestVehicle::spawn(VehicleKind::Sedan, 0, true);
        assert!((6..=8).contains(&sedan_red.models.color_count()));
        let expected_red: Color = Srgba::hex(BODY_COLORS[0]).unwrap().into();
        assert_eq!(sedan_red.body_paint(), expected_red);

        let mut sedan_blue = TestVehicle::spawn(VehicleKind::Sedan, 1, true);
        let expected_blue: Color = Srgba::hex(BODY_COLORS[1]).unwrap().into();
        assert_eq!(sedan_blue.body_paint(), expected_blue);

        let mut bus_a = TestVehicle::spawn(VehicleKind::Bus, 0, true);
        let mut bus_b = TestVehicle::spawn(VehicleKind::Bus, 5, true);
        let expected_bus: Color = Srgba::hex(BODY_COLORS[BUS_PAINT_INDEX]).unwrap().into();
        assert_eq!(bus_a.body_paint(), expected_bus);
        assert_eq!(bus_b.body_paint(), expected_bus);
    }

    #[test]
    fn from_roll_covers_every_kind_by_weight() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..1000 {
            seen.insert(VehicleKind::from_roll(i as f32 / 1000.));
        }
        assert_eq!(seen.len(), VehicleKind::ALL.len());
        assert_eq!(VehicleKind::from_roll(0.), VehicleKind::Sedan);
        assert_eq!(VehicleKind::from_roll(1.), VehicleKind::Truck);
    }
}
