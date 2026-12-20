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

/// Shared mesh/material handles for every vehicle kind, built once.
/// SKELETON: placeholder single box per kind; the vehicle-models task replaces the
/// internals (keep the public API).
#[derive(Resource, Clone)]
pub struct VehicleModels {
    boxes: Vec<(VehicleKind, Handle<Mesh>)>,
    body_colors: Vec<Handle<StandardMaterial>>,
}

impl VehicleModels {
    pub fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let boxes = VehicleKind::ALL
            .iter()
            .map(|&kind| {
                let d = kind.dims();
                (kind, meshes.add(Cuboid::new(d.width, d.height, d.length)))
            })
            .collect();
        let body_colors = ["c0392b", "2980b9", "ecf0f1"]
            .iter()
            .map(|hex| {
                materials.add(StandardMaterial {
                    base_color: Srgba::hex(hex).unwrap().into(),
                    ..default()
                })
            })
            .collect();
        Self { boxes, body_colors }
    }

    /// Number of selectable body paint colors (`color_index` is taken modulo this).
    pub fn color_count(&self) -> usize {
        self.body_colors.len()
    }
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
    let _ = with_wheels;
    let d = kind.dims();
    let root = commands
        .spawn((
            Name::new("vehicle-visual"),
            Transform::from_xyz(0., -ground_offset, 0.),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id();
    let mesh = models
        .boxes
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, m)| m.clone())
        .unwrap();
    let material = models.body_colors[color_index % models.body_colors.len()].clone();
    commands.spawn((
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_xyz(0., d.height * 0.5, 0.),
        ChildOf(root),
    ));
    root
}

#[cfg(test)]
mod tests {
    use super::*;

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
