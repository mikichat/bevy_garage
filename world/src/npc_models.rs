// 실사 NPC GLB(사람 8명 근거리·원거리, 차 6종)를 불러 엔티티에 붙이고 관절과 차체 색을 갱신하는 모듈
use bevy::{prelude::*, world_serialization::WorldInstanceReady};
use std::collections::HashMap;
use std::f32::consts::PI;

use crate::{VehicleKind, PED_LOOKS};

/// Number of person looks. Each look has a near skin scene and a far skin scene.
pub const PERSON_MODEL_COUNT: usize = PED_LOOKS as usize;
/// Body paint hex values, the same as `VehicleModels` in `vehicle.rs`. That copy is
/// private, so this list repeats it. A unit test checks that the counts match.
const CAR_PAINT_HEX: [&str; 8] = [
    "c0392b", "2e86de", "ecf0f1", "2d3436", "27ae60", "f39c12", "8e44ad", "16a085",
];
/// Buses ignore the paint index and use this one, as `spawn_vehicle_visual` does.
const BUS_PAINT_INDEX: usize = 1;
/// Joint angles at swing or bend 1 (radians), from the `assets/npc/README.md` table.
const HIP_MAX: f32 = PI / 6.;
const SHOULDER_MAX: f32 = 25. * PI / 180.;
const KNEE_MAX: f32 = PI / 3.;
const ELBOW_MAX: f32 = PI / 2.;
/// Elbow bend held while walking (0..1).
const ELBOW_REST_BEND: f32 = 0.2;
/// Wheel node names in the car GLB, removed when the caller passes `with_wheels = false`.
const WHEEL_NODES: [&str; 6] = [
    "wheel_FL",
    "wheel_FR",
    "wheel_RL",
    "wheel_RR",
    "wheel_R2L",
    "wheel_R2R",
];

fn car_file(kind: VehicleKind) -> &'static str {
    match kind {
        VehicleKind::Sedan => "car_sedan",
        VehicleKind::Hatchback => "car_hatchback",
        VehicleKind::Suv => "car_suv",
        VehicleKind::Van => "car_van",
        VehicleKind::Bus => "car_bus",
        VehicleKind::Truck => "car_truck",
    }
}

/// Scene handles for every person look (near and far) and every vehicle kind.
/// Load once with `NpcModelAssets::load`. Spawn a real model only after
/// `people_ready` or `cars_ready` returns true. A missing or failed file never
/// becomes ready, so the caller keeps its capsule visuals.
#[derive(Resource, Clone)]
pub struct NpcModelAssets {
    people_near: [Handle<WorldAsset>; PERSON_MODEL_COUNT],
    people_far: [Handle<WorldAsset>; PERSON_MODEL_COUNT],
    cars: [Handle<WorldAsset>; 6],
}

impl NpcModelAssets {
    pub fn load(server: &AssetServer) -> Self {
        let scene = |file: &str| server.load::<WorldAsset>(format!("npc/{file}.glb#Scene0"));
        Self {
            people_near: std::array::from_fn(|i| scene(&format!("person_{i}"))),
            people_far: std::array::from_fn(|i| scene(&format!("person_{i}_far"))),
            cars: VehicleKind::ALL.map(|kind| scene(car_file(kind))),
        }
    }

    /// True when all 16 person scenes are loaded with their dependencies.
    pub fn people_ready(&self, server: &AssetServer) -> bool {
        self.people_near
            .iter()
            .chain(&self.people_far)
            .all(|h| server.is_loaded_with_dependencies(h.id()))
    }

    /// True when all six car scenes are loaded with their dependencies.
    pub fn cars_ready(&self, server: &AssetServer) -> bool {
        self.cars
            .iter()
            .all(|h| server.is_loaded_with_dependencies(h.id()))
    }

    fn car_scene(&self, kind: VehicleKind) -> Handle<WorldAsset> {
        let index = VehicleKind::ALL
            .iter()
            .position(|&k| k == kind)
            .expect("every kind is listed in ALL");
        self.cars[index].clone()
    }
}

/// Gait input for one person model. `swing` is -1..1. Positive swings the left leg
/// forward (+Z), as the `assets/npc/README.md` table defines.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct PersonGait {
    pub swing: f32,
}

/// Rig joints of one person scene (GLB node entities), found after the scene is instanced.
#[derive(Clone, Copy, Debug)]
struct PersonJoints {
    upper_arm_l: Entity,
    lower_arm_l: Entity,
    upper_arm_r: Entity,
    lower_arm_r: Entity,
    upper_leg_l: Entity,
    lower_leg_l: Entity,
    upper_leg_r: Entity,
    lower_leg_r: Entity,
}

/// On a person model root: both LOD scene roots and their joints once instanced.
#[derive(Component, Clone, Copy, Debug)]
pub struct PersonRig {
    near_root: Entity,
    far_root: Entity,
    near: Option<PersonJoints>,
    far: Option<PersonJoints>,
}

/// Marks a scene root as the near (skin) or far (skin) person scene.
#[derive(Component, Clone, Copy, Debug)]
struct PersonPart {
    near: bool,
}

/// Distance bands for person models, in metres from the camera.
#[derive(Resource, Clone, Copy, Debug)]
pub struct PersonLodSettings {
    /// Inside this distance the near scene is shown. Beyond it, the far scene.
    pub near_range: f32,
    /// Beyond this distance joints stop updating, so the last pose stays.
    pub anim_range: f32,
}

impl Default for PersonLodSettings {
    fn default() -> Self {
        Self {
            near_range: 30.,
            anim_range: 90.,
        }
    }
}

/// Joint rotation angles (radians, about each joint's local +X) for one swing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PersonAngles {
    pub upper_arm_l: f32,
    pub lower_arm_l: f32,
    pub upper_arm_r: f32,
    pub lower_arm_r: f32,
    pub upper_leg_l: f32,
    pub lower_leg_l: f32,
    pub upper_leg_r: f32,
    pub lower_leg_r: f32,
}

/// Angles for a synced `swing` (-1..1). The legs swing in opposite phase, each arm
/// opposite to the leg on its side, and a knee bends while its own leg swings forward.
/// Upper limbs use the README rule `-swing × max angle`.
pub fn person_angles(swing: f32) -> PersonAngles {
    let s = swing.clamp(-1., 1.);
    // Leg swing values. The right leg is in the opposite phase.
    let (left, right) = (s, -s);
    PersonAngles {
        upper_leg_l: -left * HIP_MAX,
        upper_leg_r: -right * HIP_MAX,
        // Each arm is opposite its leg, so arm angle = -(-leg swing) = leg swing.
        upper_arm_l: left * SHOULDER_MAX,
        upper_arm_r: right * SHOULDER_MAX,
        lower_leg_l: left.max(0.) * KNEE_MAX,
        lower_leg_r: right.max(0.) * KNEE_MAX,
        lower_arm_l: -ELBOW_REST_BEND * ELBOW_MAX,
        lower_arm_r: -ELBOW_REST_BEND * ELBOW_MAX,
    }
}

/// Entities under `root` (itself included) keyed by `Name`.
fn named_subtree<'a>(
    root: Entity,
    children: &Query<&Children>,
    names: &'a Query<&Name>,
) -> HashMap<&'a str, Entity> {
    subtree(root, children)
        .into_iter()
        .filter_map(|e| names.get(e).ok().map(|n| (n.as_str(), e)))
        .collect()
}

/// `root` and all its descendants.
fn subtree(root: Entity, children: &Query<&Children>) -> Vec<Entity> {
    let mut out = vec![];
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        out.push(entity);
        if let Ok(kids) = children.get(entity) {
            stack.extend(kids.iter());
        }
    }
    out
}

fn joints_from(named: &HashMap<&str, Entity>) -> Option<PersonJoints> {
    Some(PersonJoints {
        upper_arm_l: *named.get("upper_arm_L")?,
        lower_arm_l: *named.get("lower_arm_L")?,
        upper_arm_r: *named.get("upper_arm_R")?,
        lower_arm_r: *named.get("lower_arm_R")?,
        upper_leg_l: *named.get("upper_leg_L")?,
        lower_leg_l: *named.get("lower_leg_L")?,
        upper_leg_r: *named.get("upper_leg_R")?,
        lower_leg_r: *named.get("lower_leg_R")?,
    })
}

/// Spawns a real person model under `parent` (the pedestrian entity) with both LOD
/// scenes. Returns the model root, which carries `PersonGait`. `look` wraps modulo
/// `PERSON_MODEL_COUNT`. The caller removes its own capsule children.
pub fn spawn_person_model(
    commands: &mut Commands,
    parent: Entity,
    models: &NpcModelAssets,
    look: u8,
) -> Entity {
    let index = look as usize % PERSON_MODEL_COUNT;
    let root = commands
        .spawn((
            Name::new("npc-person-model"),
            PersonGait::default(),
            Transform::default(),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id();
    let near_root = commands
        .spawn((
            Name::new("person-near"),
            WorldAssetRoot(models.people_near[index].clone()),
            PersonPart { near: true },
            ChildOf(root),
        ))
        .observe(on_person_ready)
        .id();
    let far_root = commands
        .spawn((
            Name::new("person-far"),
            WorldAssetRoot(models.people_far[index].clone()),
            PersonPart { near: false },
            ChildOf(root),
        ))
        .observe(on_person_ready)
        .id();
    commands.entity(root).insert(PersonRig {
        near_root,
        far_root,
        near: None,
        far: None,
    });
    root
}

fn on_person_ready(
    ready: On<WorldInstanceReady>,
    parts: Query<&PersonPart>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    names: Query<&Name>,
    mut rigs: Query<&mut PersonRig>,
) {
    let (Ok(part), Ok(parent)) = (parts.get(ready.entity), parents.get(ready.entity)) else {
        return;
    };
    let named = named_subtree(ready.entity, &children, &names);
    let Some(joints) = joints_from(&named) else {
        // `warn!` is unavailable in this crate; report on stderr instead (as hijack.rs does).
        eprintln!("person model scene has no complete rig (upper_leg_L etc.)");
        return;
    };
    let Ok(mut rig) = rigs.get_mut(parent.parent()) else {
        return;
    };
    if part.near {
        rig.near = Some(joints);
    } else {
        rig.far = Some(joints);
    }
}

fn set_visible(visibility: &mut Query<&mut Visibility>, entity: Entity, on: bool) {
    if let Ok(mut v) = visibility.get_mut(entity) {
        let target = if on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *v != target {
            *v = target;
        }
    }
}

fn apply_angles(transforms: &mut Query<&mut Transform>, j: &PersonJoints, a: &PersonAngles) {
    let joints = [
        (j.upper_arm_l, a.upper_arm_l),
        (j.lower_arm_l, a.lower_arm_l),
        (j.upper_arm_r, a.upper_arm_r),
        (j.lower_arm_r, a.lower_arm_r),
        (j.upper_leg_l, a.upper_leg_l),
        (j.lower_leg_l, a.lower_leg_l),
        (j.upper_leg_r, a.upper_leg_r),
        (j.lower_leg_r, a.lower_leg_r),
    ];
    for (entity, angle) in joints {
        if let Ok(mut tf) = transforms.get_mut(entity) {
            tf.rotation = Quat::from_rotation_x(angle);
        }
    }
}

/// Per person: picks the near or far scene by camera distance and writes joint
/// rotations from `PersonGait`. Beyond `anim_range` the joints are not written.
pub fn drive_people(
    camera: Query<&GlobalTransform, With<Camera3d>>,
    settings: Res<PersonLodSettings>,
    people: Query<(&GlobalTransform, &PersonGait, &PersonRig)>,
    mut transforms: Query<&mut Transform>,
    mut visibility: Query<&mut Visibility>,
) {
    let Some(camera) = camera.iter().next() else {
        return;
    };
    let eye = camera.translation();
    for (feet, gait, rig) in &people {
        let distance = feet.translation().distance(eye);
        let near = distance < settings.near_range;
        set_visible(&mut visibility, rig.near_root, near);
        set_visible(&mut visibility, rig.far_root, !near);
        if distance >= settings.anim_range {
            continue;
        }
        let joints = if near { rig.near } else { rig.far };
        if let Some(joints) = joints {
            apply_angles(&mut transforms, &joints, &person_angles(gait.swing));
        }
    }
}

/// Spawn choices for one car. `on_car_ready` reads it once the scene is instanced.
#[derive(Component, Clone, Copy, Debug)]
struct CarSpec {
    kind: VehicleKind,
    paint: usize,
    with_wheels: bool,
}

/// Body material per (vehicle kind, paint index). Each kind has its own texture, so
/// a paint is shared within a kind only. Cars with the same kind and paint batch together.
#[derive(Resource, Default)]
pub struct CarPaintCache(HashMap<(VehicleKind, usize), Handle<StandardMaterial>>);

/// Spawns a real car body under `parent`, with the same arguments and ground contract
/// as `spawn_vehicle_visual`. The visual root sits `ground_offset` below `parent`
/// (the caller's `center_y`). `with_wheels = false` removes the wheel nodes, for a
/// hijacked car whose physics wheels draw themselves.
pub fn spawn_car_model(
    commands: &mut Commands,
    parent: Entity,
    models: &NpcModelAssets,
    kind: VehicleKind,
    color_index: usize,
    ground_offset: f32,
    with_wheels: bool,
) -> Entity {
    let paint = match kind {
        VehicleKind::Bus => BUS_PAINT_INDEX,
        _ => color_index % CAR_PAINT_HEX.len(),
    };
    commands
        .spawn((
            Name::new("vehicle-model"),
            WorldAssetRoot(models.car_scene(kind)),
            CarSpec {
                kind,
                paint,
                with_wheels,
            },
            Transform::from_xyz(0., -ground_offset, 0.),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .observe(on_car_ready)
        .id()
}

// Eight system parameters: the observer needs the scene tree, the material lookup and the cache.
#[allow(clippy::too_many_arguments)]
fn on_car_ready(
    ready: On<WorldInstanceReady>,
    specs: Query<&CarSpec>,
    children: Query<&Children>,
    names: Query<&Name>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    mut cache: ResMut<CarPaintCache>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let Ok(spec) = specs.get(ready.entity) else {
        return;
    };
    let entities = subtree(ready.entity, &children);
    let named: HashMap<&str, Entity> = entities
        .iter()
        .filter_map(|&e| names.get(e).ok().map(|n| (n.as_str(), e)))
        .collect();

    if let Some(&body) = named.get("car_body") {
        let body_parts = subtree(body, &children);
        let base = body_parts
            .iter()
            .find_map(|&e| mesh_materials.get(e).ok())
            .map(|m| m.0.clone());
        if let Some(base) = base {
            let key = (spec.kind, spec.paint);
            let paint = match cache.0.get(&key) {
                Some(handle) => Some(handle.clone()),
                None => materials.get(&base).cloned().map(|mut material| {
                    material.base_color = Srgba::hex(CAR_PAINT_HEX[spec.paint])
                        .expect("paint hex is valid")
                        .into();
                    let handle = materials.add(material);
                    cache.0.insert(key, handle.clone());
                    handle
                }),
            };
            if let Some(paint) = paint {
                for entity in body_parts {
                    if mesh_materials.contains(entity) {
                        commands
                            .entity(entity)
                            .insert(MeshMaterial3d(paint.clone()));
                    }
                }
            }
        }
    }

    if !spec.with_wheels {
        for name in WHEEL_NODES {
            if let Some(&wheel) = named.get(name) {
                commands.entity(wheel).despawn();
            }
        }
    }
}

/// Registers the model assets, the car paint cache, and the person LOD/pose system.
/// Add it after `DefaultPlugins`. Scenes start loading at startup. Spawn models only
/// after `NpcModelAssets::people_ready` or `cars_ready` returns true.
pub struct NpcModelsPlugin;

impl Plugin for NpcModelsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PersonLodSettings>()
            .init_resource::<CarPaintCache>()
            .add_systems(Startup, load_npc_models)
            .add_systems(Update, drive_people);
    }
}

fn load_npc_models(mut commands: Commands, server: Res<AssetServer>) {
    commands.insert_resource(NpcModelAssets::load(&server));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VehicleModels;

    #[test]
    fn every_npc_glb_file_exists() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/npc");
        let mut names: Vec<String> = (0..PERSON_MODEL_COUNT)
            .flat_map(|i| [format!("person_{i}.glb"), format!("person_{i}_far.glb")])
            .collect();
        names.extend(VehicleKind::ALL.map(|k| format!("{}.glb", car_file(k))));
        for name in names {
            let path = format!("{dir}/{name}");
            assert!(std::path::Path::new(&path).is_file(), "missing {path}");
        }
    }

    #[test]
    fn zero_swing_is_rest_pose_except_elbows() {
        let a = person_angles(0.);
        assert_eq!(a.upper_leg_l, 0.);
        assert_eq!(a.upper_leg_r, 0.);
        assert_eq!(a.lower_leg_l, 0.);
        assert_eq!(a.upper_arm_l, 0.);
        assert_eq!(a.lower_arm_l, a.lower_arm_r);
    }

    #[test]
    fn legs_swing_in_opposite_phase_and_arms_oppose_their_leg() {
        let a = person_angles(1.);
        assert_eq!(a.upper_leg_l, -HIP_MAX);
        assert_eq!(a.upper_leg_r, HIP_MAX);
        assert_eq!(a.lower_leg_l, KNEE_MAX);
        assert_eq!(a.lower_leg_r, 0.);
        assert!(a.upper_arm_l > 0. && a.upper_leg_l < 0.);
        assert!(a.upper_arm_r < 0. && a.upper_leg_r > 0.);
        assert_eq!(person_angles(-1.).upper_leg_l, HIP_MAX);
    }

    #[test]
    fn positive_swing_moves_left_foot_forward() {
        // Knee point below the hip (rest), rotated by the left thigh angle.
        // README: +Z is forward, so a forward swing gives z > 0.
        let knee = Vec3::new(0., -0.418, 0.);
        let forward = Quat::from_rotation_x(person_angles(1.).upper_leg_l).mul_vec3(knee);
        assert!(forward.z > 0., "left knee z = {}", forward.z);
        let back = Quat::from_rotation_x(person_angles(-1.).upper_leg_l).mul_vec3(knee);
        assert!(back.z < 0.);
    }

    #[test]
    fn car_paint_count_matches_vehicle_models() {
        let mut meshes = Assets::<Mesh>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let models = VehicleModels::build(&mut meshes, &mut materials);
        assert_eq!(models.color_count(), CAR_PAINT_HEX.len());
    }
}
