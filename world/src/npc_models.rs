// 실사 NPC GLB(사람 8명 근거리·원거리, 차 6종)를 불러 게임 엔티티에 붙이고 관절과 차체 색을 갱신하는 모듈
use bevy::{
    math::Affine3A, prelude::*, transform::TransformSystems,
    world_serialization::WorldInstanceReady,
};
use bevy_rapier3d::prelude::PhysicsSet;
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy_garage_car::Player;

use crate::npc::NpcPedPose;
use crate::pedestrian::{PedLegs, PedLook, PedWalker, PedestrianAssets, LEG_SWING};
use crate::{NpcCar, Pedestrian, VehicleColor, VehicleKind, VehicleModels, BODY_COLORS, PED_LOOKS};

/// Number of person looks. Each look has a near skin scene and a far skin scene.
pub const PERSON_MODEL_COUNT: usize = PED_LOOKS as usize;
/// Buses ignore the paint index and use this one, as `spawn_vehicle_visual` does.
const BUS_PAINT_INDEX: usize = 1;
/// Hip angle at swing 1 (radians). Chosen so that the stance foot moves STRIDE_LENGTH / 2
/// relative to the hip in one step, with the GLB pelvis height (0.903 m) as leg length:
/// asin(STRIDE_LENGTH / 4 / 0.903). The README's 30° would slide the feet.
const HIP_MAX: f32 = 0.398;
const SHOULDER_MAX: f32 = 25. * std::f32::consts::PI / 180.;
const KNEE_MAX: f32 = std::f32::consts::PI / 3.;
/// Normalized swing rate (1/s) where the forward-swing knee bend opens fully.
/// A walker's mid-swing rate is 2π * speed / STRIDE_LENGTH (~4.9..7.2/s for 1.1..1.6 m/s).
const KNEE_SWING_RATE: f32 = 4.0;
/// Maximum knee angular speed (rad/s) so the knees never pop on stops, packet gaps,
/// or direction reversals.
const KNEE_RATE: f32 = 8.0;
const ELBOW_MAX: f32 = FRAC_PI_2;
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
/// NPC capsules spawned before the real scenes were ready are rebuilt this many per frame.
const UPGRADES_PER_FRAME: usize = 8;

fn car_index(kind: VehicleKind) -> usize {
    VehicleKind::ALL
        .iter()
        .position(|&k| k == kind)
        .expect("every kind is listed in ALL")
}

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
/// Load once with `NpcModelAssets::load`. Use a real model only after `people_ready`
/// or `cars_ready` returns true. A missing or failed file never becomes ready, so the
/// capsule visuals stay in use.
#[derive(Resource, Clone)]
pub struct NpcModelAssets {
    people_near: [Handle<WorldAsset>; PERSON_MODEL_COUNT],
    people_far: [Handle<WorldAsset>; PERSON_MODEL_COUNT],
    cars: [Handle<WorldAsset>; 6],
    cars_far: [Handle<WorldAsset>; 6],
}

impl NpcModelAssets {
    pub fn load(server: &AssetServer) -> Self {
        let scene = |file: &str| server.load::<WorldAsset>(format!("npc/{file}.glb#Scene0"));
        Self {
            people_near: std::array::from_fn(|i| scene(&format!("person_{i}"))),
            people_far: std::array::from_fn(|i| scene(&format!("person_{i}_far"))),
            cars: VehicleKind::ALL.map(|kind| scene(car_file(kind))),
            cars_far: VehicleKind::ALL.map(|kind| scene(&format!("{}_far", car_file(kind)))),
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
        self.cars[car_index(kind)].clone()
    }

    fn car_far_scene(&self, kind: VehicleKind) -> Handle<WorldAsset> {
        self.cars_far[car_index(kind)].clone()
    }
}

/// Gait state for one person model. The current swing is -1..1, and positive swings
/// the left leg forward (+Z), as `assets/npc/README.md` defines. `pedestrian.rs` uses
/// the opposite sign, so `sync_person_gait` negates the walker's swing before it is
/// written here. Call `advance` each frame instead of writing the swing directly.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct PersonGait {
    swing: f32,
    /// Last non-zero swing rate (normalized swing per second). It is kept across frames
    /// that repeat the same swing, so packet holds do not drop the knees.
    rate: f32,
    /// Current knee bends (radians) for the left and right legs, slew-limited toward
    /// the target from `knee_target`.
    knee_l: f32,
    knee_r: f32,
}

/// Rig joints of one person scene (GLB node entities), found after the scene is instanced.
#[derive(Clone, Copy, Debug)]
struct PersonJoints {
    pelvis: Entity,
    /// Pelvis translation in the rest pose.
    pelvis_rest: Vec3,
    /// Rest-pose thigh (hip to knee) and shin/foot (knee to sole) lengths.
    upper_leg_len: f32,
    lower_leg_len: f32,
    upper_arm_l: Entity,
    lower_arm_l: Entity,
    upper_arm_r: Entity,
    lower_arm_r: Entity,
    upper_leg_l: Entity,
    lower_leg_l: Entity,
    upper_leg_r: Entity,
    lower_leg_r: Entity,
}

/// On a person root: both LOD scene roots and their joints once instanced.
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

/// Joint rotation angles (radians, about each joint's local +X) for one gait frame.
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

/// Angles for a synced `swing` (-1..1) and current knee bends `knee_l` / `knee_r`
/// (radians). The legs swing in opposite phase, each arm opposes the leg on its side,
/// and the knees take the gait's forward-swing bends instead of bending at the forward
/// extreme. Upper limbs use the README rule `-swing × max angle`.
pub fn person_angles(swing: f32, knee_l: f32, knee_r: f32) -> PersonAngles {
    let s = swing.clamp(-1., 1.);
    // Leg swing values. The right leg is in the opposite phase.
    let (left, right) = (s, -s);
    PersonAngles {
        upper_leg_l: -left * HIP_MAX,
        upper_leg_r: -right * HIP_MAX,
        // Each arm is opposite its leg, so arm angle = -(-leg swing) = leg swing.
        upper_arm_l: left * SHOULDER_MAX,
        upper_arm_r: right * SHOULDER_MAX,
        lower_leg_l: knee_l.clamp(0., KNEE_MAX),
        lower_leg_r: knee_r.clamp(0., KNEE_MAX),
        lower_arm_l: -ELBOW_REST_BEND * ELBOW_MAX,
        lower_arm_r: -ELBOW_REST_BEND * ELBOW_MAX,
    }
}

/// Knee bend target (0..KNEE_MAX) for a leg at normalized swing `leg_swing` (-1..1)
/// moving at `leg_rate` (swing units per second). Only the leg swinging forward
/// (`leg_rate > 0`) bends; the bend peaks in the middle (swing 0) and closes at both
/// extremes. The smooth gate removes the bend as motion starts or stops.
fn knee_target(leg_swing: f32, leg_rate: f32) -> f32 {
    if leg_rate <= 0. {
        return 0.;
    }
    let x = leg_swing.clamp(-1., 1.);
    let open = (leg_rate / KNEE_SWING_RATE).clamp(0., 1.);
    let gate = open * open * (3. - 2. * open);
    KNEE_MAX * (1. - x * x) * gate
}

fn approach(current: f32, target: f32, max_step: f32) -> f32 {
    current + (target - current).clamp(-max_step, max_step)
}

impl PersonGait {
    /// Writes a new target swing and advances both knees one frame. Repeating the same
    /// swing keeps the last rate so packet gaps do not flicker; the rest pose (swing 0
    /// with no change) releases the rate and settles the knees to the old rest pose.
    pub fn advance(&mut self, swing: f32, dt: f32) {
        let swing = swing.clamp(-1., 1.);
        let delta = swing - self.swing;
        if dt <= 0. {
            if delta != 0. {
                self.swing = swing;
            }
            return;
        }
        if delta != 0. {
            self.rate = delta / dt;
            self.swing = swing;
        } else if self.swing == 0. {
            self.rate = 0.;
        }
        let step = KNEE_RATE * dt;
        let target_l = knee_target(self.swing, self.rate);
        let target_r = knee_target(-self.swing, -self.rate);
        self.knee_l = approach(self.knee_l, target_l, step);
        self.knee_r = approach(self.knee_r, target_r, step);
    }
}

/// How far the pelvis drops (metres) when a straight leg swings `hip_angle` from
/// vertical. Both soles then stay at the same height.
pub fn pelvis_drop(hip_height: f32, hip_angle: f32) -> f32 {
    hip_height * (1. - hip_angle.cos())
}

/// Vertical hip-to-sole reach of a leg whose thigh is `hip_angle` from vertical and
/// whose shin is bent `knee` from the thigh. `upper` and `lower` are the rest-pose
/// thigh and shin/foot lengths.
fn leg_reach(upper: f32, lower: f32, hip_angle: f32, knee: f32) -> f32 {
    upper * hip_angle.cos() + lower * (hip_angle + knee).cos()
}

/// Pelvis drop that keeps the longer leg's sole on the ground, so the other (shorter)
/// leg clears the ground instead of sinking through it. With both knees straight this
/// equals `pelvis_drop(upper + lower, hip_angle)`.
fn support_drop(upper: f32, lower: f32, a: &PersonAngles) -> f32 {
    let reach_l = leg_reach(upper, lower, a.upper_leg_l, a.lower_leg_l);
    let reach_r = leg_reach(upper, lower, a.upper_leg_r, a.lower_leg_r);
    (upper + lower - reach_l.max(reach_r)).max(0.)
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
pub(crate) fn subtree(root: Entity, children: &Query<&Children>) -> Vec<Entity> {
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

fn joints_from(
    named: &HashMap<&str, Entity>,
    transforms: &Query<&Transform>,
) -> Option<PersonJoints> {
    let pelvis = *named.get("pelvis")?;
    let pelvis_rest = transforms.get(pelvis).ok()?.translation;
    let upper_leg_l = *named.get("upper_leg_L")?;
    let lower_leg_l = *named.get("lower_leg_L")?;
    let upper_leg_len = -transforms.get(lower_leg_l).ok()?.translation.y;
    Some(PersonJoints {
        pelvis,
        pelvis_rest,
        upper_leg_len,
        lower_leg_len: pelvis_rest.y - upper_leg_len,
        upper_arm_l: *named.get("upper_arm_L")?,
        lower_arm_l: *named.get("lower_arm_L")?,
        upper_arm_r: *named.get("upper_arm_R")?,
        lower_arm_r: *named.get("lower_arm_R")?,
        upper_leg_l,
        lower_leg_l,
        upper_leg_r: *named.get("upper_leg_R")?,
        lower_leg_r: *named.get("lower_leg_R")?,
    })
}

/// Spawns a person model under a new root at `parent` (for the showcase).
pub fn spawn_person_model(
    commands: &mut Commands,
    parent: Entity,
    models: &NpcModelAssets,
    look: u8,
) -> Entity {
    let root = commands
        .spawn((
            Name::new("npc-person-model"),
            Transform::default(),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id();
    attach_person_model(commands, root, models, look);
    root
}

/// Adds the real person model to an existing root (a pedestrian entity). Both LOD scenes
/// become its children, and the root gets `PersonGait` and `PersonRig`. `look` wraps
/// modulo `PERSON_MODEL_COUNT`. The caller removes any capsule children.
pub fn attach_person_model(
    commands: &mut Commands,
    root: Entity,
    models: &NpcModelAssets,
    look: u8,
) {
    let index = look as usize % PERSON_MODEL_COUNT;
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
    commands.entity(root).insert((
        PersonGait::default(),
        PersonRig {
            near_root,
            far_root,
            near: None,
            far: None,
        },
    ));
}

fn on_person_ready(
    ready: On<WorldInstanceReady>,
    parts: Query<&PersonPart>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    mut rigs: Query<&mut PersonRig>,
) {
    let (Ok(part), Ok(parent)) = (parts.get(ready.entity), parents.get(ready.entity)) else {
        return;
    };
    let named = named_subtree(ready.entity, &children, &names);
    let Some(joints) = joints_from(&named, &transforms) else {
        // `warn!` is unavailable in this crate; report on stderr instead (as hijack.rs does).
        eprintln!("person model scene has no complete rig (pelvis, upper_leg_L etc.)");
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

fn apply_pose(transforms: &mut Query<&mut Transform>, j: &PersonJoints, a: &PersonAngles) {
    if let Ok(mut pelvis) = transforms.get_mut(j.pelvis) {
        pelvis.translation =
            j.pelvis_rest - Vec3::Y * support_drop(j.upper_leg_len, j.lower_leg_len, a);
    }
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
            let angles = person_angles(gait.swing, gait.knee_l, gait.knee_r);
            apply_pose(&mut transforms, &joints, &angles);
        }
    }
}

/// Writes the walk of every local walker and every puppet into its model's `PersonGait`.
/// Both go through the same `PersonGait::advance`, so local and remote pedestrians bend
/// their knees by the same rule. The capsule legs take `swing` as is (`pedestrian.rs`),
/// so the model gets the negated value. With that sign, the forward swing of the model's
/// foot matches the body's direction.
pub(crate) fn sync_person_gait(
    time: Res<Time>,
    mut walkers: Query<(&PedWalker, &mut PersonGait), Without<NpcPedPose>>,
    mut puppets: Query<(&NpcPedPose, &mut PersonGait), Without<PedWalker>>,
) {
    let dt = time.delta_secs().min(0.1);
    for (walker, mut gait) in &mut walkers {
        gait.advance(-(walker.swing / LEG_SWING).clamp(-1., 1.), dt);
    }
    for (pose, mut gait) in &mut puppets {
        gait.advance(-pose.swing.clamp(-1., 1.), dt);
    }
}

/// Spawn choices for one car. `on_car_ready` reads it once the scene is instanced.
#[derive(Component, Clone, Copy, Debug)]
struct CarSpec {
    paint: usize,
    with_wheels: bool,
}

/// Body material per (source material asset, paint index). Each source GLB has its own
/// texture, so a paint is shared only by cars whose body comes from the same source material.
#[derive(Resource, Default)]
pub struct CarPaintCache(pub(crate) HashMap<(AssetId<StandardMaterial>, usize), Handle<StandardMaterial>>);

/// Spawns a real car body under `parent`, with the same arguments and ground contract as
/// `spawn_vehicle_visual`. The visual root sits `ground_offset` below `parent` (the
/// caller's `center_y`). `with_wheels = false` removes the wheel nodes, for a hijacked car
/// whose physics wheels draw themselves.
pub fn spawn_car_model(
    commands: &mut Commands,
    parent: Entity,
    models: &NpcModelAssets,
    kind: VehicleKind,
    color_index: usize,
    ground_offset: f32,
    with_wheels: bool,
) -> Entity {
    let paint = car_paint_index(kind, color_index);
    commands
        .spawn((
            Name::new("vehicle-visual"),
            WorldAssetRoot(models.car_scene(kind)),
            CarSpec {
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

// System parameters: the observer needs the scene tree, the material lookups and both caches.
#[allow(clippy::too_many_arguments)]
fn on_car_ready(
    ready: On<WorldInstanceReady>,
    specs: Query<&CarSpec>,
    children: Query<&Children>,
    names: Query<&Name>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    mut cache: ResMut<CarPaintCache>,
    mut detail: ResMut<crate::car_lights::CarMaterialCache>,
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

    crate::car_lights::apply_car_materials(
        ready.entity,
        spec.paint,
        &children,
        &names,
        &mesh_materials,
        &mut cache,
        &mut detail,
        &mut materials,
        &mut commands,
    );

    if !spec.with_wheels {
        for name in WHEEL_NODES {
            if let Some(&wheel) = named.get(name) {
                commands.entity(wheel).despawn();
            }
        }
    }
}

fn car_paint_index(kind: VehicleKind, color_index: usize) -> usize {
    match kind {
        VehicleKind::Bus => BUS_PAINT_INDEX,
        _ => color_index % BODY_COLORS.len(),
    }
}

/// `BEVY_GARAGE_CAR_LOD=0` turns the far car models off. Any other value, or none, keeps them on.
fn car_lod_enabled() -> bool {
    std::env::var("BEVY_GARAGE_CAR_LOD").map_or(true, |v| v != "0")
}

/// Distance bands for NPC car models, in metres from the camera. Beyond `far_range` a car
/// shows its far model (`car_<kind>_far.glb`) and returns to the near model below
/// `far_range - hysteresis`.
#[derive(Resource, Clone, Copy, Debug)]
pub struct CarLodSettings {
    pub far_range: f32,
    pub hysteresis: f32,
    pub enabled: bool,
}

impl Default for CarLodSettings {
    fn default() -> Self {
        Self {
            far_range: 45.,
            hysteresis: 5.,
            enabled: car_lod_enabled(),
        }
    }
}

/// Links an NPC car root to its near and far visual roots.
#[derive(Component, Clone, Copy, Debug)]
pub struct CarLod {
    near: Entity,
    far: Entity,
    far_on: bool,
}

/// Set on a far visual root once its scene is instanced. Until then the near model stays.
#[derive(Component)]
struct FarSceneReady;

fn mark_far_ready(ready: On<WorldInstanceReady>, mut commands: Commands) {
    commands.entity(ready.entity).insert(FarSceneReady);
}

/// Adds the far visual of an NPC car next to its near visual `near` and links both to `parent`.
/// Does nothing when the far models are off. The far visual uses the same paint index and
/// ground contract as `spawn_car_model`.
pub fn attach_car_far(
    commands: &mut Commands,
    parent: Entity,
    near: Entity,
    models: &NpcModelAssets,
    kind: VehicleKind,
    color_index: usize,
    ground_offset: f32,
) {
    if !car_lod_enabled() {
        return;
    }
    let far = commands
        .spawn((
            Name::new("vehicle-visual-far"),
            WorldAssetRoot(models.car_far_scene(kind)),
            CarSpec {
                paint: car_paint_index(kind, color_index),
                with_wheels: true,
            },
            Transform::from_xyz(0., -ground_offset, 0.),
            Visibility::Hidden,
            ChildOf(parent),
        ))
        .observe(on_car_ready)
        .observe(mark_far_ready)
        .id();
    commands
        .entity(parent)
        .insert(CarLod { near, far, far_on: false });
}

/// Far-model switch: far past `far_range`, near again below `far_range - hysteresis`.
fn car_far_state(distance: f32, was_far: bool, far_range: f32, hysteresis: f32) -> bool {
    if was_far {
        distance >= far_range - hysteresis
    } else {
        distance > far_range
    }
}

/// Per NPC car: shows the far visual beyond the band once its far scene is instanced.
/// Player cars always show the near visual.
fn drive_car_lod(
    camera: Query<&GlobalTransform, With<Camera3d>>,
    settings: Res<CarLodSettings>,
    mut cars: Query<(&GlobalTransform, &mut CarLod, Has<Player>)>,
    far_ready: Query<(), With<FarSceneReady>>,
    mut visibility: Query<&mut Visibility>,
) {
    let Some(camera) = camera.iter().next() else {
        return;
    };
    let eye = camera.translation();
    for (car, mut lod, is_player) in &mut cars {
        let distance = car.translation().distance(eye);
        let far_on = !is_player
            && far_ready.contains(lod.far)
            && car_far_state(distance, lod.far_on, settings.far_range, settings.hysteresis);
        lod.far_on = far_on;
        set_visible(&mut visibility, lod.near, !far_on);
        set_visible(&mut visibility, lod.far, far_on);
    }
}

/// Switches new spawns to the real models once their scenes are loaded. Until then, and
/// forever when the files are missing or in headless apps, the capsule visuals stay.
fn attach_npc_models(
    server: Option<Res<AssetServer>>,
    models: Option<Res<NpcModelAssets>>,
    vehicles: Option<ResMut<VehicleModels>>,
    pedestrians: Option<ResMut<PedestrianAssets>>,
) {
    let (Some(server), Some(models)) = (server, models) else {
        return;
    };
    if let Some(mut vehicles) = vehicles {
        if vehicles.real.is_none() && models.cars_ready(&server) {
            vehicles.real = Some(models.clone());
        }
    }
    if let Some(mut pedestrians) = pedestrians {
        if pedestrians.real.is_none() && models.people_ready(&server) {
            pedestrians.real = Some(models.clone());
        }
    }
}

/// Pedestrians still drawn as capsules (no `PersonRig` yet).
type CapsulePedsQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Children,
        Option<&'static PedLook>,
        Option<&'static NpcPedPose>,
    ),
    (With<Pedestrian>, Without<PersonRig>),
>;

/// Rebuilds capsule NPCs as real models, at most `UPGRADES_PER_FRAME` per frame, so the
/// switch does not stall a frame. Only runs once the real scenes are attached.
fn upgrade_capsule_npcs(
    mut commands: Commands,
    vehicles: Option<Res<VehicleModels>>,
    pedestrians: Option<Res<PedestrianAssets>>,
    peds: CapsulePedsQuery,
    cars: Query<(Entity, &Children, &VehicleKind, &VehicleColor), With<NpcCar>>,
    names: Query<(&Name, Has<WorldAssetRoot>)>,
) {
    let mut budget = UPGRADES_PER_FRAME;
    if let Some(real) = pedestrians.as_ref().and_then(|p| p.real.as_ref()) {
        for (entity, kids, look, pose) in &peds {
            if budget == 0 {
                break;
            }
            budget -= 1;
            for child in kids.iter() {
                commands.entity(child).despawn();
            }
            commands.entity(entity).remove::<PedLegs>();
            let look = look.map(|l| l.0).or(pose.map(|p| p.look)).unwrap_or(0);
            attach_person_model(&mut commands, entity, real, look);
        }
    }
    let Some(real) = vehicles.as_ref().and_then(|v| v.real.as_ref()) else {
        return;
    };
    for (entity, kids, kind, color) in &cars {
        if budget == 0 {
            break;
        }
        let capsule = kids.iter().find(|&child| {
            names
                .get(child)
                .is_ok_and(|(name, is_real)| name.as_str() == "vehicle-visual" && !is_real)
        });
        let Some(capsule) = capsule else {
            continue;
        };
        budget -= 1;
        commands.entity(capsule).despawn();
        let visual = spawn_car_model(
            &mut commands,
            entity,
            real,
            *kind,
            color.0,
            kind.dims().height * 0.5,
            true,
        );
        attach_car_far(
            &mut commands,
            entity,
            visual,
            real,
            *kind,
            color.0,
            kind.dims().height * 0.5,
        );
    }
}

/// Registers the model assets, the car paint cache, and the person pose systems. Added by
/// `WorldPlugin`. Scenes start loading at startup when an `AssetServer` exists. Headless
/// apps (the server's `NpcSim`) skip all of this.
pub struct NpcModelsPlugin;

impl Plugin for NpcModelsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PersonLodSettings>()
            .init_resource::<CarLodSettings>()
            .init_resource::<CarPaintCache>()
            .init_resource::<crate::car_lights::CarMaterialCache>()
            .add_systems(Startup, load_npc_models)
            .add_systems(
                Update,
                (
                    attach_npc_models,
                    sync_person_gait
                        .after(crate::pedestrian::pedestrian_walk_system)
                        .after(crate::npc::npc_ped_puppet_system),
                    upgrade_capsule_npcs.after(attach_npc_models),
                    drive_people.after(sync_person_gait),
                    drive_car_lod.after(attach_npc_models),
                    link_physical_wheel_nodes,
                ),
            )
            .add_systems(
                PostUpdate,
                sync_physical_wheel_nodes
                    .after(PhysicsSet::Writeback)
                    .before(TransformSystems::Propagate),
            );
    }
}

fn load_npc_models(mut commands: Commands, server: Option<Res<AssetServer>>) {
    if let Some(server) = server {
        commands.insert_resource(NpcModelAssets::load(&server));
    }
}

/// Largest suspension travel, in metres, that a wheel node follows up or down from its GLB
/// rest height. Airborne or bouncing wheels are held inside the arch within this range.
const WHEEL_TRAVEL: f32 = 0.2;

/// Marks the visual root of a hijacked car. Its car GLB wheel nodes follow the physical
/// wheels of `car` (the drivable body that owns `CarWheels`), so the wheels keep their
/// real spin and steering while the drawn wheels are the car's own.
#[derive(Component, Debug)]
pub struct PhysicalWheelRig {
    pub car: Entity,
    /// Set once the wheel nodes of the scene have their `WheelNodeLink`.
    linked: bool,
}

impl PhysicalWheelRig {
    pub fn new(car: Entity) -> Self {
        Self { car, linked: false }
    }
}

/// Links one car GLB wheel node to the physical wheel it follows.
#[derive(Component)]
pub struct WheelNodeLink {
    rig: Entity,
    pub car: Entity,
    physical: Entity,
    /// GLB centre of the node in the car frame. Its X and Z stay here.
    pub rest_center: Vec3,
    /// Whether the physical wheel is on the car's left side.
    pub left: bool,
}

/// Rotation of a physical wheel at rest, in the car frame. Its Y axis, the axle, lies along
/// the car's X axis: +X for right wheels, -X for left ones.
fn wheel_rest_rotation(left: bool) -> Quat {
    Quat::from_rotation_z(if left { FRAC_PI_2 } else { -FRAC_PI_2 })
}

/// Physical wheel pose relative to the car body, scale ignored.
fn relative_wheel_pose(car: Transform, wheel: Transform) -> Affine3A {
    Affine3A::from_rotation_translation(car.rotation, car.translation).inverse()
        * Affine3A::from_rotation_translation(wheel.rotation, wheel.translation)
}

/// Local transform of a wheel node under its visual root. X and Z stay at the GLB centre.
/// Height follows the physical wheel within `WHEEL_TRAVEL`. Rotation is the physical wheel's
/// car-frame rotation without the rest rotation, so only steer and spin remain. Both are
/// applied about the node's own centre.
fn wheel_node_local(
    car: Transform,
    wheel: Transform,
    rig: Transform,
    rest_center: Vec3,
    left: bool,
) -> Transform {
    let (_, physical_rotation, physical_centre) =
        relative_wheel_pose(car, wheel).to_scale_rotation_translation();
    let centre = Vec3::new(
        rest_center.x,
        physical_centre
            .y
            .clamp(rest_center.y - WHEEL_TRAVEL, rest_center.y + WHEEL_TRAVEL),
        rest_center.z,
    );
    let rotation = physical_rotation * wheel_rest_rotation(left).inverse();
    let rig_pose = Affine3A::from_rotation_translation(rig.rotation, rig.translation);
    let node = rig_pose.inverse() * Affine3A::from_rotation_translation(rotation, centre);
    let (_, rotation, translation) = node.to_scale_rotation_translation();
    Transform {
        translation,
        rotation,
        scale: Vec3::ONE,
    }
}

/// Links every car GLB wheel node under a hijacked car's visual root to the physical
/// wheel nearest to it in the car's X/Z plane. Runs once per visual, when the scene is in.
/// Only the named wheel nodes are linked, not their mesh children.
fn link_physical_wheel_nodes(
    mut commands: Commands,
    mut rigs: Query<(Entity, &mut PhysicalWheelRig, &Transform)>,
    cars: Query<(&bevy_garage_car::CarWheels, &bevy_garage_car::CarSpec)>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
) {
    for (rig_entity, mut rig, rig_transform) in &mut rigs {
        if rig.linked {
            continue;
        }
        let Ok((wheels, spec)) = cars.get(rig.car) else {
            continue;
        };
        let mut nodes = Vec::new();
        for entity in subtree(rig_entity, &children) {
            if names
                .get(entity)
                .is_ok_and(|name| WHEEL_NODES.contains(&name.as_str()))
            {
                nodes.push(entity);
            }
        }
        if nodes.is_empty() {
            continue;
        }
        for entity in nodes {
            let Ok(&rest) = transforms.get(entity) else {
                continue;
            };
            let rest_center = rig_transform.transform_point(rest.translation);
            let nearest = (0..spec.wheel_mount.len())
                .min_by(|&a, &b| {
                    let da = xz_distance_sq(spec.wheel_mount[a].anchor, rest_center);
                    let db = xz_distance_sq(spec.wheel_mount[b].anchor, rest_center);
                    da.total_cmp(&db)
                })
                .unwrap_or(0);
            commands.entity(entity).insert(WheelNodeLink {
                rig: rig_entity,
                car: rig.car,
                physical: wheels.entities[nearest],
                rest_center,
                left: spec.wheel_mount[nearest].left,
            });
        }
        rig.linked = true;
    }
}

fn xz_distance_sq(a: Vec3, b: Vec3) -> f32 {
    let d = Vec2::new(a.x - b.x, a.z - b.z);
    d.length_squared()
}

/// Moves linked wheel nodes after physics writeback and before transform propagation, so
/// they show this frame's wheel poses.
fn sync_physical_wheel_nodes(
    poses: Query<&Transform, Without<WheelNodeLink>>,
    mut nodes: Query<(&mut Transform, &WheelNodeLink)>,
) {
    for (mut transform, link) in &mut nodes {
        let (Ok(&car), Ok(&wheel), Ok(&rig)) = (
            poses.get(link.car),
            poses.get(link.physical),
            poses.get(link.rig),
        ) else {
            continue;
        };
        *transform = wheel_node_local(car, wheel, rig, link.rest_center, link.left);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pedestrian::STRIDE_LENGTH;
    use bevy::transform::TransformPlugin;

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

    const TEST_UPPER: f32 = 0.398;
    const TEST_LOWER: f32 = 0.463;

    fn test_angles(gait: &PersonGait) -> PersonAngles {
        person_angles(gait.swing, gait.knee_l, gait.knee_r)
    }

    fn walk_frame(gait: &mut PersonGait, phase: &mut f32, speed: f32, dt: f32) -> f32 {
        let turn = std::f32::consts::TAU;
        *phase = (*phase + speed * dt * turn / STRIDE_LENGTH).rem_euclid(turn);
        let swing = (*phase).sin();
        gait.advance(swing, dt);
        swing
    }

    #[test]
    fn zero_swing_is_rest_pose_except_elbows() {
        let a = person_angles(0., 0., 0.);
        assert_eq!(a.upper_leg_l, 0.);
        assert_eq!(a.upper_leg_r, 0.);
        assert_eq!(a.lower_leg_l, 0.);
        assert_eq!(a.lower_leg_r, 0.);
        assert_eq!(a.upper_arm_l, 0.);
        assert_eq!(a.lower_arm_l, a.lower_arm_r);
    }

    #[test]
    fn legs_swing_in_opposite_phase_and_arms_oppose_their_leg() {
        // Changed meaning from the old rule: the old gait bent the forward knee to
        // KNEE_MAX at swing +-1. The new gait keeps both knees extended at the
        // front/back extremes; knee timing is checked by the tests below.
        let a = person_angles(1., 0., 0.);
        assert_eq!(a.upper_leg_l, -HIP_MAX);
        assert_eq!(a.upper_leg_r, HIP_MAX);
        assert_eq!(a.lower_leg_l, 0.);
        assert_eq!(a.lower_leg_r, 0.);
        assert!(a.upper_arm_l > 0. && a.upper_leg_l < 0.);
        assert!(a.upper_arm_r < 0. && a.upper_leg_r > 0.);
        assert_eq!(person_angles(-1., 0., 0.).upper_leg_l, HIP_MAX);
    }

    #[test]
    fn positive_swing_moves_left_foot_forward() {
        // Knee point below the hip (rest), rotated by the left thigh angle.
        // README: +Z is forward, so a forward swing gives z > 0.
        let knee = Vec3::new(0., -0.418, 0.);
        let forward = Quat::from_rotation_x(person_angles(1., 0., 0.).upper_leg_l).mul_vec3(knee);
        assert!(forward.z > 0., "left knee z = {}", forward.z);
        let back = Quat::from_rotation_x(person_angles(-1., 0., 0.).upper_leg_l).mul_vec3(knee);
        assert!(back.z < 0.);
    }

    #[test]
    fn hip_angle_matches_the_step_length() {
        // Stance foot travels STRIDE_LENGTH / 2 over half a cycle: amplitude STRIDE / 4.
        let expected = ((STRIDE_LENGTH * 0.25) / 0.903).asin();
        assert!((HIP_MAX - expected).abs() < 1e-3, "{HIP_MAX} vs {expected}");
    }

    #[test]
    fn pelvis_drop_is_zero_upright_and_keeps_the_sole_on_the_ground() {
        assert_eq!(pelvis_drop(0.903, 0.), 0.);
        let hip = 0.903;
        let angle = HIP_MAX;
        // Sole height = pelvis height - leg length * cos(hip angle).
        let sole = (hip - pelvis_drop(hip, angle)) - hip * angle.cos();
        assert!(sole.abs() < 1e-5, "sole {sole}");
    }

    #[test]
    fn knees_bend_in_mid_forward_swing_and_straighten_at_extremes() {
        assert!((knee_target(0., 5.) - KNEE_MAX).abs() < 1e-5);
        assert_eq!(knee_target(1., 5.), 0.);
        assert_eq!(knee_target(-1., 5.), 0.);
        // A leg moving backward is in stance, so it stays straight even at swing 0.
        assert_eq!(knee_target(0., -5.), 0.);
        assert!(knee_target(0.5, 5.) < KNEE_MAX);
        assert!(knee_target(-0.5, 5.) < KNEE_MAX);

        for fps in [60., 144.] {
            let dt = 1. / fps;
            let mut gait = PersonGait::default();
            let mut phase = 0.;
            let (mut peak_l, mut peak_l_swing, mut peak_r, mut peak_r_swing) = (0., 0., 0., 0.);
            let mut at_extremes = 0_f32;
            for frame in 0..(fps * 3.) as usize {
                let swing = walk_frame(&mut gait, &mut phase, 1.3, dt);
                if frame <= fps as usize {
                    continue;
                }
                if gait.knee_l > peak_l {
                    peak_l = gait.knee_l;
                    peak_l_swing = swing;
                }
                if gait.knee_r > peak_r {
                    peak_r = gait.knee_r;
                    peak_r_swing = swing;
                }
                if swing.abs() > 0.97 {
                    at_extremes = at_extremes.max(gait.knee_l).max(gait.knee_r);
                }
            }
            assert!(
                peak_l > 0.98 * KNEE_MAX,
                "fps {fps}: left knee peak {peak_l}"
            );
            assert!(
                peak_r > 0.98 * KNEE_MAX,
                "fps {fps}: right knee peak {peak_r}"
            );
            assert!(
                peak_l_swing.abs() < 0.2,
                "fps {fps}: left knee peaks at swing {peak_l_swing}"
            );
            assert!(
                peak_r_swing.abs() < 0.2,
                "fps {fps}: right knee peaks at swing {peak_r_swing}"
            );
            assert!(
                at_extremes < 0.12 * KNEE_MAX,
                "fps {fps}: knee {at_extremes} while swing is near +-1"
            );
        }
    }

    #[test]
    fn knee_angles_are_continuous_at_144_and_60_hz() {
        for fps in [60., 144.] {
            let dt = 1. / fps;
            let limit = KNEE_RATE * dt + 1e-4;
            let mut gait = PersonGait::default();
            let mut phase = 0.;
            let mut previous = test_angles(&gait);
            let mut worst_knee = 0_f32;
            for _ in 0..(fps * 2.5) as usize {
                walk_frame(&mut gait, &mut phase, 1.6, dt);
                let now = test_angles(&gait);
                for (before, after) in [
                    (previous.upper_leg_l, now.upper_leg_l),
                    (previous.upper_leg_r, now.upper_leg_r),
                    (previous.upper_arm_l, now.upper_arm_l),
                    (previous.upper_arm_r, now.upper_arm_r),
                    (previous.lower_arm_l, now.lower_arm_l),
                    (previous.lower_arm_r, now.lower_arm_r),
                    (previous.lower_leg_l, now.lower_leg_l),
                    (previous.lower_leg_r, now.lower_leg_r),
                ] {
                    let step = (after - before).abs();
                    assert!(
                        step <= limit,
                        "fps {fps}: angle step {step} exceeds {limit}"
                    );
                }
                worst_knee = worst_knee
                    .max((now.lower_leg_l - previous.lower_leg_l).abs())
                    .max((now.lower_leg_r - previous.lower_leg_r).abs());
                previous = now;
            }
            assert!(worst_knee > 0., "fps {fps}: knees did not move");
        }
    }

    #[test]
    fn knees_do_not_pop_when_stopping_or_between_packets() {
        let turn = std::f32::consts::TAU;
        for fps in [60., 144.] {
            let dt = 1. / fps;
            let limit = KNEE_RATE * dt + 1e-4;
            let mut gait = PersonGait::default();
            let mut phase = 0.;
            // Walk to a steady pose with a bent knee, then mimic waiting's decay.
            let omega = 1.3 * turn / STRIDE_LENGTH;
            let stop_frames = ((2. * turn + 2.214) / omega * fps) as usize;
            for _ in 0..stop_frames {
                walk_frame(&mut gait, &mut phase, 1.3, dt);
            }
            assert!(
                gait.knee_l > 0.02 || gait.knee_r > 0.02,
                "fps {fps}: no bent knee before stopping"
            );
            let mut previous = test_angles(&gait);
            for _ in 0..(fps * 2.5) as usize {
                let mut swing = gait.swing + (0. - gait.swing) * (dt * 10.).min(1.);
                if swing.abs() < 1e-3 {
                    swing = 0.;
                }
                gait.advance(swing, dt);
                let now = test_angles(&gait);
                assert!((now.lower_leg_l - previous.lower_leg_l).abs() <= limit);
                assert!((now.lower_leg_r - previous.lower_leg_r).abs() <= limit);
                assert!((0. ..=KNEE_MAX + 1e-5).contains(&now.lower_leg_l));
                assert!((0. ..=KNEE_MAX + 1e-5).contains(&now.lower_leg_r));
                previous = now;
                if gait.swing == 0. && gait.knee_l == 0. && gait.knee_r == 0. {
                    break;
                }
            }
            assert_eq!(gait.swing, 0.);
            assert_eq!(gait.knee_l, 0.);
            assert_eq!(gait.knee_r, 0.);
            assert_eq!(test_angles(&gait), person_angles(0., 0., 0.));
        }

        // Packet gaps: a repeated swing keeps the rate and continues slewing smoothly.
        let dt = 1. / 144.;
        let limit = KNEE_RATE * dt + 1e-4;
        let mut gait = PersonGait::default();
        gait.advance(0.5, dt);
        let after_change = gait.knee_l;
        assert!(after_change > 0.);
        let mut last = after_change;
        for _ in 0..4 {
            gait.advance(0.5, dt);
            assert!((gait.knee_l - last).abs() <= limit);
            assert!(gait.knee_l >= last - 1e-6, "held packet reverses the knee");
            last = gait.knee_l;
        }
        assert!(gait.knee_l > after_change);

        // Abrupt packet steps through a direction reversal stay slew-limited.
        let mut previous_l = gait.knee_l;
        let mut previous_r = gait.knee_r;
        for swing in [
            0.25_f32, 0.5, 0.75, 0.75, 0.5, 0.25, 0.0, -0.25, -0.25, -0.5,
        ] {
            for _ in 0..5 {
                gait.advance(swing, dt);
                assert!((gait.knee_l - previous_l).abs() <= limit + 1e-5);
                assert!((gait.knee_r - previous_r).abs() <= limit + 1e-5);
                previous_l = gait.knee_l;
                previous_r = gait.knee_r;
            }
        }
    }

    #[test]
    fn planted_sole_stays_on_the_ground_and_swing_sole_never_sinks() {
        let (upper, lower) = (TEST_UPPER, TEST_LOWER);
        let hip = upper + lower;
        let straight = person_angles(1., 0., 0.);
        let straight_drop = support_drop(upper, lower, &straight);
        assert!((straight_drop - pelvis_drop(hip, straight.upper_leg_l)).abs() < 1e-5);

        let mut gait = PersonGait::default();
        let mut phase = 0.;
        let dt = 1. / 60.;
        let mut saw_mid_swing = false;
        for frame in 0..(60. * 3.) as usize {
            walk_frame(&mut gait, &mut phase, 1.3, dt);
            if frame < 60 {
                continue;
            }
            let a = test_angles(&gait);
            let reach_l = leg_reach(upper, lower, a.upper_leg_l, a.lower_leg_l);
            let reach_r = leg_reach(upper, lower, a.upper_leg_r, a.lower_leg_r);
            let drop = support_drop(upper, lower, &a);
            assert!((drop - (hip - reach_l.max(reach_r))).abs() < 1e-5);
            let sole_l = hip - drop - reach_l;
            let sole_r = hip - drop - reach_r;
            assert!(
                sole_l >= -1e-5 && sole_r >= -1e-5,
                "a sole sank: left {sole_l}, right {sole_r}"
            );
            assert!(
                sole_l.min(sole_r).abs() < 1e-5,
                "planted sole left the ground: left {sole_l}, right {sole_r}"
            );
            if gait.knee_l > 0.95 * KNEE_MAX {
                saw_mid_swing = true;
                assert!(sole_l > 0.15, "swinging foot not lifted: {sole_l}");
                assert!(sole_r.abs() < 1e-4, "planted sole floating: {sole_r}");
            }
        }
        assert!(saw_mid_swing, "left knee never reached mid-swing");
    }

    #[test]
    fn local_walker_and_remote_puppet_use_the_same_gait_rule() {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use std::time::Duration;
        let dt = 1. / 60.;
        let mut app = App::new();
        app.add_plugins(TimePlugin);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            dt,
        )));
        app.add_systems(Update, sync_person_gait);
        let walker = app
            .world_mut()
            .spawn((
                PedWalker {
                    link: 0,
                    forward: true,
                    progress: 0.,
                    speed: 1.3,
                    jitter: 0.,
                    phase: 0.,
                    swing: 0.,
                    next: None,
                    waiting: false,
                },
                PersonGait::default(),
            ))
            .id();
        let puppet = app
            .world_mut()
            .spawn((
                NpcPedPose {
                    look: 0,
                    position: Vec3::ZERO,
                    yaw: 0.,
                    swing: 0.,
                    roll: 0.,
                },
                PersonGait::default(),
            ))
            .id();
        let mut saw_bend = false;
        for frame in 0..=18 {
            let target = (frame as f32 * dt * 6.).sin();
            // Both input conventions reach PersonGait as the same positive swing.
            if let Some(mut walker) = app.world_mut().get_mut::<PedWalker>(walker) {
                walker.swing = -target * LEG_SWING;
            }
            if let Some(mut pose) = app.world_mut().get_mut::<NpcPedPose>(puppet) {
                pose.swing = -target;
            }
            app.update();
            let walker_gait = *app.world().entity(walker).get::<PersonGait>().unwrap();
            let puppet_gait = *app.world().entity(puppet).get::<PersonGait>().unwrap();
            assert!((walker_gait.swing - puppet_gait.swing).abs() < 1e-6);
            assert!((walker_gait.knee_l - puppet_gait.knee_l).abs() < 1e-6);
            assert!((walker_gait.knee_r - puppet_gait.knee_r).abs() < 1e-6);
            saw_bend |= walker_gait.knee_l > 0.3 || walker_gait.knee_r > 0.3;
        }
        assert!(saw_bend, "the shared gait rule reached a bent knee");
    }

    #[test]
    fn wheel_node_keeps_rest_centre_when_car_and_wheel_move_together() {
        let rig = Transform::from_xyz(0.0, -0.3, 0.0);
        let rest_center = Vec3::new(0.79, 0.39, 1.45);
        let car = Transform::from_xyz(0.0, 0.5, 0.0);
        // Wheel 0.39 m above the car's origin, as the rest height in the car frame.
        let wheel = Transform::from_xyz(0.73, 0.89, 1.4);

        // Drive the car and its wheel through the same yaw and translation.
        let moved_car =
            Transform::from_xyz(10.0, 0.5, 5.0).with_rotation(Quat::from_rotation_y(0.9));
        let offset = car.rotation.inverse() * (wheel.translation - car.translation);
        let moved_wheel = Transform {
            translation: moved_car.translation + moved_car.rotation * offset,
            rotation: moved_car.rotation * (car.rotation.inverse() * wheel.rotation),
            scale: wheel.scale,
        };
        let local = wheel_node_local(moved_car, moved_wheel, rig, rest_center, false);
        let centre = rig.transform_point(local.translation);
        assert!(centre.distance(rest_center) < 1e-4, "{centre:?}");
    }

    #[test]
    fn suspension_moves_wheel_node_height_by_the_same_amount_within_travel() {
        let rig = Transform::from_xyz(0.0, -0.3, 0.0);
        let rest_center = Vec3::new(0.79, 0.39, 1.45);
        let car = Transform::IDENTITY;

        // 5 cm compression moves the node down by 5 cm.
        let compressed = Transform::from_xyz(0.73, 0.34, 1.4);
        let local = wheel_node_local(car, compressed, rig, rest_center, false);
        let centre = rig.transform_point(local.translation);
        let expected = rest_center - Vec3::Y * 0.05;
        assert!(centre.distance(expected) < 1e-4, "{centre:?}");

        // Airborne, the node stays at the top of the travel, X and Z unchanged.
        let airborne = Transform::from_xyz(0.73, 2.0, 1.4);
        let local = wheel_node_local(car, airborne, rig, rest_center, false);
        let centre = rig.transform_point(local.translation);
        let expected = Vec3::new(0.79, 0.39 + WHEEL_TRAVEL, 1.45);
        assert!(centre.distance(expected) < 1e-4, "{centre:?}");
    }

    /// Spins and steers a physical right wheel. The node centre in the car frame must stay
    /// on its GLB rest centre: X and Z within 1 cm for every spin and steer angle.
    #[test]
    fn wheel_node_stays_over_its_rest_centre_when_spinning_and_steering() {
        let rig = Transform::from_xyz(0.0, -0.494, 0.0);
        let car = Transform::from_xyz(10.0, 0.5, 5.0).with_rotation(Quat::from_rotation_y(0.9));
        let anchor = Vec3::new(0.835, -0.104, 1.45);
        let rest_center = anchor + Vec3::X * 0.06;
        let rest_rotation = Quat::from_rotation_z(-FRAC_PI_2);
        let wheel_at = |steer: f32, spin: f32| {
            car.mul_transform(Transform {
                translation: anchor,
                rotation: Quat::from_rotation_y(steer)
                    * rest_rotation
                    * Quat::from_rotation_y(spin),
                scale: Vec3::ONE,
            })
        };
        for step in 0..=24 {
            let spin = step as f32 * std::f32::consts::PI / 12.;
            for steer in [-0.5_f32, 0.0, 0.5] {
                let local = wheel_node_local(car, wheel_at(steer, spin), rig, rest_center, false);
                let centre = rig.transform_point(local.translation);
                let xz = Vec2::new(centre.x - rest_center.x, centre.z - rest_center.z).length();
                assert!(
                    xz < 0.01,
                    "spin {spin} steer {steer}: {xz} m off the rest centre"
                );
            }
        }
    }

    /// Physical car with the wheel rig of a hijacked car, stepped by rapier. The GLB rest
    /// centres sit 6 cm outboard of the physical anchors, as the real models do, and each
    /// wheel node has a mesh child named like the GLB's (`wheel_L_mesh`).
    /// Returns the app, the car and the expected car-frame rest centre of each wheel node.
    fn physical_wheel_app(
        spawn_height: f32,
        roll: f32,
        speed: f32,
    ) -> (App, Entity, Vec<(&'static str, Vec3)>) {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use bevy_rapier3d::prelude::{
            Collider, Friction, NoUserData, RapierPhysicsPlugin, RigidBody, TimestepMode, Velocity,
        };

        let spec = bevy_garage_car::CarSpec::default();
        let ground_offset = spec.ground_offset();
        let mut app = App::new();
        app.add_plugins((
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ));
        app.insert_resource(TimestepMode::Fixed {
            dt: 1.0 / 60.0,
            substeps: 4,
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f32(1.0 / 60.0),
        ));
        app.add_systems(Update, link_physical_wheel_nodes)
            .add_systems(
                PostUpdate,
                sync_physical_wheel_nodes
                    .after(PhysicsSet::Writeback)
                    .before(TransformSystems::Propagate),
            );
        app.world_mut().spawn((
            Transform::from_xyz(0., -0.5, 0.),
            RigidBody::Fixed,
            Collider::cuboid(20., 0.5, 20.),
            Friction::coefficient(1.0),
        ));
        let wheel_scene = Handle::<WorldAsset>::default();
        let car = {
            let mut commands = app.world_mut().commands();
            bevy_garage_car::spawn_car_with_spec(
                &mut commands,
                None,
                &wheel_scene,
                true,
                Transform::from_xyz(0., ground_offset + spawn_height, 0.)
                    .with_rotation(Quat::from_rotation_z(roll) * Quat::from_rotation_y(1.0)),
                bevy_garage_car::CarSpec::default(),
                1000.,
            )
        };
        app.world_mut().flush();
        app.finish();
        app.world_mut()
            .entity_mut(car)
            .insert(Velocity::linear(Vec3::Z * speed));
        let rig = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0., -ground_offset, 0.),
                PhysicalWheelRig::new(car),
                ChildOf(car),
            ))
            .id();
        let names = ["wheel_FR", "wheel_FL", "wheel_RR", "wheel_RL"];
        let mut expected = Vec::new();
        for (mount, name) in spec.wheel_mount.iter().zip(names) {
            let glb_offset = Vec3::X * 0.06 * mount.anchor.x.signum();
            let node = app
                .world_mut()
                .spawn((
                    Name::new(name),
                    Transform::from_translation(
                        mount.anchor + glb_offset + Vec3::Y * ground_offset,
                    ),
                    ChildOf(rig),
                ))
                .id();
            app.world_mut().spawn((
                Name::new("wheel_L_mesh"),
                Transform::IDENTITY,
                ChildOf(node),
            ));
            expected.push((name, mount.anchor + glb_offset));
        }
        (app, car, expected)
    }

    /// Car-frame centre and axle (node X) of every wheel node, read from its global transform.
    fn wheel_node_poses(app: &mut App, car: Entity) -> Vec<(String, Vec3, Vec3)> {
        let world = app.world_mut();
        let car_affine = world
            .get::<GlobalTransform>(car)
            .expect("car GlobalTransform")
            .affine();
        let mut query = world.query::<(&Name, &GlobalTransform, &WheelNodeLink)>();
        query
            .iter(world)
            .map(|(name, global, _)| {
                let inverse = car_affine.inverse();
                let centre = inverse.transform_point3(global.translation());
                let axle = inverse.transform_vector3(global.rotation() * Vec3::X);
                (name.as_str().to_string(), centre, axle)
            })
            .collect()
    }

    #[test]
    fn physical_wheel_nodes_stay_in_the_arch_through_landing_and_driving() {
        // Spawned 1.5 m up, rolled 0.3 rad and moving: the links are made in the air.
        let (mut app, car, expected) = physical_wheel_app(1.5, 0.3, 8.0);
        let mut worst_xz: f32 = 0.0;
        let mut worst_y: f32 = 0.0;
        for frame in 0..600 {
            app.update();
            if frame < 2 {
                continue;
            }
            let poses = wheel_node_poses(&mut app, car);
            assert_eq!(poses.len(), 4, "linked wheel nodes {poses:?}");
            for (name, centre, _) in &poses {
                let (_, rest) = expected
                    .iter()
                    .find(|(n, _)| n == name)
                    .expect("known wheel");
                let dx = (centre.x - rest.x).abs();
                let dz = (centre.z - rest.z).abs();
                worst_xz = worst_xz.max(dx).max(dz);
                worst_y = worst_y.max((centre.y - rest.y).abs());
                assert!(
                    dx < 0.01 && dz < 0.01,
                    "frame {frame}: {name} at {centre:?}, rest {rest:?} (xz {dx}, {dz})"
                );
                assert!(
                    (centre.y - rest.y).abs() <= 0.2 + 0.01,
                    "frame {frame}: {name} height {centre:?}, rest {rest:?}"
                );
            }
        }
        for (name, centre, axle) in wheel_node_poses(&mut app, car) {
            let (_, rest) = expected
                .iter()
                .find(|(n, _)| *n == name)
                .expect("known wheel");
            assert!(
                (centre.y - rest.y).abs() < 0.05,
                "{name} settled at {centre:?}, rest {rest:?} (worst xz {worst_xz}, y {worst_y})"
            );
            // The rest rotation maps the node onto the car's axle direction.
            assert!(
                axle.x.abs() > 0.99,
                "{name} axle {axle:?} is not along the car X axis"
            );
        }
        // The GLB mesh child is never written; only the wheel node moves.
        let world = app.world_mut();
        let mut meshes = world.query::<(&Name, &Transform)>();
        for (name, tf) in meshes.iter(world) {
            if name.as_str() == "wheel_L_mesh" {
                assert_eq!(*tf, Transform::IDENTITY, "mesh child was moved");
            }
        }
    }

    #[test]
    fn car_far_switch_has_hysteresis() {
        // 45 m를 넘으면 원거리로, 40 m 아래로 와야 근거리로 돌아간다
        assert!(!car_far_state(44.9, false, 45.0, 5.0));
        assert!(car_far_state(45.1, false, 45.0, 5.0));
        assert!(car_far_state(42.0, true, 45.0, 5.0));
        assert!(!car_far_state(39.9, true, 45.0, 5.0));
    }

    #[test]
    fn car_paint_index_matches_spawn_rule() {
        assert_eq!(car_paint_index(VehicleKind::Bus, 7), BUS_PAINT_INDEX);
        assert_eq!(car_paint_index(VehicleKind::Sedan, BODY_COLORS.len() + 2), 2);
    }
}
