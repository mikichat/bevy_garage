// 도보 플레이어 캐릭터 이동과 차량 탑승·하차(Player 마커 이동)를 처리하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{Car, CarWheels, Player, CAR_TRAINING_GROUP, STATIC_GROUP};
use bevy_rapier3d::prelude::*;
use std::f32::consts::TAU;

use crate::hijack::queue_wheel_body_contacts;
use crate::{
    chunk_of, ChunkMember, HijackRequest, NpcCar, VehicleColor, VehicleKind, ENTER_RANGE,
};

/// Sideways offset of the exit spot from the car center: sedan half width 0.95 m,
/// with extra room so a wider hijacked bus also clears the foot-character capsule
/// (car local +X is left).
const EXIT_OFFSET: f32 = 2.0;
/// Walking speed in meters per second.
const WALK_SPEED: f32 = 4.0;
/// Sprinting speed in meters per second while Shift is held.
const RUN_SPEED: f32 = 8.0;
/// Exiting is refused while the car moves horizontally faster than this (m/s).
const MAX_EXIT_SPEED: f32 = 3.0;
/// Tank-style turn rate in radians per second.
const TURN_SPEED: f32 = 2.5;
/// Downward acceleration in meters per second squared.
const GRAVITY: f32 = 9.81;
/// Maximum falling speed in meters per second.
const TERMINAL_SPEED: f32 = 50.0;
/// Upward speed at takeoff in meters per second; the apex v*v / 2g is about 1.38 m.
const JUMP_SPEED: f32 = 5.2;
/// Seconds after leaving the ground during which a jump is still allowed.
const COYOTE_TIME: f32 = 0.1;
/// Capsule radius and cylindrical half height: total height 2 * (0.6 + 0.3) = 1.8 m.
const CHARACTER_RADIUS: f32 = 0.3;
const CHARACTER_HALF_HEIGHT: f32 = 0.6;
/// Height of the capsule center above the character's feet.
const CHARACTER_CENTER_HEIGHT: f32 = CHARACTER_HALF_HEIGHT + CHARACTER_RADIUS;
/// Ground surface height (the road graph lies on y = 0).
const GROUND_Y: f32 = 0.0;

// Humanoid visual layout relative to the character root (capsule center, feet at -0.9 m).
const HEAD_RADIUS: f32 = 0.14;
/// Head center relative to the upper-body pivot.
const HEAD_CENTER_Y: f32 = 0.64;
const UPPER_BODY_PIVOT_Y: f32 = 0.11;
const TORSO_CENTER_Y: f32 = 0.25;
const PELVIS_CENTER_Y: f32 = 0.03;
const SHOULDER_X: f32 = 0.255;
const SHOULDER_Y: f32 = 0.43;
const UPPER_ARM_LENGTH: f32 = 0.30;
const HIP_X: f32 = 0.10;
const HIP_PIVOT_Y: f32 = -0.05;
/// Knee pivot relative to the hip pivot (thigh length 0.40 m).
const KNEE_PIVOT_Y: f32 = -0.40;

// Gait parameters: walking uses small amplitudes, running larger ones.
pub(crate) const STRIDE_WALK: f32 = 1.35;
pub(crate) const STRIDE_RUN: f32 = 1.9;
const LEG_SWING_WALK: f32 = 0.42;
const LEG_SWING_RUN: f32 = 0.85;
const ARM_SWING_WALK: f32 = 0.32;
const ARM_SWING_RUN: f32 = 0.75;
const ELBOW_BEND_WALK: f32 = 0.12;
const ELBOW_BEND_RUN: f32 = 1.05;
const TORSO_LEAN_WALK: f32 = 0.03;
const TORSO_LEAN_RUN: f32 = 0.2;
const BOB_WALK: f32 = 0.025;
const BOB_RUN: f32 = 0.06;
/// 1/s rate at which the gait amplitude blends in or out.
const GAIT_BLEND_RATE: f32 = 12.0;
/// 1/s rate at which the jump pose blends in or out.
const AIR_BLEND_RATE: f32 = 10.0;
// Jump pose: arms raised forward, thighs tucked with the knees bent.
const AIR_ARM_RAISE: f32 = -2.6;
const AIR_HIP_TUCK: f32 = -0.8;
const AIR_KNEE_BEND: f32 = 1.0;
/// Horizontal speed (m/s) below which the character counts as standing still.
const MIN_MOVE_SPEED: f32 = 0.05;

/// Marks the on-foot character entity.
#[derive(Component)]
pub struct FootCharacter;

/// Vertical velocity of the on-foot character, stored on the character so every
/// fresh spawn starts at rest.
#[derive(Component, Default)]
pub struct FootMotion {
    pub vertical_velocity: f32,
    /// Seconds left in which Space still counts as a jump from the ground.
    pub coyote_timer: f32,
}

/// Gait state of the on-foot humanoid. `phase` advances with actual horizontal
/// movement; `blend` fades the swing in and out and `run_blend` blends walk to run.
#[derive(Component, Debug)]
pub struct FootAnimation {
    pub phase: f32,
    pub blend: f32,
    pub run_blend: f32,
    /// 0 on the ground, 1 when fully in the jump pose while airborne.
    pub air_blend: f32,
    /// Character root position at the last animation update.
    pub last_position: Vec3,
}

impl FootAnimation {
    pub fn new(position: Vec3) -> Self {
        Self {
            phase: 0.0,
            blend: 0.0,
            run_blend: 0.0,
            air_blend: 0.0,
            last_position: position,
        }
    }
}

/// Marks visual child parts that the gait animation rotates or bobs.
#[derive(Component)]
pub struct FootPart;

/// Entity handles for the animated humanoid hierarchy, stored on the character root.
#[derive(Component, Debug)]
pub struct FootRig {
    /// Pivot holding every primitive body part; `hero.rs` hides it once the GLB is ready.
    pub(crate) visual_root: Entity,
    upper_body: Entity,
    left_leg: Entity,
    right_leg: Entity,
    left_knee: Entity,
    right_knee: Entity,
    left_arm: Entity,
    right_arm: Entity,
    left_elbow: Entity,
    right_elbow: Entity,
}

/// Limb angles and upper-body bob for one frame of the gait.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FootPose {
    left_leg: f32,
    right_leg: f32,
    left_knee: f32,
    right_knee: f32,
    left_arm: f32,
    right_arm: f32,
    elbow_bend: f32,
    torso_lean: f32,
    bob: f32,
}

/// Advances `phase` by the distance actually moved horizontally and eases the
/// gait blend toward walking, running or rest.
fn advance_foot_animation(anim: &mut FootAnimation, moved: f32, running: bool, dt: f32) {
    if dt <= 0.0 {
        return;
    }
    let speed = moved / dt;
    let moving = speed > MIN_MOVE_SPEED;
    let blend_target = if moving { 1.0 } else { 0.0 };
    let run_target = if moving && running { 1.0 } else { 0.0 };
    let ease = (dt * GAIT_BLEND_RATE).min(1.0);
    anim.blend += (blend_target - anim.blend) * ease;
    anim.run_blend += (run_target - anim.run_blend) * ease;
    if moving {
        let stride = STRIDE_WALK + (STRIDE_RUN - STRIDE_WALK) * anim.run_blend;
        anim.phase = (anim.phase + moved * TAU / stride).rem_euclid(TAU);
    } else if anim.blend < 1e-3 {
        // Fully settled at rest: snap so the base pose is exact.
        anim.blend = 0.0;
        anim.run_blend = 0.0;
    }
}

/// Pose held in the air: arms raised forward, thighs tucked and knees bent.
const AIR_POSE: FootPose = FootPose {
    left_leg: AIR_HIP_TUCK,
    right_leg: AIR_HIP_TUCK,
    left_knee: AIR_KNEE_BEND,
    right_knee: AIR_KNEE_BEND,
    left_arm: AIR_ARM_RAISE,
    right_arm: AIR_ARM_RAISE,
    elbow_bend: 0.0,
    torso_lean: 0.0,
    bob: 0.0,
};

/// Eases the jump pose in while airborne and back out after landing. Snaps to
/// exactly zero once settled so the standing pose is restored exactly.
fn advance_air_blend(anim: &mut FootAnimation, airborne: bool, dt: f32) {
    let target = if airborne { 1.0 } else { 0.0 };
    anim.air_blend += (target - anim.air_blend) * (dt * AIR_BLEND_RATE).min(1.0);
    if !airborne && anim.air_blend < 1e-3 {
        anim.air_blend = 0.0;
    }
}

/// Linear blend of two poses; `t = 0` returns `a` unchanged.
fn lerp_pose(a: FootPose, b: FootPose, t: f32) -> FootPose {
    let mix = |x: f32, y: f32| x + (y - x) * t;
    FootPose {
        left_leg: mix(a.left_leg, b.left_leg),
        right_leg: mix(a.right_leg, b.right_leg),
        left_knee: mix(a.left_knee, b.left_knee),
        right_knee: mix(a.right_knee, b.right_knee),
        left_arm: mix(a.left_arm, b.left_arm),
        right_arm: mix(a.right_arm, b.right_arm),
        elbow_bend: mix(a.elbow_bend, b.elbow_bend),
        torso_lean: mix(a.torso_lean, b.torso_lean),
        bob: mix(a.bob, b.bob),
    }
}

/// Final pose for this frame: the gait blended toward the jump pose.
fn foot_pose(anim: &FootAnimation) -> FootPose {
    lerp_pose(gait_pose(anim), AIR_POSE, anim.air_blend)
}

/// Computes limb angles and upper-body bob from the current gait state.
fn gait_pose(anim: &FootAnimation) -> FootPose {
    if anim.blend <= 0.0 {
        return FootPose::default();
    }
    let swing = anim.phase.sin();
    let leg_amp = LEG_SWING_WALK + (LEG_SWING_RUN - LEG_SWING_WALK) * anim.run_blend;
    let arm_amp = ARM_SWING_WALK + (ARM_SWING_RUN - ARM_SWING_WALK) * anim.run_blend;
    let elbow = ELBOW_BEND_WALK + (ELBOW_BEND_RUN - ELBOW_BEND_WALK) * anim.run_blend;
    let lean = TORSO_LEAN_WALK + (TORSO_LEAN_RUN - TORSO_LEAN_WALK) * anim.run_blend;
    let bob_amp = BOB_WALK + (BOB_RUN - BOB_WALK) * anim.run_blend;
    let leg = swing * leg_amp * anim.blend;
    let arm = swing * arm_amp * anim.blend;
    FootPose {
        left_leg: leg,
        right_leg: -leg,
        left_arm: -arm,
        right_arm: arm,
        elbow_bend: -elbow * anim.blend,
        torso_lean: lean * anim.blend,
        bob: bob_amp * anim.blend * 0.5 * (1.0 + (2.0 * anim.phase).cos()),
        ..FootPose::default()
    }
}

/// Marks the car left behind by an exited player, remembering its wheel
/// entities so the parking helper can stop their spin while the player walks.
#[derive(Component)]
pub struct ParkedCar {
    wheels: Option<[Entity; 4]>,
}

impl ParkedCar {
    /// Tags a car as parked, optionally remembering its wheel entities.
    pub fn new(wheels: Option<[Entity; 4]>) -> Self {
        Self { wheels }
    }

    /// Wheel entities stopped while the car remains parked.
    pub fn wheels(&self) -> Option<[Entity; 4]> {
        self.wheels
    }
}

/// Mesh and material handles shared by every on-foot character spawn.
pub struct FootAssets {
    torso_mesh: Handle<Mesh>,
    pelvis_mesh: Handle<Mesh>,
    head_mesh: Handle<Mesh>,
    hair_mesh: Handle<Mesh>,
    upper_arm_mesh: Handle<Mesh>,
    lower_arm_mesh: Handle<Mesh>,
    hand_mesh: Handle<Mesh>,
    thigh_mesh: Handle<Mesh>,
    shin_mesh: Handle<Mesh>,
    shoe_mesh: Handle<Mesh>,
    skin_material: Handle<StandardMaterial>,
    hair_material: Handle<StandardMaterial>,
    jacket_material: Handle<StandardMaterial>,
    pants_material: Handle<StandardMaterial>,
    shoe_material: Handle<StandardMaterial>,
}

impl FootAssets {
    fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let mat = |materials: &mut Assets<StandardMaterial>, hex: &str, roughness: f32| {
            materials.add(StandardMaterial {
                base_color: Srgba::hex(hex).unwrap().into(),
                perceptual_roughness: roughness,
                ..default()
            })
        };
        Self {
            torso_mesh: meshes.add(Cuboid::new(0.40, 0.50, 0.24)),
            pelvis_mesh: meshes.add(Cuboid::new(0.36, 0.18, 0.23)),
            head_mesh: meshes.add(Sphere::new(HEAD_RADIUS)),
            hair_mesh: meshes.add(Sphere::new(HEAD_RADIUS + 0.012)),
            upper_arm_mesh: meshes.add(Cuboid::new(0.11, UPPER_ARM_LENGTH, 0.12)),
            lower_arm_mesh: meshes.add(Cuboid::new(0.095, 0.26, 0.105)),
            hand_mesh: meshes.add(Sphere::new(0.055)),
            thigh_mesh: meshes.add(Cuboid::new(0.15, 0.40, 0.17)),
            shin_mesh: meshes.add(Cuboid::new(0.12, 0.38, 0.13)),
            shoe_mesh: meshes.add(Cuboid::new(0.13, 0.08, 0.25)),
            // Player palette chosen to differ from the NPC pedestrian colors.
            skin_material: mat(materials, "f1c27d", 0.75),
            hair_material: mat(materials, "2b1b12", 0.85),
            jacket_material: mat(materials, "d81b60", 0.7),
            pants_material: mat(materials, "1b1f2a", 0.85),
            shoe_material: mat(materials, "f5f5f5", 0.7),
        }
    }
}

/// Yaw angle from the local +Z forward direction of `rotation`, in radians.
fn forward_yaw(rotation: &Quat) -> f32 {
    let forward = *rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

/// Sideways exit spot: 2.0 m along the car's local +X (left), at ground height,
/// facing the car's yaw only.
fn exit_transform(car_tf: &Transform, ground_y: f32) -> Transform {
    let left = car_tf.rotation * Vec3::X;
    let mut translation = car_tf.translation + left * EXIT_OFFSET;
    translation.y = ground_y + CHARACTER_CENTER_HEIGHT;
    let rotation = Quat::from_rotation_y(forward_yaw(&car_tf.rotation));
    Transform::from_translation(translation).with_rotation(rotation)
}

/// Horizontal distance from `origin` to the rotated body rectangle of a vehicle
/// with the given kind. `transform.translation` is the vehicle center.
pub(crate) fn vehicle_body_distance(origin: Vec3, transform: &Transform, kind: VehicleKind) -> f32 {
    let dims = kind.dims();
    let rel = origin - transform.translation;
    let rel = Vec3::new(rel.x, 0.0, rel.z);
    let yaw = forward_yaw(&transform.rotation);
    let local = Quat::from_rotation_y(-yaw) * rel;
    let half_width = dims.width * 0.5;
    let half_length = dims.length * 0.5;
    let outside_x = (local.x.abs() - half_width).max(0.0);
    let outside_z = (local.z.abs() - half_length).max(0.0);
    (outside_x * outside_x + outside_z * outside_z).sqrt()
}

/// Horizontal entry distance: body rectangle when the vehicle has a kind,
/// center point otherwise.
pub(crate) fn vehicle_entry_distance(
    origin: Vec3,
    transform: &Transform,
    kind: Option<VehicleKind>,
) -> f32 {
    match kind {
        Some(kind) => vehicle_body_distance(origin, transform, kind),
        None => {
            let delta = origin - transform.translation;
            Vec2::new(delta.x, delta.z).length()
        }
    }
}

/// Nearest candidate within `range` as `(index, horizontal distance)`.
fn nearest_candidate(
    origin: Vec3,
    candidates: &[(Transform, Option<VehicleKind>)],
    range: f32,
) -> Option<(usize, f32)> {
    candidates
        .iter()
        .enumerate()
        .filter_map(|(i, (transform, kind))| {
            let distance = vehicle_entry_distance(origin, transform, *kind);
            (distance <= range).then_some((i, distance))
        })
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
}

/// Which entity F targets while on foot: an index into the physical-car list
/// or into the NPC-car list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryTarget {
    Car(usize),
    Npc(usize),
}

/// Picks the nearest candidate within `range` across physical cars and NPC
/// cars, measured horizontally (x/z); a vehicle kind measures to the body
/// rectangle and a missing kind falls back to the center. A physical car wins a
/// distance tie.
fn choose_entry(
    origin: Vec3,
    cars: &[(Transform, Option<VehicleKind>)],
    npcs: &[(Transform, Option<VehicleKind>)],
    range: f32,
) -> Option<EntryTarget> {
    let nearest_car = nearest_candidate(origin, cars, range);
    let nearest_npc = nearest_candidate(origin, npcs, range);
    match (nearest_car, nearest_npc) {
        (Some((car, car_distance)), Some((npc, npc_distance))) => {
            if car_distance <= npc_distance {
                Some(EntryTarget::Car(car))
            } else {
                Some(EntryTarget::Npc(npc))
            }
        }
        (Some((car, _)), None) => Some(EntryTarget::Car(car)),
        (None, Some((npc, _))) => Some(EntryTarget::Npc(npc)),
        (None, None) => None,
    }
}

/// Tank-style planar step: rotate by `turn_input`, then move along the new
/// forward direction by `forward_input` at walk or run speed.
fn foot_step(yaw: f32, forward_input: f32, turn_input: f32, running: bool, dt: f32) -> (f32, Vec3) {
    let new_yaw = yaw + turn_input.clamp(-1., 1.) * TURN_SPEED * dt;
    let speed = if running { RUN_SPEED } else { WALK_SPEED };
    let forward = Vec3::new(new_yaw.sin(), 0., new_yaw.cos());
    let delta = forward * (forward_input.clamp(-1., 1.) * speed * dt);
    (new_yaw, delta)
}

/// Signed input axis from two positive and two negative keys; holding both
/// directions cancels out.
fn key_axis(
    input: &ButtonInput<KeyCode>,
    positive_a: KeyCode,
    positive_b: KeyCode,
    negative_a: KeyCode,
    negative_b: KeyCode,
) -> f32 {
    let positive = input.pressed(positive_a) || input.pressed(positive_b);
    let negative = input.pressed(negative_a) || input.pressed(negative_b);
    if positive == negative {
        0.0
    } else if positive {
        1.0
    } else {
        -1.0
    }
}

/// Axes locked on a parked car: only horizontal motion is held. Rotation and
/// vertical motion stay free so the car settles onto its suspension; pinning the
/// rotation instead left the car tilted and released a kick when it was re-boarded.
pub fn parked_locked_axes() -> LockedAxes {
    LockedAxes::TRANSLATION_LOCKED_X | LockedAxes::TRANSLATION_LOCKED_Z
}

/// Whether the driver may step out at the given horizontal car speed.
fn exit_allowed(planar_speed: f32) -> bool {
    planar_speed <= MAX_EXIT_SPEED
}

/// Cancels the parked car's planar/angular velocity and its wheels' motion.
///
/// The pedals are left neutral (`gas = 0, brake = 0, steering = 0`) so the car
/// model applies no engine or brake torque while the player is on foot. The
/// player may still exit while the car is rolling slowly, so the parked car
/// also keeps its horizontal motion locked and its residual planar, angular and
/// wheel velocities cleared every frame until it is entered again. Clearing the
/// angular velocity damps the car's rocking while it still settles.
fn stop_parked_car(
    velocities: &mut Query<&mut Velocity>,
    car_entity: Entity,
    wheels: Option<[Entity; 4]>,
) {
    if let Ok(mut velocity) = velocities.get_mut(car_entity) {
        velocity.linear.x = 0.;
        velocity.linear.z = 0.;
        velocity.angular = Vec3::ZERO;
    }
    if let Some(wheels) = wheels {
        for wheel_entity in wheels {
            if let Ok(mut velocity) = velocities.get_mut(wheel_entity) {
                velocity.linear = Vec3::ZERO;
                velocity.angular = Vec3::ZERO;
            }
        }
    }
}

/// Gets in / out of the nearest car, moving the `Player` marker.
///
/// Despawning the character on enter (instead of hiding it) keeps no stray
/// kinematic collider or camera target around while driving; a fresh character
/// with rest-state motion is spawned on exit.
/// On-foot character entities eligible to enter a nearby car.
type EntryCharactersQuery<'w, 's> =
    Query<'w, 's, (Entity, &'static Transform), (With<Player>, With<FootCharacter>)>;
/// Physical cars that the player can enter or exit.
type EntryCarsQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Transform,
        &'static mut Car,
        Option<&'static Player>,
        Option<&'static CarWheels>,
        Option<&'static ParkedCar>,
        Option<&'static VehicleKind>,
    ),
>;
/// Ambient NPC cars that the on-foot player can try to hijack.
type EntryNpcsQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Transform,
        &'static NpcCar,
        Option<&'static VehicleKind>,
        Option<&'static VehicleColor>,
    ),
    Without<Car>,
>;
/// Candidate physical car for entering: entity, transform, kind, parked flag and wheels.
type EntryCandidate = (
    Entity,
    Transform,
    Option<VehicleKind>,
    bool,
    Option<[Entity; 4]>,
);

#[allow(clippy::too_many_arguments)]
pub fn enter_exit_car_system(
    mut commands: Commands,
    input: Res<ButtonInput<KeyCode>>,
    characters: EntryCharactersQuery,
    mut cars: EntryCarsQuery,
    npcs: EntryNpcsQuery,
    mut velocities: Query<&mut Velocity>,
    parked_cars: Query<(Entity, &ParkedCar)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut assets: Local<Option<FootAssets>>,
    mut hijack_requests: MessageWriter<HijackRequest>,
) {
    for (entity, parked) in &parked_cars {
        stop_parked_car(&mut velocities, entity, parked.wheels);
    }

    let f_pressed = input.just_pressed(KeyCode::KeyF);

    if let Ok((character_entity, character_tf)) = characters.single() {
        // On foot: F enters the nearest `Car` within range.
        if !f_pressed {
            return;
        }
        let mut candidates: Vec<EntryCandidate> = Vec::new();
        for (entity, tf, _car, _player, wheels, parked, kind) in cars.iter_mut() {
            candidates.push((
                entity,
                *tf,
                kind.copied(),
                parked.is_some(),
                wheels.map(|w| w.entities),
            ));
        }
        let car_entries: Vec<(Transform, Option<VehicleKind>)> = candidates
            .iter()
            .map(|(_, tf, kind, _, _)| (*tf, *kind))
            .collect();
        let npc_candidates: Vec<(Entity, Transform, f32, VehicleKind, usize)> = npcs
            .iter()
            .map(|(entity, tf, npc, kind, color)| {
                (
                    entity,
                    *tf,
                    npc.speed,
                    kind.copied().unwrap_or(VehicleKind::Sedan),
                    color.map_or(0, |c| c.0),
                )
            })
            .collect();
        let npc_entries: Vec<(Transform, Option<VehicleKind>)> = npc_candidates
            .iter()
            .map(|(_, tf, _, kind, _)| (*tf, Some(*kind)))
            .collect();
        let Some(target) = choose_entry(
            character_tf.translation,
            &car_entries,
            &npc_entries,
            ENTER_RANGE,
        ) else {
            return;
        };
        let index = match target {
            EntryTarget::Car(index) => index,
            EntryTarget::Npc(index) => {
                let (npc_entity, transform, speed, kind, color_index) = npc_candidates[index];
                hijack_requests.write(HijackRequest {
                    npc: npc_entity,
                    transform,
                    speed,
                    kind,
                    color_index,
                });
                commands.entity(character_entity).despawn();
                return;
            }
        };
        let (car_entity, _, _, was_parked, wheels) = candidates[index];
        commands.entity(car_entity).insert(Player);
        if was_parked {
            commands.entity(car_entity).remove::<LockedAxes>();
            commands.entity(car_entity).remove::<ParkedCar>();
            commands.entity(car_entity).remove::<ChunkMember>();
            // Driving again: the body leaves the obstacle group and wheel contacts return.
            commands
                .entity(car_entity)
                .insert(CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP));
            queue_wheel_body_contacts(&mut commands, car_entity, true);
            if let Some(wheels) = wheels {
                for wheel in wheels {
                    commands.entity(wheel).remove::<ChunkMember>();
                }
            }
        }
        commands.entity(character_entity).despawn();
        if let Ok((_, _, mut car, _, _, _, _)) = cars.get_mut(car_entity) {
            // Start driving from neutral controls.
            car.gas = 0.;
            car.brake = 0.;
            car.steering = 0.;
        }
        return;
    }

    // In a car: F exits only when there is a player car and no on-foot player,
    // so entering and exiting cannot happen on the same frame.
    if !f_pressed {
        return;
    }
    let in_car = {
        let mut found = None;
        for (entity, tf, _car, player, wheels, _parked, _kind) in cars.iter_mut() {
            if player.is_some() {
                found = Some((entity, *tf, wheels.map(|w| w.entities)));
                break;
            }
        }
        found
    };
    let Some((car_entity, car_tf, wheels)) = in_car else {
        return;
    };

    // Refuse to step out of a fast-moving car.
    let planar_speed = velocities
        .get_mut(car_entity)
        .map(|v| v.linear.xz().length())
        .unwrap_or(0.);
    if !exit_allowed(planar_speed) {
        return;
    }

    let car_chunk = chunk_of(car_tf.translation);
    commands.entity(car_entity).remove::<Player>();
    commands.entity(car_entity).insert((
        ParkedCar { wheels },
        parked_locked_axes(),
        ChunkMember(car_chunk),
        // A parked car is an obstacle for other cars, like a network-parked car.
        CollisionGroups::new(STATIC_GROUP, Group::ALL),
    ));
    queue_wheel_body_contacts(&mut commands, car_entity, false);
    if let Some(wheels) = wheels {
        // Tag the wheels with the same chunk so unloading the parked car's
        // chunk despawns the body and all four wheels together.
        for wheel in wheels {
            commands.entity(wheel).insert(ChunkMember(car_chunk));
        }
    }
    if let Ok((_, _, mut car, _, _, _, _)) = cars.get_mut(car_entity) {
        // Leave the pedals neutral while the player is on foot so the car gets
        // neither engine nor brake torque.
        car.gas = 0.;
        car.brake = 0.;
        car.steering = 0.;
    }
    stop_parked_car(&mut velocities, car_entity, wheels);

    if assets.is_none() {
        *assets = Some(FootAssets::build(&mut meshes, &mut materials));
    }
    let foot_assets = assets.as_ref().unwrap();
    let transform = exit_transform(&car_tf, GROUND_Y);

    spawn_foot_player(&mut commands, foot_assets, transform);
}

/// Spawns a pivot marker child with an explicit translation and rotation.
fn spawn_foot_pivot_at(
    commands: &mut Commands,
    parent: Entity,
    translation: Vec3,
    rotation: Quat,
) -> Entity {
    commands
        .spawn((
            FootPart,
            Transform::from_translation(translation).with_rotation(rotation),
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id()
}

/// Spawns a static mesh child of a foot pivot.
fn spawn_foot_mesh(
    commands: &mut Commands,
    parent: Entity,
    mesh: &Handle<Mesh>,
    material: &Handle<StandardMaterial>,
    transform: Transform,
) -> Entity {
    commands
        .spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            transform,
            Visibility::Inherited,
            ChildOf(parent),
        ))
        .id()
}

/// Builds one leg: hip pivot with thigh, shin and shoe children, rotated by
/// `swing` around the hip for a posed or rest character.
/// Builds one leg: a hip pivot holding the thigh, and a knee pivot holding the
/// shin and shoe so the knee can bend. Returns the hip and knee pivots.
fn spawn_foot_leg(
    commands: &mut Commands,
    visual_root: Entity,
    assets: &FootAssets,
    x: f32,
    swing: f32,
    knee_bend: f32,
) -> (Entity, Entity) {
    let hip = spawn_foot_pivot_at(
        commands,
        visual_root,
        Vec3::new(x, HIP_PIVOT_Y, 0.0),
        Quat::from_rotation_x(swing),
    );
    spawn_foot_mesh(
        commands,
        hip,
        &assets.thigh_mesh,
        &assets.pants_material,
        Transform::from_xyz(0.0, -0.20, 0.0),
    );
    let knee = spawn_foot_pivot_at(
        commands,
        hip,
        Vec3::new(0.0, KNEE_PIVOT_Y, 0.0),
        Quat::from_rotation_x(knee_bend),
    );
    spawn_foot_mesh(
        commands,
        knee,
        &assets.shin_mesh,
        &assets.pants_material,
        Transform::from_xyz(0.0, -0.21, 0.0),
    );
    spawn_foot_mesh(
        commands,
        knee,
        &assets.shoe_mesh,
        &assets.shoe_material,
        Transform::from_xyz(0.0, -0.46, 0.04),
    );
    (hip, knee)
}

/// Builds one arm: shoulder pivot with upper arm and an elbow pivot holding the
/// lower arm and hand, rotated by the arm swing and elbow bend.
fn spawn_foot_arm(
    commands: &mut Commands,
    upper_body: Entity,
    assets: &FootAssets,
    x: f32,
    arm_swing: f32,
    elbow_bend: f32,
) -> (Entity, Entity) {
    let shoulder = spawn_foot_pivot_at(
        commands,
        upper_body,
        Vec3::new(x, SHOULDER_Y, 0.0),
        Quat::from_rotation_x(arm_swing),
    );
    spawn_foot_mesh(
        commands,
        shoulder,
        &assets.upper_arm_mesh,
        &assets.jacket_material,
        Transform::from_xyz(0.0, -UPPER_ARM_LENGTH * 0.5, 0.0),
    );
    let elbow = spawn_foot_pivot_at(
        commands,
        shoulder,
        Vec3::new(0.0, -UPPER_ARM_LENGTH, 0.0),
        Quat::from_rotation_x(elbow_bend),
    );
    spawn_foot_mesh(
        commands,
        elbow,
        &assets.lower_arm_mesh,
        &assets.jacket_material,
        Transform::from_xyz(0.0, -0.13, 0.0),
    );
    spawn_foot_mesh(
        commands,
        elbow,
        &assets.hand_mesh,
        &assets.skin_material,
        Transform::from_xyz(0.0, -0.28, 0.0),
    );
    (shoulder, elbow)
}

/// Builds the humanoid visual hierarchy under the character root with the given
/// gait pose (the default pose is the rest stance) and returns its pivot
/// handles. The feet sit at local y = -0.9 m and the hair tops out near +0.9 m,
/// so the figure is about 1.8 m tall.
fn spawn_foot_visuals_posed(
    commands: &mut Commands,
    assets: &FootAssets,
    character: Entity,
    pose: FootPose,
) -> FootRig {
    let visual_root = spawn_foot_pivot_at(
        commands,
        character,
        Vec3::new(0.0, pose.bob, 0.0),
        Quat::IDENTITY,
    );
    spawn_foot_mesh(
        commands,
        visual_root,
        &assets.pelvis_mesh,
        &assets.pants_material,
        Transform::from_xyz(0.0, PELVIS_CENTER_Y, 0.0),
    );
    let (left_leg, left_knee) = spawn_foot_leg(
        commands,
        visual_root,
        assets,
        HIP_X,
        pose.left_leg,
        pose.left_knee,
    );
    let (right_leg, right_knee) = spawn_foot_leg(
        commands,
        visual_root,
        assets,
        -HIP_X,
        pose.right_leg,
        pose.right_knee,
    );
    let upper_body = spawn_foot_pivot_at(
        commands,
        visual_root,
        Vec3::new(0.0, UPPER_BODY_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.torso_lean),
    );
    spawn_foot_mesh(
        commands,
        upper_body,
        &assets.torso_mesh,
        &assets.jacket_material,
        Transform::from_xyz(0.0, TORSO_CENTER_Y, 0.0),
    );
    spawn_foot_mesh(
        commands,
        upper_body,
        &assets.head_mesh,
        &assets.skin_material,
        Transform::from_xyz(0.0, HEAD_CENTER_Y, 0.0),
    );
    spawn_foot_mesh(
        commands,
        upper_body,
        &assets.hair_mesh,
        &assets.hair_material,
        Transform::from_xyz(0.0, HEAD_CENTER_Y + 0.065, -0.01)
            .with_scale(Vec3::new(1.03, 0.72, 1.03)),
    );
    let (left_arm, left_elbow) = spawn_foot_arm(
        commands,
        upper_body,
        assets,
        SHOULDER_X,
        pose.left_arm,
        pose.elbow_bend,
    );
    let (right_arm, right_elbow) = spawn_foot_arm(
        commands,
        upper_body,
        assets,
        -SHOULDER_X,
        pose.right_arm,
        pose.elbow_bend,
    );
    FootRig {
        visual_root,
        upper_body,
        left_leg,
        right_leg,
        left_knee,
        right_knee,
        left_arm,
        right_arm,
        left_elbow,
        right_elbow,
    }
}

/// Builds the humanoid visual hierarchy under the character root at rest.
fn spawn_foot_visuals(commands: &mut Commands, assets: &FootAssets, character: Entity) -> FootRig {
    spawn_foot_visuals_posed(commands, assets, character, FootPose::default())
}

/// Builds the shared on-foot character mesh and material handles once.
pub fn build_foot_assets(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> FootAssets {
    FootAssets::build(meshes, materials)
}

/// Spawns the playable on-foot character (kinematic capsule, Player marker,
/// movement and animation state, humanoid visuals) at `transform`. The root is
/// the capsule center; the exit system uses this for stepping out and the
/// network client uses it when a rejected parked-car entry returns to walking.
pub fn spawn_foot_player(
    commands: &mut Commands,
    assets: &FootAssets,
    transform: Transform,
) -> Entity {
    let character = commands
        .spawn((
            Name::new("player_character"),
            Player,
            FootCharacter,
            FootMotion::default(),
            FootAnimation::new(transform.translation),
            transform,
            Visibility::Inherited,
            RigidBody::KinematicPositionBased,
            Collider::capsule_y(CHARACTER_HALF_HEIGHT, CHARACTER_RADIUS),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
            KinematicCharacterController {
                // The character walks into ground/buildings/NPC cars (STATIC_GROUP)
                // and the player's physical car body (CAR_TRAINING_GROUP).
                filter_groups: Some(CollisionGroups::new(
                    Group::ALL,
                    STATIC_GROUP | CAR_TRAINING_GROUP,
                )),
                ..default()
            },
        ))
        .id();
    let rig = spawn_foot_visuals(commands, assets, character);
    commands.entity(character).insert(rig);
    character
}

/// Sideways exit spot beside `car_tf` at ground height, ignoring car pitch/roll.
pub fn foot_exit_transform(car_tf: &Transform) -> Transform {
    exit_transform(car_tf, GROUND_Y)
}

/// Spawns only the on-foot character appearance at `transform` (character root =
/// capsule center, feet 0.9 m below) without physics or gameplay components.
/// With `walk_phase` set, the limbs are posed mid-stride for a showcase shot.
pub fn spawn_foot_character_visual(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    transform: Transform,
    walk_phase: Option<f32>,
) -> Entity {
    let assets = FootAssets::build(meshes, materials);
    let character = commands
        .spawn((
            Name::new("foot-character-visual"),
            transform,
            Visibility::Inherited,
        ))
        .id();
    let pose = match walk_phase {
        Some(phase) => {
            let mut animation = FootAnimation::new(transform.translation);
            animation.phase = phase.rem_euclid(TAU);
            animation.blend = 1.0;
            foot_pose(&animation)
        }
        None => FootPose::default(),
    };
    let rig = spawn_foot_visuals_posed(commands, &assets, character, pose);
    commands.entity(character).insert(rig);
    character
}

/// Writes one animated pivot's translation and rotation.
fn set_foot_part(
    parts: &mut Query<&mut Transform, (With<FootPart>, Without<Player>)>,
    entity: Entity,
    translation: Vec3,
    rotation: Quat,
) {
    if let Ok(mut transform) = parts.get_mut(entity) {
        transform.translation = translation;
        transform.rotation = rotation;
    }
}

/// Applies the computed gait pose to the humanoid pivots. With the default
/// pose every pivot returns to its rest transform.
fn apply_foot_pose(
    rig: &FootRig,
    parts: &mut Query<&mut Transform, (With<FootPart>, Without<Player>)>,
    pose: FootPose,
) {
    set_foot_part(
        parts,
        rig.visual_root,
        Vec3::new(0.0, pose.bob, 0.0),
        Quat::IDENTITY,
    );
    set_foot_part(
        parts,
        rig.upper_body,
        Vec3::new(0.0, UPPER_BODY_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.torso_lean),
    );
    set_foot_part(
        parts,
        rig.left_leg,
        Vec3::new(HIP_X, HIP_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.left_leg),
    );
    set_foot_part(
        parts,
        rig.right_leg,
        Vec3::new(-HIP_X, HIP_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.right_leg),
    );
    set_foot_part(
        parts,
        rig.left_knee,
        Vec3::new(0.0, KNEE_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.left_knee),
    );
    set_foot_part(
        parts,
        rig.right_knee,
        Vec3::new(0.0, KNEE_PIVOT_Y, 0.0),
        Quat::from_rotation_x(pose.right_knee),
    );
    set_foot_part(
        parts,
        rig.left_arm,
        Vec3::new(SHOULDER_X, SHOULDER_Y, 0.0),
        Quat::from_rotation_x(pose.left_arm),
    );
    set_foot_part(
        parts,
        rig.right_arm,
        Vec3::new(-SHOULDER_X, SHOULDER_Y, 0.0),
        Quat::from_rotation_x(pose.right_arm),
    );
    let elbow_tf = Vec3::new(0.0, -UPPER_ARM_LENGTH, 0.0);
    set_foot_part(
        parts,
        rig.left_elbow,
        elbow_tf,
        Quat::from_rotation_x(pose.elbow_bend),
    );
    set_foot_part(
        parts,
        rig.right_elbow,
        elbow_tf,
        Quat::from_rotation_x(pose.elbow_bend),
    );
}

/// Moves the on-foot character with tank controls, jumps on Space, applies gravity,
/// and drives the humanoid gait from the distance actually moved horizontally.
/// Only runs while a character entity carries the `Player` marker.
/// On-foot player components advanced by the movement system.
type FootCharactersQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Transform,
        &'static mut KinematicCharacterController,
        &'static mut FootMotion,
        &'static mut FootAnimation,
        Option<&'static FootRig>,
        Option<&'static KinematicCharacterControllerOutput>,
    ),
    (With<Player>, With<FootCharacter>),
>;

pub fn player_on_foot_system(
    time: Res<Time>,
    input: Res<ButtonInput<KeyCode>>,
    mut characters: FootCharactersQuery,
    mut parts: Query<&mut Transform, (With<FootPart>, Without<Player>)>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (mut transform, mut controller, mut motion, mut animation, rig, output) in &mut characters {
        let forward_input = key_axis(
            &input,
            KeyCode::KeyW,
            KeyCode::ArrowUp,
            KeyCode::KeyS,
            KeyCode::ArrowDown,
        );
        let turn_input = key_axis(
            &input,
            KeyCode::KeyA,
            KeyCode::ArrowLeft,
            KeyCode::KeyD,
            KeyCode::ArrowRight,
        );
        let running = input.pressed(KeyCode::ShiftLeft) || input.pressed(KeyCode::ShiftRight);

        // Rising after a jump never counts as ground, so a second press in the air
        // does nothing. Ground contact refills the coyote window.
        let on_ground = output.is_some_and(|o| o.grounded) && motion.vertical_velocity <= 0.0;
        if on_ground {
            motion.vertical_velocity = 0.0;
            motion.coyote_timer = COYOTE_TIME;
        } else {
            motion.coyote_timer = (motion.coyote_timer - dt).max(0.0);
        }
        if input.just_pressed(KeyCode::Space) && motion.coyote_timer > 0.0 {
            motion.vertical_velocity = JUMP_SPEED;
            motion.coyote_timer = 0.0;
        }
        motion.vertical_velocity = (motion.vertical_velocity - GRAVITY * dt).max(-TERMINAL_SPEED);

        // Gait animation follows actual horizontal displacement since the last frame.
        let current = transform.translation;
        let moved = Vec2::new(
            current.x - animation.last_position.x,
            current.z - animation.last_position.z,
        )
        .length();
        animation.last_position = current;
        advance_foot_animation(&mut animation, moved, running, dt);
        advance_air_blend(&mut animation, !on_ground, dt);
        if let Some(rig) = rig {
            apply_foot_pose(rig, &mut parts, foot_pose(&animation));
        }

        let (new_yaw, planar) = foot_step(
            forward_yaw(&transform.rotation),
            forward_input,
            turn_input,
            running,
            dt,
        );
        transform.rotation = Quat::from_rotation_y(new_yaw);

        let vertical = Vec3::Y * motion.vertical_velocity * dt;
        controller.translation = Some(planar + vertical);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::time::Duration;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn approx_vec(a: Vec3, b: Vec3) -> bool {
        a.abs_diff_eq(b, 1e-4)
    }

    #[test]
    fn nearest_candidate_picks_closest_inside_range() {
        let candidates = [
            (Transform::from_xyz(3., 0., 0.), None),
            (Transform::from_xyz(1., 0., 0.), None),
            (Transform::from_xyz(5., 0., 0.), None),
        ];
        assert_eq!(
            nearest_candidate(Vec3::ZERO, &candidates, ENTER_RANGE),
            Some((1, 1.0))
        );
    }

    #[test]
    fn nearest_candidate_uses_horizontal_range_inclusive() {
        // The y difference (0.9 vs 100) must not matter.
        let candidates = [(Transform::from_xyz(0., 100., 4.), None)];
        assert_eq!(
            nearest_candidate(Vec3::new(0., 0.9, 0.), &candidates, ENTER_RANGE),
            Some((0, 4.0))
        );
        let too_far = [(Transform::from_xyz(4.001, 0., 0.), None)];
        assert_eq!(nearest_candidate(Vec3::ZERO, &too_far, ENTER_RANGE), None);
        assert_eq!(nearest_candidate(Vec3::ZERO, &[], ENTER_RANGE), None);
    }

    #[test]
    fn vehicle_body_distance_uses_dimensions_and_yaw() {
        let bus = Transform::IDENTITY;
        // Bus is 11.5 m long (+Z) and 2.5 m wide (+X).
        assert!(approx(
            vehicle_body_distance(Vec3::new(0., 0.9, 6.), &bus, VehicleKind::Bus),
            0.25
        ));
        assert!(approx(
            vehicle_body_distance(Vec3::new(5., 0.9, 0.), &bus, VehicleKind::Bus),
            3.75
        ));
        assert!(approx(
            vehicle_body_distance(Vec3::new(6.25, 0.9, 0.), &bus, VehicleKind::Bus),
            5.0
        ));
        // A point above the roof projects onto the rectangle: distance zero.
        assert_eq!(
            vehicle_body_distance(Vec3::new(0., 50., 1.), &bus, VehicleKind::Bus),
            0.0
        );
        // Yawed 90 degrees the bus extends along world X instead of Z.
        let yawed = Transform::from_rotation(Quat::from_rotation_y(PI / 2.));
        assert!(approx(
            vehicle_body_distance(Vec3::new(6., 0.9, 0.), &yawed, VehicleKind::Bus),
            0.25
        ));
        assert!(approx(
            vehicle_body_distance(Vec3::new(0., 0.9, 6.), &yawed, VehicleKind::Bus),
            6. - 1.25
        ));
        // Without a kind the entry distance falls back to the center.
        assert!(approx(
            vehicle_entry_distance(Vec3::new(0., 0.9, 6.), &bus, None),
            6.0
        ));
        assert!(approx(
            vehicle_entry_distance(Vec3::new(0., 0.9, 6.), &bus, Some(VehicleKind::Bus)),
            0.25
        ));
    }

    #[test]
    fn exit_transform_places_character_on_car_left_at_ground() {
        let car = Transform::from_xyz(10., 0.47, 20.);
        let exit = exit_transform(&car, GROUND_Y);
        assert!(approx_vec(exit.translation, Vec3::new(12.0, 0.9, 20.)));
        assert!(approx_vec(exit.rotation * Vec3::Z, Vec3::Z));
    }

    #[test]
    fn exit_transform_follows_car_yaw_only() {
        let car = Transform::from_xyz(5., 0.47, -3.).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            PI / 2.,
            0.35,
            -0.25,
        ));
        let exit = exit_transform(&car, 0.);
        let expected = car.translation + car.rotation * Vec3::X * EXIT_OFFSET;
        assert!(approx_vec(
            exit.translation,
            Vec3::new(expected.x, 0.9, expected.z)
        ));

        let exit_forward = exit.rotation * Vec3::Z;
        let car_forward = car.rotation * Vec3::Z;
        assert!(approx(exit_forward.y, 0.));
        assert!(approx(
            exit_forward.x.atan2(exit_forward.z),
            car_forward.x.atan2(car_forward.z)
        ));
        let (_, pitch, roll) = exit.rotation.to_euler(EulerRot::YXZ);
        assert!(approx(pitch, 0.));
        assert!(approx(roll, 0.));
    }

    #[test]
    fn foot_step_walks_runs_and_backs_up() {
        let (yaw, walk) = foot_step(0., 1., 0., false, 1.0);
        assert!(approx(yaw, 0.));
        assert!(approx_vec(walk, Vec3::new(0., 0., WALK_SPEED)));

        let (_, run) = foot_step(0., 1., 0., true, 1.0);
        assert!(approx_vec(run, Vec3::new(0., 0., RUN_SPEED)));

        let (_, back) = foot_step(0., -1., 0., false, 1.0);
        assert!(approx_vec(back, Vec3::new(0., 0., -WALK_SPEED)));
    }

    #[test]
    fn foot_step_turns_tank_style() {
        let (yaw_left, delta_left) = foot_step(0., 0., 1., false, 0.5);
        assert!(approx(yaw_left, TURN_SPEED * 0.5));
        assert!(approx_vec(delta_left, Vec3::ZERO));

        let (yaw_right, _) = foot_step(0., 0., -1., false, 0.5);
        assert!(approx(yaw_right, -TURN_SPEED * 0.5));

        // Yaw +PI/2 turns local +Z forward toward local +X (left).
        let (yaw, delta) = foot_step(PI / 2., 1., 0., false, 1.0);
        assert!(approx(yaw, PI / 2.));
        assert!(approx_vec(delta, Vec3::new(WALK_SPEED, 0., 0.)));
    }

    #[test]
    fn forward_yaw_ignores_non_yaw_tilt() {
        for yaw in [0.0, 0.6, -1.2, PI, -PI / 2.0] {
            let rotation = Quat::from_euler(EulerRot::YXZ, yaw, 0.2, -0.1);
            let got = forward_yaw(&rotation);
            let diff = (got - yaw + PI).rem_euclid(2.0 * PI) - PI;
            assert!(diff.abs() < 1e-3, "yaw {yaw} got {got}");
        }
    }

    #[test]
    fn key_axis_combines_wasd_and_arrows() {
        let mut input = ButtonInput::<KeyCode>::default();
        let axis = |input: &ButtonInput<KeyCode>| {
            key_axis(
                input,
                KeyCode::KeyW,
                KeyCode::ArrowUp,
                KeyCode::KeyS,
                KeyCode::ArrowDown,
            )
        };
        assert_eq!(axis(&input), 0.0);
        input.press(KeyCode::KeyW);
        assert_eq!(axis(&input), 1.0);
        // Both forward keys still mean full forward, not double speed.
        input.press(KeyCode::ArrowUp);
        assert_eq!(axis(&input), 1.0);
        // Forward and backward cancel out.
        input.press(KeyCode::ArrowDown);
        assert_eq!(axis(&input), 0.0);
        input.release(KeyCode::KeyW);
        input.release(KeyCode::ArrowUp);
        assert_eq!(axis(&input), -1.0);
    }

    #[test]
    fn parked_car_locks_only_horizontal_and_rotation_axes() {
        let locked = parked_locked_axes();
        assert!(locked.contains(LockedAxes::TRANSLATION_LOCKED_X));
        assert!(locked.contains(LockedAxes::TRANSLATION_LOCKED_Z));
        // Rotation stays free so the parked car settles onto its suspension.
        assert!(!locked.contains(LockedAxes::ROTATION_LOCKED));
        // Vertical motion stays free so a car left mid-settle can reach the ground.
        assert!(!locked.contains(LockedAxes::TRANSLATION_LOCKED_Y));
    }

    fn test_app() -> App {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<HijackRequest>()
            .add_systems(Update, enter_exit_car_system);
        app
    }

    fn clear_input(app: &mut App) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn update_idle(app: &mut App) {
        clear_input(app);
        app.update();
    }

    /// Simulates one frame where F was just pressed, then clears the input so
    /// the next frame does not see the same press again.
    fn press_f(app: &mut App) {
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        input.reset_all();
        input.press(KeyCode::KeyF);
        app.update();
        clear_input(app);
    }

    fn player_count(app: &mut App) -> usize {
        let world = app.world_mut();
        let mut query = world.query::<&Player>();
        query.iter(world).count()
    }

    fn foot_characters(app: &mut App) -> Vec<(Entity, Transform)> {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(Entity, &Transform), With<FootCharacter>>();
        query.iter(world).map(|(e, tf)| (e, *tf)).collect()
    }

    fn has_player(app: &App, entity: Entity) -> bool {
        app.world().entity(entity).get::<Player>().is_some()
    }

    #[test]
    fn enter_exit_cycle_keeps_exactly_one_player() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(10., 0.47, 20.);
        let car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        assert_eq!(player_count(&mut app), 1);

        update_idle(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(has_player(&app, car));
        assert!(foot_characters(&mut app).is_empty());

        // Exit: Player leaves the car, the car is held stopped, and the
        // character appears 2.0 m to the car's left at ground height.
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(!has_player(&app, car));
        {
            let car_comp = app.world().entity(car).get::<Car>().unwrap();
            assert_eq!(car_comp.gas, 0.);
            assert_eq!(car_comp.brake, 0.);
            assert_eq!(car_comp.steering, 0.);
        }
        assert!(app.world().entity(car).get::<ParkedCar>().is_some());
        assert!(app.world().entity(car).get::<LockedAxes>().is_some());
        let characters = foot_characters(&mut app);
        assert_eq!(characters.len(), 1);
        let (character_entity, character_tf) = characters[0];
        assert!(has_player(&app, character_entity));
        let character_ref = app.world().entity(character_entity);
        assert_eq!(
            *character_ref.get::<RigidBody>().unwrap(),
            RigidBody::KinematicPositionBased
        );
        assert!(character_ref.get::<Collider>().is_some());
        assert!(character_ref
            .get::<KinematicCharacterController>()
            .is_some());
        assert!(approx_vec(
            character_tf.translation,
            Vec3::new(12.0, 0.9, 20.)
        ));
        assert!(approx_vec(character_tf.rotation * Vec3::Z, Vec3::Z));

        // An idle frame keeps exactly one Player on the same on-foot entity.
        update_idle(&mut app);
        assert_eq!(player_count(&mut app), 1);
        let characters = foot_characters(&mut app);
        assert_eq!(characters.len(), 1);
        assert_eq!(characters[0].0, character_entity);
        assert!(has_player(&app, character_entity));

        // Re-enter: the exited character is 2.0 m from the car, within 4 m.
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(has_player(&app, car));
        assert!(foot_characters(&mut app).is_empty());
        assert!(app.world().entity(car).get::<ParkedCar>().is_none());
        assert!(app.world().entity(car).get::<LockedAxes>().is_none());
        {
            let car_comp = app.world().entity(car).get::<Car>().unwrap();
            assert_eq!(car_comp.gas, 0.);
            assert_eq!(car_comp.brake, 0.);
            assert_eq!(car_comp.steering, 0.);
        }

        // A second exit and re-entry pair still leaves exactly one Player.
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        let characters = foot_characters(&mut app);
        assert_eq!(characters.len(), 1);
        assert!(has_player(&app, characters[0].0));
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(foot_characters(&mut app).is_empty());
        assert!(has_player(&app, car));
    }

    #[test]
    fn entering_requires_car_component_within_range() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        update_idle(&mut app);
        press_f(&mut app);

        let characters = foot_characters(&mut app);
        assert_eq!(characters.len(), 1);
        let character_entity = characters[0].0;

        // Move 4.5 m from the car center: outside ENTER_RANGE.
        app.world_mut()
            .entity_mut(character_entity)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(4.5, 0.9, 0.);
        // An NPC-style entity with only a Transform has no Car and is ignored.
        app.world_mut().spawn(Transform::from_xyz(4.5, 0., 0.));
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(!has_player(&app, car));
        assert_eq!(foot_characters(&mut app).len(), 1);
        assert!(has_player(&app, character_entity));

        // At exactly 4 m the car becomes enterable.
        app.world_mut()
            .entity_mut(character_entity)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(4.0, 0.9, 0.);
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(has_player(&app, car));
        assert!(foot_characters(&mut app).is_empty());
    }

    #[test]
    fn entering_picks_nearest_car() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let player_car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        update_idle(&mut app);
        press_f(&mut app); // character waits at (2.0, 0.9, 0)

        // The first car is 2 m away; the second one is 1.5 m away by centre.
        let other_tf = Transform::from_xyz(3.5, 0.47, 0.);
        let other_car = app.world_mut().spawn((Car::new(other_tf), other_tf)).id();
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(has_player(&app, other_car));
        assert!(!has_player(&app, player_car));
        assert!(foot_characters(&mut app).is_empty());
    }

    #[test]
    fn exit_clears_parked_car_and_wheel_velocities() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let wheel_entities: Vec<Entity> = (0..4)
            .map(|_| {
                app.world_mut()
                    .spawn(Velocity {
                        linear: Vec3::new(2., 0., 1.),
                        angular: Vec3::new(0., 4., 0.),
                    })
                    .id()
            })
            .collect();
        let wheels = CarWheels::new([
            wheel_entities[0],
            wheel_entities[1],
            wheel_entities[2],
            wheel_entities[3],
        ]);
        let car = app
            .world_mut()
            .spawn((
                Car::new(spawn),
                spawn,
                Player,
                wheels,
                Velocity {
                    // Slow enough to exit (planar speed ~2.24 m/s).
                    linear: Vec3::new(2., 1., 1.),
                    angular: Vec3::new(1., 2., 3.),
                },
            ))
            .id();
        update_idle(&mut app);
        press_f(&mut app);

        let car_velocity = app.world().entity(car).get::<Velocity>().unwrap();
        assert_eq!(car_velocity.linear, Vec3::new(0., 1., 0.));
        assert_eq!(car_velocity.angular, Vec3::ZERO);
        for &wheel in &wheel_entities {
            let velocity = app.world().entity(wheel).get::<Velocity>().unwrap();
            assert_eq!(velocity.linear, Vec3::ZERO);
            assert_eq!(velocity.angular, Vec3::ZERO);
        }

        // Further frames keep the parked car and wheels pinned.
        app.world_mut()
            .entity_mut(car)
            .get_mut::<Velocity>()
            .unwrap()
            .linear = Vec3::new(2., 0., 2.);
        app.world_mut()
            .entity_mut(wheel_entities[0])
            .get_mut::<Velocity>()
            .unwrap()
            .angular = Vec3::new(0., 3., 0.);
        update_idle(&mut app);
        let car_velocity = app.world().entity(car).get::<Velocity>().unwrap();
        assert_eq!(car_velocity.linear, Vec3::new(0., 0., 0.));
        let wheel_velocity = app
            .world()
            .entity(wheel_entities[0])
            .get::<Velocity>()
            .unwrap();
        assert_eq!(wheel_velocity.angular, Vec3::ZERO);
    }

    #[test]
    fn exit_refused_while_car_moves_fast() {
        assert!(exit_allowed(0.));
        assert!(exit_allowed(MAX_EXIT_SPEED));
        assert!(!exit_allowed(MAX_EXIT_SPEED + 0.01));

        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let car = app
            .world_mut()
            .spawn((
                Car::new(spawn),
                spawn,
                Player,
                Velocity {
                    linear: Vec3::new(4., 0., 0.),
                    angular: Vec3::ZERO,
                },
            ))
            .id();
        update_idle(&mut app);
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(has_player(&app, car));
        assert!(foot_characters(&mut app).is_empty());
        assert!(app.world().entity(car).get::<ParkedCar>().is_none());
        assert!(app.world().entity(car).get::<ChunkMember>().is_none());

        // At the threshold the driver can still get out.
        app.world_mut()
            .entity_mut(car)
            .get_mut::<Velocity>()
            .unwrap()
            .linear = Vec3::new(3., 0., 0.);
        press_f(&mut app);
        assert_eq!(player_count(&mut app), 1);
        assert!(!has_player(&app, car));
        assert_eq!(foot_characters(&mut app).len(), 1);
        assert!(app.world().entity(car).get::<ParkedCar>().is_some());
    }

    #[test]
    fn exit_tags_parked_car_and_wheels_for_chunk_unload_and_enter_clears_it() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(-300., 0.47, 20.);
        let wheel_entities: Vec<Entity> = (0..4)
            .map(|_| app.world_mut().spawn(Transform::default()).id())
            .collect();
        let wheels = CarWheels::new([
            wheel_entities[0],
            wheel_entities[1],
            wheel_entities[2],
            wheel_entities[3],
        ]);
        let car = app
            .world_mut()
            .spawn((Car::new(spawn), spawn, Player, wheels))
            .id();
        update_idle(&mut app);
        press_f(&mut app);

        let expected_chunk = chunk_of(spawn.translation);
        assert_eq!(expected_chunk, IVec2::new(-2, 0));
        assert_eq!(
            app.world().entity(car).get::<ChunkMember>().unwrap().0,
            expected_chunk
        );
        for &wheel in &wheel_entities {
            assert_eq!(
                app.world().entity(wheel).get::<ChunkMember>().unwrap().0,
                expected_chunk
            );
        }

        // Re-entering removes the chunk tags from the body and the wheels.
        press_f(&mut app);
        assert!(app.world().entity(car).get::<ChunkMember>().is_none());
        for &wheel in &wheel_entities {
            assert!(app.world().entity(wheel).get::<ChunkMember>().is_none());
        }

        // Exiting again tags them once more.
        press_f(&mut app);
        assert!(app.world().entity(car).get::<ChunkMember>().is_some());
        for &wheel in &wheel_entities {
            assert!(app.world().entity(wheel).get::<ChunkMember>().is_some());
        }
    }

    #[test]
    fn choose_entry_picks_npc_only_when_in_range() {
        let sedan = || Some(VehicleKind::Sedan);
        let npcs = [(Transform::from_xyz(0., 0., 3.), sedan())];
        assert_eq!(
            choose_entry(Vec3::ZERO, &[], &npcs, ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
        // Sedan half length is 2.3 m, so its bumper at 2.3 + ENTER_RANGE + 0.001 is out of range.
        let far = [(
            Transform::from_xyz(0., 0., 2.3 + ENTER_RANGE + 0.001),
            sedan(),
        )];
        assert_eq!(choose_entry(Vec3::ZERO, &[], &far, ENTER_RANGE), None);
        assert_eq!(choose_entry(Vec3::ZERO, &[], &[], ENTER_RANGE), None);
        // Y is ignored: the origin at y = 100 is still inside the sedan's footprint.
        let elevated = [(Transform::from_xyz(0., 100., 0.), sedan())];
        assert_eq!(
            choose_entry(Vec3::new(0., 0.9, 0.), &[], &elevated, ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
    }

    #[test]
    fn choose_entry_picks_car_only_when_in_range() {
        // A physical car without a kind keeps the old center-distance rule.
        let cars = [(Transform::from_xyz(2., 0., 0.), None)];
        assert_eq!(
            choose_entry(Vec3::ZERO, &cars, &[], ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        let far = [(Transform::from_xyz(0., 0., 4.001), None)];
        assert_eq!(choose_entry(Vec3::ZERO, &far, &[], ENTER_RANGE), None);
        // A physical car carrying a kind measures to its body rectangle.
        let bus = [(Transform::IDENTITY, Some(VehicleKind::Bus))];
        assert_eq!(
            choose_entry(Vec3::new(0., 0.9, 6.), &bus, &[], ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        let bus_without_kind = [(Transform::IDENTITY, None)];
        assert_eq!(
            choose_entry(Vec3::new(0., 0.9, 6.), &bus_without_kind, &[], ENTER_RANGE),
            None
        );
    }

    #[test]
    fn choose_entry_bus_bumper_in_range_but_side_5m_out_of_range() {
        // 6 m from a bus center along its forward axis is 0.25 m from the front bumper.
        let yaw = Quat::from_rotation_y(0.7);
        let bus = Transform::from_xyz(10., 0.5, -4.).with_rotation(yaw);
        let origin = bus.translation + (yaw * Vec3::Z) * 6.;
        assert_eq!(
            choose_entry(origin, &[(bus, Some(VehicleKind::Bus))], &[], ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        assert_eq!(
            choose_entry(origin, &[], &[(bus, Some(VehicleKind::Bus))], ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
        // 5 m from a sedan center to its side: half width 0.9 m leaves 4.1 m > ENTER_RANGE.
        let sedan = Transform::IDENTITY;
        assert_eq!(
            choose_entry(
                Vec3::new(5., 0.9, 0.),
                &[],
                &[(sedan, Some(VehicleKind::Sedan))],
                ENTER_RANGE
            ),
            None
        );
        // 5 m outside the bus side (6.25 m from center) is also out of range.
        assert_eq!(
            choose_entry(
                Vec3::new(6.25, 0.9, 0.),
                &[],
                &[(sedan, Some(VehicleKind::Bus))],
                ENTER_RANGE
            ),
            None
        );
    }

    #[test]
    fn choose_entry_picks_nearest_between_car_and_npc() {
        let origin = Vec3::new(0., 0.9, 0.);
        let cars = [
            (Transform::from_xyz(3., 0., 0.), None),
            (Transform::from_xyz(0.5, 0., 0.), None),
        ];
        // A sedan centered 1 m away along X has its side 0.1 m from the origin.
        let npcs = [(Transform::from_xyz(1., 0., 0.), Some(VehicleKind::Sedan))];
        assert_eq!(
            choose_entry(origin, &cars, &npcs, ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
        // Without the NPC the nearest car at 0.5 m wins.
        assert_eq!(
            choose_entry(origin, &cars, &[], ENTER_RANGE),
            Some(EntryTarget::Car(1))
        );
        // Out-of-range candidates on the other list are ignored.
        assert_eq!(
            choose_entry(
                origin,
                &[(Transform::from_xyz(9., 0., 0.), None)],
                &[(
                    Transform::from_xyz(0., 0., 2.3 + ENTER_RANGE + 0.001),
                    Some(VehicleKind::Sedan)
                )],
                ENTER_RANGE
            ),
            None
        );
        assert_eq!(
            choose_entry(
                origin,
                &[(Transform::from_xyz(9., 0., 0.), None)],
                &[(Transform::from_xyz(0., 0., 2.), Some(VehicleKind::Sedan))],
                ENTER_RANGE
            ),
            Some(EntryTarget::Npc(0))
        );
        assert_eq!(
            choose_entry(
                origin,
                &[(Transform::from_xyz(0., 0., 2.), None)],
                &[(Transform::from_xyz(9., 0., 0.), Some(VehicleKind::Sedan))],
                ENTER_RANGE
            ),
            Some(EntryTarget::Car(0))
        );
    }

    #[test]
    fn choose_entry_tie_goes_to_car() {
        let origin = Vec3::new(0., 0.9, 0.);
        // Sedan at x = -2.9 is 2.9 - 0.9 = 2.0 m from origin, tying the car at +2 m.
        let cars = [(Transform::from_xyz(2., 0., 0.), None)];
        let npcs = [(Transform::from_xyz(-2.9, 0., 0.), Some(VehicleKind::Sedan))];
        assert_eq!(
            choose_entry(origin, &cars, &npcs, ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        // A tie further out (y differs, x/z equal) also goes to the car.
        let cars = [(Transform::from_xyz(2.4, 0.06, 3.2), None)];
        let npcs = [(Transform::from_xyz(2.4, 0.47, 3.2), None)];
        assert_eq!(
            choose_entry(Vec3::ZERO, &cars, &npcs, ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
    }

    fn npc_car(speed: f32) -> NpcCar {
        NpcCar {
            edge: 0,
            from: 0,
            progress: 0.,
            speed,
            cruise: speed,
            next_edge: None,
            turn: None,
        }
    }

    #[test]
    fn pressing_f_near_npc_car_requests_hijack_and_despawns_character() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let player_car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        update_idle(&mut app);
        press_f(&mut app); // character waits at (2.0, 0.9, 0)

        let npc_tf = Transform::from_xyz(3.5, 0.2, 0.).with_rotation(Quat::from_rotation_y(0.75));
        let npc = app.world_mut().spawn((npc_tf, npc_car(12.5))).id();

        press_f(&mut app);
        // The NPC's body is closer than the physical car (2 m by centre): the character
        // is despawned, no Player is inserted anywhere (hijack_system owns the
        // swap), and the physical car is left untouched.
        assert_eq!(player_count(&mut app), 0);
        assert!(!has_player(&app, player_car));
        assert!(!has_player(&app, npc));
        assert!(foot_characters(&mut app).is_empty());

        let requests: Vec<HijackRequest> = app
            .world_mut()
            .resource_mut::<Messages<HijackRequest>>()
            .drain()
            .collect();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].npc, npc);
        assert_eq!(requests[0].transform, npc_tf);
        assert_eq!(requests[0].speed, 12.5);
    }
    #[test]
    fn pressing_f_near_bus_bumper_hijacks_bus_but_5m_beside_sedan_does_not() {
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let _player_car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        update_idle(&mut app);
        press_f(&mut app); // exit: character waits at (2.0, 0.9, 0)
        let character = foot_characters(&mut app)[0].0;

        // Move to 6 m in front of a bus centered at the origin: 0.25 m from its bumper.
        app.world_mut()
            .entity_mut(character)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(0., 0.9, 6.);
        let bus_tf = Transform::from_xyz(0., 0.2, 0.);
        let bus = app
            .world_mut()
            .spawn((bus_tf, npc_car(5.), VehicleKind::Bus))
            .id();
        press_f(&mut app);
        let requests: Vec<HijackRequest> = app
            .world_mut()
            .resource_mut::<Messages<HijackRequest>>()
            .drain()
            .collect();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].npc, bus);
        assert_eq!(requests[0].kind, VehicleKind::Bus);
        assert!(foot_characters(&mut app).is_empty());

        // 5 m to the side of a sedan center is 4.1 m from its side: out of range.
        let mut app = test_app();
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        let _player_car = app.world_mut().spawn((Car::new(spawn), spawn, Player)).id();
        update_idle(&mut app);
        press_f(&mut app);
        let character = foot_characters(&mut app)[0].0;
        app.world_mut()
            .entity_mut(character)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(5., 0.9, 0.);
        let sedan_tf = Transform::from_xyz(0., 0.2, 0.);
        app.world_mut()
            .spawn((sedan_tf, npc_car(5.), VehicleKind::Sedan));
        press_f(&mut app);
        let requests: Vec<HijackRequest> = app
            .world_mut()
            .resource_mut::<Messages<HijackRequest>>()
            .drain()
            .collect();
        assert!(requests.is_empty());
        assert_eq!(foot_characters(&mut app).len(), 1);
    }

    #[test]
    fn running_gait_has_larger_amplitude_and_faster_cycle_than_walking() {
        let mut walk = FootAnimation::new(Vec3::ZERO);
        walk.blend = 1.0;
        walk.phase = PI / 2.;
        let walk_pose = foot_pose(&walk);

        let mut run = FootAnimation::new(Vec3::ZERO);
        run.blend = 1.0;
        run.run_blend = 1.0;
        run.phase = PI / 2.;
        let run_pose = foot_pose(&run);

        assert!(run_pose.left_leg.abs() > walk_pose.left_leg.abs());
        assert!(run_pose.left_arm.abs() > walk_pose.left_arm.abs());
        assert!(run_pose.elbow_bend.abs() > walk_pose.elbow_bend.abs());
        assert!(run_pose.elbow_bend < 0.0, "elbow bends forward");
        assert!(run_pose.torso_lean > walk_pose.torso_lean);
        assert!(run_pose.torso_lean > 0.0);

        // Bob peaks twice per cycle; compare at a phase where it is non-zero.
        walk.phase = 0.0;
        run.phase = 0.0;
        let walk_bob = foot_pose(&walk).bob;
        let run_bob = foot_pose(&run).bob;
        assert!(walk_bob > 0.0);
        assert!(run_bob > walk_bob);
        // At their own speeds a full run cycle advances faster than walking.
        let dt = 0.1;
        let mut walk = FootAnimation::new(Vec3::ZERO);
        walk.blend = 1.0;
        let mut run = FootAnimation::new(Vec3::ZERO);
        run.blend = 1.0;
        run.run_blend = 1.0;
        advance_foot_animation(&mut walk, WALK_SPEED * dt, false, dt);
        advance_foot_animation(&mut run, RUN_SPEED * dt, true, dt);
        assert!(
            run.phase > walk.phase,
            "run {:?} walk {:?}",
            run.phase,
            walk.phase
        );
    }

    #[test]
    fn stopping_keeps_phase_and_returns_to_default_pose() {
        let mut anim = FootAnimation::new(Vec3::ZERO);
        anim.phase = 1.2;
        anim.blend = 1.0;
        anim.run_blend = 1.0;
        let stopped_phase = anim.phase;
        let dt = 1.0 / 60.0;
        for _ in 0..120 {
            advance_foot_animation(&mut anim, 0.0, true, dt);
        }
        assert_eq!(anim.phase, stopped_phase);
        assert_eq!(anim.blend, 0.0);
        assert_eq!(anim.run_blend, 0.0);
        let pose = foot_pose(&anim);
        assert_eq!(pose, FootPose::default());
        assert_eq!(pose.left_leg, 0.0);
        assert_eq!(pose.left_arm, 0.0);
        assert_eq!(pose.elbow_bend, 0.0);
        assert_eq!(pose.torso_lean, 0.0);
        assert_eq!(pose.bob, 0.0);
    }

    fn animation_app() -> App {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<HijackRequest>()
            .add_systems(
                Update,
                (enter_exit_car_system, player_on_foot_system).chain(),
            );
        app
    }

    fn advance_time(app: &mut App, dt: f32) {
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs_f32(dt));
    }

    fn clear_keys(app: &mut App) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn spawn_on_foot_character(app: &mut App) -> Entity {
        let spawn = Transform::from_xyz(0., 0.47, 0.);
        app.world_mut().spawn((Car::new(spawn), spawn, Player));
        advance_time(app, 1.0 / 60.0);
        clear_keys(app);
        {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.press(KeyCode::KeyF);
        }
        app.update();
        clear_keys(app);
        let character = foot_characters(app)[0].0;
        // No rapier in this app: report the character as standing on the ground.
        set_ground_contact(app, character, true);
        character
    }

    #[test]
    fn humanoid_rig_has_animated_pivots() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let rig = app.world().entity(character).get::<FootRig>().unwrap();
        let handles = [
            rig.visual_root,
            rig.upper_body,
            rig.left_leg,
            rig.right_leg,
            rig.left_knee,
            rig.right_knee,
            rig.left_arm,
            rig.right_arm,
            rig.left_elbow,
            rig.right_elbow,
        ];
        let mut unique = std::collections::HashSet::new();
        for &handle in &handles {
            assert!(unique.insert(handle));
            let entity = app.world().entity(handle);
            assert!(entity.get::<FootPart>().is_some());
            assert!(entity.get::<Transform>().is_some());
            assert!(entity.get::<ChildOf>().is_some());
        }
        let anim = app
            .world()
            .entity(character)
            .get::<FootAnimation>()
            .unwrap();
        assert_eq!(anim.phase, 0.0);
        assert_eq!(anim.blend, 0.0);
    }

    #[test]
    fn foot_animation_follows_movement_and_settles_to_rest_when_stopped() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let dt = 1.0 / 60.0;

        // Walk: the headless app has no rapier to apply controller translation, so
        // move the transform by the walk distance each frame.
        let mut max_leg_rot = 0.0_f32;
        let mut max_bob = 0.0_f32;
        for _ in 0..40 {
            {
                let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                input.clear();
                input.press(KeyCode::KeyW);
            }
            advance_time(&mut app, dt);
            app.world_mut()
                .entity_mut(character)
                .get_mut::<Transform>()
                .unwrap()
                .translation
                .z += WALK_SPEED * dt;
            app.update();
            let world = app.world();
            let rig = world.entity(character).get::<FootRig>().unwrap();
            let leg_rot = world
                .entity(rig.left_leg)
                .get::<Transform>()
                .unwrap()
                .rotation
                .x
                .abs();
            let bob = world
                .entity(rig.visual_root)
                .get::<Transform>()
                .unwrap()
                .translation
                .y;
            max_leg_rot = max_leg_rot.max(leg_rot);
            max_bob = max_bob.max(bob);
        }
        clear_keys(&mut app);
        let (phase, blend, run_blend) = {
            let anim = app
                .world()
                .entity(character)
                .get::<FootAnimation>()
                .unwrap();
            (anim.phase, anim.blend, anim.run_blend)
        };
        assert!(phase > 0.0);
        assert!(blend > 0.9);
        assert!(run_blend < 0.1);
        assert!(max_leg_rot > 0.05, "leg swing {max_leg_rot}");
        assert!(max_bob > 0.005, "bob {max_bob}");

        // Run with Shift: bent elbows and forward torso lean.
        let mut max_lean = 0.0_f32;
        let mut max_elbow_rot = 0.0_f32;
        for _ in 0..60 {
            {
                let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                input.clear();
                input.press(KeyCode::KeyW);
                input.press(KeyCode::ShiftLeft);
            }
            advance_time(&mut app, dt);
            app.world_mut()
                .entity_mut(character)
                .get_mut::<Transform>()
                .unwrap()
                .translation
                .z += RUN_SPEED * dt;
            app.update();
            let world = app.world();
            let rig = world.entity(character).get::<FootRig>().unwrap();
            let lean = world
                .entity(rig.upper_body)
                .get::<Transform>()
                .unwrap()
                .rotation
                .x
                .abs();
            let elbow = world
                .entity(rig.left_elbow)
                .get::<Transform>()
                .unwrap()
                .rotation
                .x
                .abs();
            max_lean = max_lean.max(lean);
            max_elbow_rot = max_elbow_rot.max(elbow);
        }
        clear_keys(&mut app);
        let run_blend = app
            .world()
            .entity(character)
            .get::<FootAnimation>()
            .unwrap()
            .run_blend;
        assert!(run_blend > 0.9);
        assert!(max_lean > 0.05, "torso lean {max_lean}");
        assert!(max_elbow_rot > 0.4, "elbow bend {max_elbow_rot}");

        // Stand still: the phase freezes and all pivots ease back to the rest pose.
        let stopped_phase = app
            .world()
            .entity(character)
            .get::<FootAnimation>()
            .unwrap()
            .phase;
        for _ in 0..120 {
            advance_time(&mut app, dt);
            app.update();
        }
        {
            let anim = app
                .world()
                .entity(character)
                .get::<FootAnimation>()
                .unwrap();
            assert_eq!(anim.phase, stopped_phase);
            assert_eq!(anim.blend, 0.0);
            assert_eq!(anim.run_blend, 0.0);
        }
        let world = app.world();
        let rig = world.entity(character).get::<FootRig>().unwrap();
        for &handle in &[
            rig.visual_root,
            rig.upper_body,
            rig.left_leg,
            rig.right_leg,
            rig.left_knee,
            rig.right_knee,
            rig.left_arm,
            rig.right_arm,
            rig.left_elbow,
            rig.right_elbow,
        ] {
            let tf = world.entity(handle).get::<Transform>().unwrap();
            assert!(
                tf.rotation.abs_diff_eq(Quat::IDENTITY, 1e-5),
                "pivot {handle:?} rotation {:?}",
                tf.rotation
            );
        }
        let visual_root = world.entity(rig.visual_root).get::<Transform>().unwrap();
        assert!(visual_root.translation.abs_diff_eq(Vec3::ZERO, 1e-5));
    }

    fn set_ground_contact(app: &mut App, character: Entity, grounded: bool) {
        app.world_mut()
            .entity_mut(character)
            .insert(KinematicCharacterControllerOutput {
                grounded,
                ..default()
            });
    }

    /// Headless stand-in for rapier: applies the controller translation to the root,
    /// clamps it to `ground_y` and reports the ground contact for the next frame.
    fn apply_controller(app: &mut App, character: Entity, ground_y: f32) -> bool {
        let world = app.world_mut();
        let delta = world
            .entity(character)
            .get::<KinematicCharacterController>()
            .and_then(|controller| controller.translation)
            .unwrap_or(Vec3::ZERO);
        let mut transform = world.get_mut::<Transform>(character).unwrap();
        transform.translation += delta;
        let grounded = transform.translation.y <= ground_y;
        if grounded {
            transform.translation.y = ground_y;
        }
        world
            .entity_mut(character)
            .insert(KinematicCharacterControllerOutput {
                grounded,
                ..default()
            });
        grounded
    }

    /// Runs one frame with Space pressed this frame or not.
    fn jump_frame(app: &mut App, dt: f32, space: bool) {
        clear_keys(app);
        if space {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        advance_time(app, dt);
        app.update();
    }

    fn vertical_velocity(app: &App, character: Entity) -> f32 {
        app.world()
            .entity(character)
            .get::<FootMotion>()
            .unwrap()
            .vertical_velocity
    }

    fn rotation(app: &App, entity: Entity) -> Quat {
        app.world()
            .entity(entity)
            .get::<Transform>()
            .unwrap()
            .rotation
    }

    #[test]
    fn jump_from_ground_rises_then_lands_without_bounce() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let ground_y = app
            .world()
            .entity(character)
            .get::<Transform>()
            .unwrap()
            .translation
            .y;
        let dt = 1.0 / 60.0;

        let mut peak = 0.0_f32;
        let mut grounded = false;
        for frame in 0..150 {
            jump_frame(&mut app, dt, frame == 0);
            grounded = apply_controller(&mut app, character, ground_y);
            if frame == 0 {
                assert!(!grounded, "takeoff leaves the ground");
                assert!(vertical_velocity(&app, character) > 0.0, "launch speed");
            }
            let height = app
                .world()
                .entity(character)
                .get::<Transform>()
                .unwrap()
                .translation
                .y
                - ground_y;
            peak = peak.max(height);
            if frame == 40 {
                // 0.67 s after takeoff: still airborne, with the jump pose blended in.
                assert!(!grounded, "still airborne at 0.67 s");
                let rig = app.world().entity(character).get::<FootRig>().unwrap();
                assert!(rotation(&app, rig.left_arm)
                    .abs_diff_eq(Quat::from_rotation_x(AIR_ARM_RAISE), 0.02));
                assert!(rotation(&app, rig.right_arm)
                    .abs_diff_eq(Quat::from_rotation_x(AIR_ARM_RAISE), 0.02));
                assert!(rotation(&app, rig.left_leg)
                    .abs_diff_eq(Quat::from_rotation_x(AIR_HIP_TUCK), 0.02));
                assert!(rotation(&app, rig.left_knee)
                    .abs_diff_eq(Quat::from_rotation_x(AIR_KNEE_BEND), 0.02));
            }
        }

        assert!(peak > 1.2 && peak <= 1.4, "apex {peak} m");
        assert!(grounded, "landed after 2.5 s");
        // Landing clears the velocity to the per-frame gravity step: no bounce.
        assert!(approx(vertical_velocity(&app, character), -GRAVITY * dt));
        // Standing again: every limb returns to the standing pose.
        let rig = app.world().entity(character).get::<FootRig>().unwrap();
        for handle in [
            rig.left_arm,
            rig.right_arm,
            rig.left_leg,
            rig.right_leg,
            rig.left_knee,
            rig.right_knee,
        ] {
            assert!(
                rotation(&app, handle).abs_diff_eq(Quat::IDENTITY, 1e-5),
                "pivot {handle:?} did not return to rest"
            );
        }
    }

    #[test]
    fn space_in_the_air_does_not_jump_again() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let ground_y = app
            .world()
            .entity(character)
            .get::<Transform>()
            .unwrap()
            .translation
            .y;
        let dt = 1.0 / 60.0;

        jump_frame(&mut app, dt, true);
        apply_controller(&mut app, character, ground_y);
        for _ in 0..20 {
            jump_frame(&mut app, dt, false);
            apply_controller(&mut app, character, ground_y);
        }
        let before = vertical_velocity(&app, character);
        assert!(before > 0.0, "still rising {before}");

        jump_frame(&mut app, dt, true);
        let grounded = apply_controller(&mut app, character, ground_y);
        assert!(!grounded);
        // A re-jump would reset the speed to JUMP_SPEED; instead gravity just continues.
        let after = vertical_velocity(&app, character);
        assert!(
            approx(after, before - GRAVITY * dt),
            "before {before} after {after}"
        );
    }

    #[test]
    fn coyote_time_allows_jump_just_after_leaving_ground() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let dt = 1.0 / 60.0;

        // Standing on the ground opens the coyote window.
        jump_frame(&mut app, dt, false);
        // Ground contact drops for three frames (0.05 s); Space still jumps.
        set_ground_contact(&mut app, character, false);
        for _ in 0..3 {
            jump_frame(&mut app, dt, false);
        }
        jump_frame(&mut app, dt, true);
        assert!(vertical_velocity(&app, character) > 0.0);
    }

    #[test]
    fn coyote_time_expires_after_point_one_second() {
        let mut app = animation_app();
        let character = spawn_on_foot_character(&mut app);
        let dt = 1.0 / 60.0;

        jump_frame(&mut app, dt, false);
        // Eight airborne frames (0.13 s) exceed the 0.1 s window.
        set_ground_contact(&mut app, character, false);
        for _ in 0..8 {
            jump_frame(&mut app, dt, false);
        }
        jump_frame(&mut app, dt, true);
        assert!(vertical_velocity(&app, character) < 0.0);
    }
}

#[cfg(test)]
mod parked_physics_tests {
    use super::*;
    use crate::hijack::vehicle_spec;
    use bevy::asset::AssetPlugin;
    use bevy::ecs::system::SystemState;
    use bevy::time::{TimePlugin, TimeUpdateStrategy};
    use bevy::transform::TransformPlugin;
    use bevy::world_serialization::WorldAsset;
    use bevy_garage_car::{aero_system, esp_system, spawn_car_with_spec, CarSpec, SEDAN_CAR_MASS};
    use bevy_rapier3d::plugin::{NoUserData, RapierPhysicsPlugin, ReadRapierContext, WriteRapierContext};
    use std::time::Duration;

    const DT: f32 = 1.0 / 60.0;
    /// Frames after exit before measuring the parked car (3.5 s).
    const PARK_FRAMES: usize = 210;
    /// Frames parked before re-boarding (4 s).
    const REBOARD_FRAMES: usize = 240;
    /// Measured window after re-boarding (2 s).
    const WINDOW_FRAMES: usize = 120;
    /// Crash run length (3 s).
    const CRASH_FRAMES: usize = 180;
    /// Re-boarding acceptance: peak speed (m/s) and height change (m).
    const MAX_REST_SPEED: f32 = 1.0;
    const MAX_REST_RISE: f32 = 0.3;
    /// Crash acceptance: height change (m) and speed slack over the impact speed (m/s).
    const MAX_CRASH_RISE: f32 = 0.5;
    const SPEED_SLACK: f32 = 0.5;
    /// Gap between the striker and the parked car centers at the start (m).
    const CRASH_GAP: f32 = 12.0;
    /// Clearance added above the resting height when spawning, as in hijack.
    const SPAWN_CLEARANCE: f32 = 0.06;

    fn configure_game_rapier(mut context: WriteRapierContext) {
        let Ok(mut context) = context.single_mut() else {
            return;
        };
        let params = &mut context.simulation.integration_parameters;
        params.num_solver_iterations = 6;
        params.warmstart_coefficient = 0.;
        params.contact_softness.natural_frequency = 50.;
        params.contact_softness.damping_ratio = 50.;
    }

    /// Rapier world with the on-foot enter/exit system, the car aero and ESP
    /// systems, and a road ground, all at the game's timestep.
    fn physics_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            AssetPlugin::default(),
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ))
        .insert_resource(TimestepMode::Interpolated {
            dt: DT,
            time_scale: 1.0,
            substeps: 20,
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(DT)))
        .init_asset::<WorldAsset>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .add_message::<HijackRequest>()
        .add_systems(Startup, configure_game_rapier)
        .add_systems(
            Update,
            (enter_exit_car_system, aero_system, esp_system).chain(),
        );
        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(1000.0, 0.5, 1000.0),
            Friction::coefficient(3.0),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));
        app.finish();
        app
    }

    /// The six vehicle kinds, then the default sedan as `None`.
    fn all_kinds() -> impl Iterator<Item = Option<VehicleKind>> {
        std::iter::once(None).chain(VehicleKind::ALL.iter().map(|kind| Some(*kind)))
    }

    fn spec_and_mass(kind: Option<VehicleKind>) -> (CarSpec, f32) {
        match kind {
            Some(kind) => (vehicle_spec(kind), kind.mass()),
            None => (CarSpec::default(), SEDAN_CAR_MASS),
        }
    }

    /// Spawns a driven car (with `Player`) of `kind` resting on the ground at `x`/`z`.
    fn spawn_driven(app: &mut App, kind: Option<VehicleKind>, x: f32, z: f32) -> Entity {
        let (spec, mass) = spec_and_mass(kind);
        let transform = Transform::from_xyz(x, spec.ground_offset() + SPAWN_CLEARANCE, z);
        let car = {
            let mut commands = app.world_mut().commands();
            spawn_car_with_spec(
                &mut commands,
                None,
                &Handle::<WorldAsset>::default(),
                true,
                transform,
                spec,
                mass,
            )
        };
        app.world_mut().flush();
        car
    }

    /// Simulates one frame where F was just pressed, then clears the input.
    fn press_f(app: &mut App) {
        {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            input.press(KeyCode::KeyF);
        }
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn run(app: &mut App, frames: usize) {
        for _ in 0..frames {
            app.update();
        }
    }

    fn character(app: &mut App) -> Entity {
        let world = app.world_mut();
        let mut query = world.query_filtered::<Entity, With<FootCharacter>>();
        query.iter(world).next().expect("on-foot character after exit")
    }

    fn height(app: &App, entity: Entity) -> f32 {
        app.world().entity(entity).get::<Transform>().unwrap().translation.y
    }

    fn body_speed(app: &App, entity: Entity) -> f32 {
        app.world()
            .entity(entity)
            .get::<Velocity>()
            .unwrap()
            .linear
            .length()
    }

    /// Driven car of `kind` at the origin, stepped out of: it is parked locally
    /// and the on-foot character stands beside it. Returns the parked car.
    fn park_locally(app: &mut App, kind: Option<VehicleKind>) -> Entity {
        let car = spawn_driven(app, kind, 0.0, 0.0);
        run(app, 10);
        press_f(app);
        assert!(app.world().entity(car).get::<ParkedCar>().is_some());
        car
    }

    /// Peak 3D speed and height change of `car` over `frames`, against its height
    /// at the start of the window.
    fn measure(app: &mut App, car: Entity, frames: usize) -> (f32, f32) {
        let base_y = height(app, car);
        let mut peak_speed = 0f32;
        let mut peak_rise = 0f32;
        for _ in 0..frames {
            app.update();
            peak_speed = peak_speed.max(body_speed(app, car));
            peak_rise = peak_rise.max((height(app, car) - base_y).abs());
        }
        (peak_speed, peak_rise)
    }

    #[test]
    fn local_parked_car_stays_still_after_reboarding_for_every_kind() {
        for kind in all_kinds() {
            let mut app = physics_app();
            let car = park_locally(&mut app, kind);
            run(&mut app, REBOARD_FRAMES);
            press_f(&mut app);
            assert!(app.world().entity(car).get::<Player>().is_some());
            let (peak_speed, rise) = measure(&mut app, car, WINDOW_FRAMES);
            assert!(
                peak_speed <= MAX_REST_SPEED && rise <= MAX_REST_RISE,
                "kind {kind:?}: re-boarded peak speed {peak_speed:.2} m/s, height change {rise:.3} m"
            );
        }
    }

    /// Drives the default sedan at `speed` into a locally parked car of `kind` and
    /// returns (striker passed through, peak speeds of both, height changes).
    struct Crash {
        passed_through: bool,
        peak_speed: f32,
        peak_rise: f32,
    }

    fn crash(kind: Option<VehicleKind>, speed: f32) -> Crash {
        let mut app = physics_app();
        let parked = park_locally(&mut app, kind);
        run(&mut app, PARK_FRAMES);
        let parked_spec = spec_and_mass(kind).0;
        let striker_spec = CarSpec::default();
        let parked_base_y = height(&app, parked);

        let striker = spawn_driven(&mut app, None, 0.0, -CRASH_GAP);
        let striker_base_y = height(&app, striker);
        app.world_mut()
            .entity_mut(striker)
            .get_mut::<Velocity>()
            .unwrap()
            .linear = Vec3::new(0.0, 0.0, speed);

        let mut peak_speed = 0f32;
        let mut peak_rise = 0f32;
        for _ in 0..CRASH_FRAMES {
            app.update();
            peak_speed = peak_speed
                .max(body_speed(&app, striker))
                .max(body_speed(&app, parked));
            peak_rise = peak_rise
                .max((height(&app, striker) - striker_base_y).abs())
                .max((height(&app, parked) - parked_base_y).abs());
        }
        // The striker's front face against the parked car's rear face (+Z forward).
        let striker_front = app.world().entity(striker).get::<Transform>().unwrap().translation.z
            + striker_spec.size.hl;
        let parked_rear = app.world().entity(parked).get::<Transform>().unwrap().translation.z
            - parked_spec.size.hl;
        Crash {
            passed_through: striker_front > parked_rear + SPEED_SLACK,
            peak_speed,
            peak_rise,
        }
    }

    #[test]
    fn driving_car_stops_at_local_parked_car_for_every_kind_at_5_and_15_mps() {
        for kind in all_kinds() {
            for speed in [5.0, 15.0] {
                let result = crash(kind, speed);
                assert!(
                    !result.passed_through,
                    "kind {kind:?} at {speed} m/s: striker passed through the parked car"
                );
                assert!(
                    result.peak_speed <= speed + SPEED_SLACK,
                    "kind {kind:?} at {speed} m/s: peak speed {:.2} m/s above impact speed",
                    result.peak_speed
                );
                assert!(
                    result.peak_rise <= MAX_CRASH_RISE,
                    "kind {kind:?} at {speed} m/s: height change {:.3} m",
                    result.peak_rise
                );
            }
        }
    }

    /// Whether any car body or wheel overlaps the character's capsule at `character`.
    fn car_overlaps_character(app: &mut App, character: Entity) -> bool {
        let shape = app
            .world()
            .entity(character)
            .get::<Collider>()
            .expect("character collider")
            .clone();
        let pose = *app.world().entity(character).get::<Transform>().unwrap();
        let mut state = SystemState::<ReadRapierContext>::new(app.world_mut());
        let hits: Vec<Entity> = {
            let read = state.get(app.world()).unwrap();
            let context = read.single().unwrap();
            let mut hits = Vec::new();
            context.intersect_shape(
                pose.translation,
                pose.rotation,
                &shape,
                QueryFilter::default(),
                |entity, _| {
                    hits.push(entity);
                    true
                },
            );
            hits
        };
        hits.into_iter().filter(|entity| *entity != character).any(|entity| {
            let world = app.world();
            world.entity(entity).get::<Car>().is_some()
                || world.entity(entity).get::<ImpulseJoint>().is_some()
        })
    }

    #[test]
    fn character_beside_parked_car_is_not_overlapped_for_every_kind() {
        for kind in all_kinds() {
            let mut app = physics_app();
            park_locally(&mut app, kind);
            run(&mut app, PARK_FRAMES);
            let character = character(&mut app);
            assert!(
                !car_overlaps_character(&mut app, character),
                "kind {kind:?}: a car overlaps the character that stepped out"
            );
        }
    }
}
