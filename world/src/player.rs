// 도보 플레이어 캐릭터 이동과 차량 탑승·하차(Player 마커 이동)를 처리하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{Car, CarWheels, Player, CAR_TRAINING_GROUP, STATIC_GROUP};
use bevy_rapier3d::prelude::*;

use crate::{chunk_of, ChunkMember, HijackRequest, NpcCar, VehicleKind, ENTER_RANGE};

/// Sideways offset of the exit spot from the car center (car local +X is left).
const EXIT_OFFSET: f32 = 2.5;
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
/// Capsule radius and cylindrical half height: total height 2 * (0.6 + 0.3) = 1.8 m.
const CHARACTER_RADIUS: f32 = 0.3;
const CHARACTER_HALF_HEIGHT: f32 = 0.6;
/// Height of the capsule center above the character's feet.
const CHARACTER_CENTER_HEIGHT: f32 = CHARACTER_HALF_HEIGHT + CHARACTER_RADIUS;
/// Ground surface height (the road graph lies on y = 0).
const GROUND_Y: f32 = 0.0;

// Character mesh proportions relative to the capsule center.
const BODY_MESH_LENGTH: f32 = 1.0;
const BODY_MESH_Y: f32 = -0.1;
const HEAD_RADIUS: f32 = 0.2;
const HEAD_MESH_Y: f32 = 0.68;

/// Marks the on-foot character entity.
#[derive(Component)]
pub struct FootCharacter;

/// Vertical velocity of the on-foot character, stored on the character so every
/// fresh spawn starts at rest.
#[derive(Component, Default)]
pub struct FootMotion {
    pub vertical_velocity: f32,
}

/// Marks the car left behind by an exited player, remembering its wheel
/// entities so the parking helper can stop their spin while the player walks.
#[derive(Component)]
pub struct ParkedCar {
    wheels: Option<[Entity; 4]>,
}

/// Mesh and material handles shared by every on-foot character spawn.
pub struct FootAssets {
    body_mesh: Handle<Mesh>,
    head_mesh: Handle<Mesh>,
    body_material: Handle<StandardMaterial>,
    head_material: Handle<StandardMaterial>,
}

/// Yaw angle from the local +Z forward direction of `rotation`, in radians.
fn forward_yaw(rotation: &Quat) -> f32 {
    let forward = *rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

/// Sideways exit spot: 2.5 m along the car's local +X (left), at ground height,
/// facing the car's yaw only.
fn exit_transform(car_tf: &Transform, ground_y: f32) -> Transform {
    let left = car_tf.rotation * Vec3::X;
    let mut translation = car_tf.translation + left * EXIT_OFFSET;
    translation.y = ground_y + CHARACTER_CENTER_HEIGHT;
    let rotation = Quat::from_rotation_y(forward_yaw(&car_tf.rotation));
    Transform::from_translation(translation).with_rotation(rotation)
}

/// Index of the nearest candidate within `max_distance`, measured horizontally
/// (x/z) so a car on a slope or a character of different height still matches.
fn nearest_car_within(origin: Vec3, positions: &[Vec3], max_distance: f32) -> Option<usize> {
    positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let distance = origin.xz().distance(p.xz());
            (distance <= max_distance).then_some((i, distance))
        })
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
}

/// Which entity F targets while on foot: an index into the physical-car list
/// or into the NPC-car list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryTarget {
    Car(usize),
    Npc(usize),
}

/// Picks the nearest candidate within `range` across physical cars and NPC
/// cars, measured horizontally (x/z). A physical car wins a distance tie.
fn choose_entry(origin: Vec3, cars: &[Vec3], npcs: &[Vec3], range: f32) -> Option<EntryTarget> {
    let nearest_car = nearest_car_within(origin, cars, range);
    let nearest_npc = nearest_car_within(origin, npcs, range);
    match (nearest_car, nearest_npc) {
        (Some(car), Some(npc)) => {
            let car_distance = origin.xz().distance(cars[car].xz());
            let npc_distance = origin.xz().distance(npcs[npc].xz());
            if car_distance <= npc_distance {
                Some(EntryTarget::Car(car))
            } else {
                Some(EntryTarget::Npc(npc))
            }
        }
        (Some(car), None) => Some(EntryTarget::Car(car)),
        (None, Some(npc)) => Some(EntryTarget::Npc(npc)),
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

/// Axes locked on a parked car: horizontal motion and rotation are held while
/// vertical motion stays free so the car can still settle onto the ground.
fn parked_locked_axes() -> LockedAxes {
    LockedAxes::TRANSLATION_LOCKED_X
        | LockedAxes::TRANSLATION_LOCKED_Z
        | LockedAxes::ROTATION_LOCKED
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
/// also keeps horizontal motion/rotation locked and its residual planar,
/// angular and wheel velocities cleared every frame until it is entered again.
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
pub fn enter_exit_car_system(
    mut commands: Commands,
    input: Res<ButtonInput<KeyCode>>,
    characters: Query<(Entity, &Transform), (With<Player>, With<FootCharacter>)>,
    mut cars: Query<(
        Entity,
        &Transform,
        &mut Car,
        Option<&Player>,
        Option<&CarWheels>,
        Option<&ParkedCar>,
    )>,
    npcs: Query<(Entity, &Transform, &NpcCar, Option<&VehicleKind>), Without<Car>>,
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
        let mut candidates: Vec<(Entity, Vec3, bool, Option<[Entity; 4]>)> = Vec::new();
        for (entity, tf, _car, _player, wheels, parked) in cars.iter_mut() {
            candidates.push((
                entity,
                tf.translation,
                parked.is_some(),
                wheels.map(|w| w.entities),
            ));
        }
        let positions: Vec<Vec3> = candidates.iter().map(|(_, pos, _, _)| *pos).collect();
        let npc_candidates: Vec<(Entity, Transform, f32, VehicleKind)> = npcs
            .iter()
            .map(|(entity, tf, npc, kind)| {
                (entity, *tf, npc.speed, kind.copied().unwrap_or(VehicleKind::Sedan))
            })
            .collect();
        let npc_positions: Vec<Vec3> = npc_candidates
            .iter()
            .map(|(_, tf, _, _)| tf.translation)
            .collect();
        let Some(target) = choose_entry(
            character_tf.translation,
            &positions,
            &npc_positions,
            ENTER_RANGE,
        ) else {
            return;
        };
        let index = match target {
            EntryTarget::Car(index) => index,
            EntryTarget::Npc(index) => {
                let (npc_entity, transform, speed, kind) = npc_candidates[index];
                hijack_requests.write(HijackRequest {
                    npc: npc_entity,
                    transform,
                    speed,
                    kind,
                });
                commands.entity(character_entity).despawn();
                return;
            }
        };
        let (car_entity, _, was_parked, wheels) = candidates[index];
        commands.entity(car_entity).insert(Player);
        if was_parked {
            commands.entity(car_entity).remove::<LockedAxes>();
            commands.entity(car_entity).remove::<ParkedCar>();
            commands.entity(car_entity).remove::<ChunkMember>();
            if let Some(wheels) = wheels {
                for wheel in wheels {
                    commands.entity(wheel).remove::<ChunkMember>();
                }
            }
        }
        commands.entity(character_entity).despawn();
        if let Ok((_, _, mut car, _, _, _)) = cars.get_mut(car_entity) {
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
        for (entity, tf, _car, player, wheels, _parked) in cars.iter_mut() {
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
    ));
    if let Some(wheels) = wheels {
        // Tag the wheels with the same chunk so unloading the parked car's
        // chunk despawns the body and all four wheels together.
        for wheel in wheels {
            commands.entity(wheel).insert(ChunkMember(car_chunk));
        }
    }
    if let Ok((_, _, mut car, _, _, _)) = cars.get_mut(car_entity) {
        // Leave the pedals neutral while the player is on foot so the car gets
        // neither engine nor brake torque.
        car.gas = 0.;
        car.brake = 0.;
        car.steering = 0.;
    }
    stop_parked_car(&mut velocities, car_entity, wheels);

    if assets.is_none() {
        *assets = Some(FootAssets {
            body_mesh: meshes.add(Capsule3d::new(CHARACTER_RADIUS, BODY_MESH_LENGTH)),
            head_mesh: meshes.add(Sphere::new(HEAD_RADIUS)),
            body_material: materials.add(StandardMaterial {
                base_color: Srgba::hex("2f6fde").unwrap().into(),
                perceptual_roughness: 0.8,
                ..default()
            }),
            head_material: materials.add(StandardMaterial {
                base_color: Srgba::hex("f1c27d").unwrap().into(),
                perceptual_roughness: 0.8,
                ..default()
            }),
        });
    }
    let foot_assets = assets.as_ref().unwrap();
    let transform = exit_transform(&car_tf, GROUND_Y);

    let character = commands
        .spawn((
            Name::new("player_character"),
            Player,
            FootCharacter,
            FootMotion::default(),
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
    commands.spawn((
        Mesh3d(foot_assets.body_mesh.clone()),
        MeshMaterial3d(foot_assets.body_material.clone()),
        Transform::from_xyz(0., BODY_MESH_Y, 0.),
        Visibility::Inherited,
        ChildOf(character),
    ));
    commands.spawn((
        Mesh3d(foot_assets.head_mesh.clone()),
        MeshMaterial3d(foot_assets.head_material.clone()),
        Transform::from_xyz(0., HEAD_MESH_Y, 0.),
        Visibility::Inherited,
        ChildOf(character),
    ));
}

/// Moves the on-foot character with tank controls and applies gravity.
/// Only runs while a character entity carries the `Player` marker.
pub fn player_on_foot_system(
    time: Res<Time>,
    input: Res<ButtonInput<KeyCode>>,
    mut characters: Query<
        (
            &mut Transform,
            &mut KinematicCharacterController,
            &mut FootMotion,
            Option<&KinematicCharacterControllerOutput>,
        ),
        (With<Player>, With<FootCharacter>),
    >,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (mut transform, mut controller, mut motion, output) in &mut characters {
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
        let (new_yaw, planar) = foot_step(
            forward_yaw(&transform.rotation),
            forward_input,
            turn_input,
            running,
            dt,
        );
        transform.rotation = Quat::from_rotation_y(new_yaw);

        let grounded = output.is_some_and(|o| o.grounded);
        if grounded && motion.vertical_velocity < 0.0 {
            motion.vertical_velocity = 0.0;
        }
        motion.vertical_velocity = (motion.vertical_velocity - GRAVITY * dt).max(-TERMINAL_SPEED);
        let vertical = Vec3::Y * motion.vertical_velocity * dt;
        controller.translation = Some(planar + vertical);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn approx_vec(a: Vec3, b: Vec3) -> bool {
        a.abs_diff_eq(b, 1e-4)
    }

    #[test]
    fn nearest_car_within_picks_closest_inside_range() {
        let positions = [
            Vec3::new(3., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(5., 0., 0.),
        ];
        assert_eq!(
            nearest_car_within(Vec3::ZERO, &positions, ENTER_RANGE),
            Some(1)
        );
    }

    #[test]
    fn nearest_car_within_uses_horizontal_range_inclusive() {
        // The y difference (0.9 vs 100) must not matter.
        let positions = [Vec3::new(0., 100., 4.)];
        assert_eq!(
            nearest_car_within(Vec3::new(0., 0.9, 0.), &positions, ENTER_RANGE),
            Some(0)
        );
        assert_eq!(
            nearest_car_within(Vec3::ZERO, &[Vec3::new(4.001, 0., 0.)], ENTER_RANGE),
            None
        );
        assert_eq!(nearest_car_within(Vec3::ZERO, &[], ENTER_RANGE), None);
    }

    #[test]
    fn exit_transform_places_character_on_car_left_at_ground() {
        let car = Transform::from_xyz(10., 0.47, 20.);
        let exit = exit_transform(&car, GROUND_Y);
        assert!(approx_vec(exit.translation, Vec3::new(12.5, 0.9, 20.)));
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
        assert!(locked.contains(LockedAxes::ROTATION_LOCKED));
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
        // character appears 2.5 m to the car's left at ground height.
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
            Vec3::new(12.5, 0.9, 20.)
        ));
        assert!(approx_vec(character_tf.rotation * Vec3::Z, Vec3::Z));

        // An idle frame keeps exactly one Player on the same on-foot entity.
        update_idle(&mut app);
        assert_eq!(player_count(&mut app), 1);
        let characters = foot_characters(&mut app);
        assert_eq!(characters.len(), 1);
        assert_eq!(characters[0].0, character_entity);
        assert!(has_player(&app, character_entity));

        // Re-enter: the exited character is 2.5 m from the car, within 4 m.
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
        press_f(&mut app); // character waits at (2.5, 0.9, 0)

        // The first car is 2.5 m away; the second one is only 1 m away.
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
        let npcs = [Vec3::new(0., 0., 3.)];
        assert_eq!(
            choose_entry(Vec3::ZERO, &[], &npcs, ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
        // Out of range on the x/z plane (y is ignored), or nothing at all.
        assert_eq!(
            choose_entry(Vec3::ZERO, &[], &[Vec3::new(4.001, 0., 0.)], ENTER_RANGE),
            None
        );
        assert_eq!(choose_entry(Vec3::ZERO, &[], &[], ENTER_RANGE), None);
        assert_eq!(
            choose_entry(
                Vec3::new(0., 100., 0.),
                &[],
                &[Vec3::new(4., 0., 0.)],
                ENTER_RANGE
            ),
            Some(EntryTarget::Npc(0))
        );
    }

    #[test]
    fn choose_entry_picks_car_only_when_in_range() {
        let cars = [Vec3::new(2., 0., 0.)];
        assert_eq!(
            choose_entry(Vec3::ZERO, &cars, &[], ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        assert_eq!(
            choose_entry(Vec3::ZERO, &[Vec3::new(0., 0., 4.001)], &[], ENTER_RANGE),
            None
        );
    }

    #[test]
    fn choose_entry_picks_nearest_between_car_and_npc() {
        let origin = Vec3::new(0., 0.9, 0.);
        let cars = [Vec3::new(3., 0., 0.), Vec3::new(0.5, 0., 0.)];
        let npcs = [Vec3::new(1., 0., 0.)];
        // The nearest car at 0.5 m beats the NPC at 1 m.
        assert_eq!(
            choose_entry(origin, &cars, &npcs, ENTER_RANGE),
            Some(EntryTarget::Car(1))
        );
        // With the closer car removed, the NPC at 1 m beats the car at 3 m.
        assert_eq!(
            choose_entry(origin, &cars[..1], &npcs, ENTER_RANGE),
            Some(EntryTarget::Npc(0))
        );
        // Out-of-range candidates on the other list are ignored.
        assert_eq!(
            choose_entry(
                origin,
                &[Vec3::new(9., 0., 0.)],
                &[Vec3::new(0., 0., 2.)],
                ENTER_RANGE
            ),
            Some(EntryTarget::Npc(0))
        );
        assert_eq!(
            choose_entry(
                origin,
                &[Vec3::new(0., 0., 2.)],
                &[Vec3::new(9., 0., 0.)],
                ENTER_RANGE
            ),
            Some(EntryTarget::Car(0))
        );
    }

    #[test]
    fn choose_entry_tie_goes_to_car() {
        let origin = Vec3::new(0., 0.9, 0.);
        // Same distance on opposite sides: the physical car wins.
        let cars = [Vec3::new(2., 0., 0.)];
        let npcs = [Vec3::new(-2., 0., 0.)];
        assert_eq!(
            choose_entry(origin, &cars, &npcs, ENTER_RANGE),
            Some(EntryTarget::Car(0))
        );
        // A tie further out (y differs, x/z equal) also goes to the car.
        let cars = [Vec3::new(2.4, 0.06, 3.2)];
        let npcs = [Vec3::new(2.4, 0.47, 3.2)];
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
        press_f(&mut app); // character waits at (2.5, 0.9, 0)

        let npc_tf = Transform::from_xyz(3.5, 0.2, 0.).with_rotation(Quat::from_rotation_y(0.75));
        let npc = app.world_mut().spawn((npc_tf, npc_car(12.5))).id();

        press_f(&mut app);
        // The NPC is closer (1 m) than the physical car (2.5 m): the character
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
}
