// 도보 플레이어가 NPC 차를 탈취하면 NPC를 운전 가능한 물리 차량으로 교체하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{spawn_car, CarRes, CarWheels};
use bevy_rapier3d::prelude::Velocity;

use crate::{HijackRequest, NpcCar};

/// Height at which the physical player car body spawns in the open world,
/// matching `RoadGraph::spawn_transform_near`.
const CAR_SPAWN_Y: f32 = 0.47;

/// Momentum (linear velocity, m/s) to apply to a freshly hijacked car body and
/// its wheels on the next frame, once `spawn_car`'s deferred commands have
/// materialized `CarWheels` on the body.
#[derive(Component)]
pub struct HijackMomentum(Vec3);

/// Spawn transform for the physical car replacing an NPC car: keeps only the
/// NPC's yaw (pure rotation around +Y, no pitch or roll) at the NPC's x/z and
/// the open-world car spawn height.
pub fn hijack_spawn_transform(npc: &Transform) -> Transform {
    let forward = npc.rotation * Vec3::Z;
    let yaw = forward.x.atan2(forward.z);
    Transform::from_translation(Vec3::new(npc.translation.x, CAR_SPAWN_Y, npc.translation.z))
        .with_rotation(Quat::from_rotation_y(yaw))
}

/// Applies pending momentum to last frame's hijacked cars and clears the marker.
fn apply_pending_momentum(
    commands: &mut Commands,
    pending: &Query<(Entity, &CarWheels, &HijackMomentum)>,
    velocities: &mut Query<&mut Velocity>,
) {
    for (entity, wheels, momentum) in pending {
        for target in std::iter::once(entity).chain(wheels.entities) {
            if let Ok(mut velocity) = velocities.get_mut(target) {
                velocity.linear = momentum.0;
            }
        }
        commands.entity(entity).remove::<HijackMomentum>();
    }
}

/// Replaces each hijacked `NpcCar` with a drivable physical car keeping the
/// NPC's position, yaw and speed.
///
/// `spawn_car` is fully deferred (it spawns the body and the four wheels through
/// `Commands`), so the new wheel entities cannot be queried in the same system
/// run. Inserting `Velocity` for the body would safely override `spawn_car`'s
/// `Velocity::zero()` (the later command wins), but the wheel entities are only
/// known once those commands apply. The car body is therefore tagged with
/// `HijackMomentum`, and on the next frame's run of this system the body and
/// its `CarWheels` entities receive the same linear velocity so the car starts
/// rolling as one unit.
///
/// Every `HijackRequest` is consumed. If the `CarRes` scenes are not loaded yet
/// (only possible if `car_start_system` has not run, which cannot happen in the
/// open-world schedule), a warning is logged and no physical car is spawned; the
/// NPC is still despawned and the on-foot character is already gone, so in that
/// impossible case the player is left without a car.
pub fn hijack_system(
    mut commands: Commands,
    mut requests: MessageReader<HijackRequest>,
    car_res: Res<CarRes>,
    npcs: Query<(), With<NpcCar>>,
    pending: Query<(Entity, &CarWheels, &HijackMomentum)>,
    mut velocities: Query<&mut Velocity>,
) {
    apply_pending_momentum(&mut commands, &pending, &mut velocities);

    for request in requests.read() {
        // The NPC may already be gone (e.g. despawned by traffic unloading its
        // chunk in the same frame); never panic on a stale entity.
        if npcs.contains(request.npc) {
            if let Ok(mut npc) = commands.get_entity(request.npc) {
                npc.try_despawn();
            }
        }

        let (Some(car_scene), Some(wheel_scene)) =
            (car_res.car_scene.as_ref(), car_res.wheel_scene.as_ref())
        else {
            // The world crate does not enable bevy's `bevy_log` feature, so the
            // `warn!` macro is unavailable here; report on stderr instead.
            eprintln!(
                "warning: hijack: CarRes scenes are not loaded; cannot spawn a physical car for the hijacked NPC"
            );
            continue;
        };

        let transform = hijack_spawn_transform(&request.transform);
        let forward = transform.rotation * Vec3::Z;
        // Car::new (used by spawn_car) starts with gas = 0, brake = 0 and
        // steering = 0, so the pedals are neutral without extra work.
        let car = spawn_car(&mut commands, car_scene, wheel_scene, true, transform);
        commands
            .entity(car)
            .insert(HijackMomentum(forward * request.speed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VehicleKind;
    use bevy_garage_car::{Car, Player};

    const SPEED: f32 = 12.5;

    fn npc_car() -> NpcCar {
        NpcCar {
            edge: 0,
            from: 0,
            progress: 0.,
            speed: SPEED,
            cruise: SPEED,
            next_edge: None,
            turn: None,
        }
    }

    fn loaded_car_res() -> CarRes {
        CarRes {
            car_scene: Some(Handle::default()),
            wheel_scene: Some(Handle::default()),
            show_rays: false,
        }
    }

    fn hijack_app(car_res: CarRes) -> App {
        let mut app = App::new();
        app.add_message::<HijackRequest>()
            .insert_resource(car_res)
            .add_systems(Update, hijack_system);
        app
    }

    fn player_cars(app: &mut App) -> Vec<(Entity, Transform, [f32; 3])> {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(Entity, &Transform, &Car), With<Player>>();
        query
            .iter(world)
            .map(|(entity, transform, car)| {
                (entity, *transform, [car.gas, car.brake, car.steering])
            })
            .collect()
    }

    fn linear_velocity(app: &App, entity: Entity) -> Vec3 {
        app.world()
            .entity(entity)
            .get::<Velocity>()
            .expect("Velocity component")
            .linear
    }

    #[test]
    fn hijack_spawn_transform_keeps_yaw_only() {
        for yaw in [0.0_f32, 0.9, -2.1, std::f32::consts::PI] {
            let npc = Transform::from_xyz(12.5, 1.05, -7.25).with_rotation(
                Quat::from_rotation_y(yaw)
                    * Quat::from_rotation_x(0.4)
                    * Quat::from_rotation_z(-0.3),
            );
            let out = hijack_spawn_transform(&npc);
            assert_eq!(out.translation, Vec3::new(12.5, 0.47, -7.25));
            let expected = Quat::from_rotation_y(yaw);
            assert!((out.rotation * Vec3::Z).distance(expected * Vec3::Z) < 1e-5);
            // Pure yaw: local up maps to world up, so pitch and roll are gone.
            assert!((out.rotation * Vec3::Y).distance(Vec3::Y) < 1e-5);
        }
    }

    #[test]
    fn hijack_replaces_npc_with_physical_car_carrying_momentum() {
        let mut app = hijack_app(loaded_car_res());
        let yaw = 0.6_f32;
        let npc_transform = Transform::from_xyz(5., 1.05, -3.)
            .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.25));
        let npc = app.world_mut().spawn((npc_car(), npc_transform)).id();
        let _ = app.world_mut().write_message(HijackRequest {
            npc,
            transform: npc_transform,
            speed: SPEED,
            kind: VehicleKind::Sedan,
        });
        app.update();

        // The NPC is gone, replaced by one player-driven car with neutral pedals.
        assert!(app.world().get_entity(npc).is_err());
        let cars = player_cars(&mut app);
        assert_eq!(cars.len(), 1);
        let (car_entity, car_tf, pedals) = cars[0];
        assert_ne!(car_entity, npc);
        assert_eq!(pedals, [0., 0., 0.]);
        assert_eq!(car_tf.translation, Vec3::new(5., 0.47, -3.));
        let forward = Vec3::new(yaw.sin(), 0., yaw.cos());
        assert!((car_tf.rotation * Vec3::Z).distance(forward) < 1e-5);
        assert!((car_tf.rotation * Vec3::Y).distance(Vec3::Y) < 1e-5);

        let wheels = app
            .world()
            .entity(car_entity)
            .get::<CarWheels>()
            .expect("CarWheels on the hijacked car")
            .entities;
        for (i, wheel) in wheels.iter().enumerate() {
            assert!(app.world().get_entity(*wheel).is_ok(), "wheel {i} missing");
        }
        // `spawn_car` starts the bodies at rest; the momentum is applied on the
        // next frame once the wheels exist in the world.
        assert_eq!(linear_velocity(&app, car_entity), Vec3::ZERO);
        app.update();
        for (i, wheel) in wheels.iter().enumerate() {
            // Same linear velocity as the body so the joints do not jerk.
            assert!(
                (linear_velocity(&app, *wheel) - forward * SPEED).length() < 1e-4,
                "wheel {i} momentum"
            );
        }
        assert!((linear_velocity(&app, car_entity) - forward * SPEED).length() < 1e-4);
        assert!(app
            .world()
            .entity(car_entity)
            .get::<HijackMomentum>()
            .is_none());
    }

    #[test]
    fn hijack_spawns_car_even_when_npc_is_already_gone() {
        let mut app = hijack_app(loaded_car_res());
        let gone = app.world_mut().spawn_empty().id();
        app.world_mut().despawn(gone);
        let _ = app.world_mut().write_message(HijackRequest {
            npc: gone,
            transform: Transform::from_xyz(1., 1.05, 2.),
            speed: 0.,
            kind: VehicleKind::Sedan,
        });
        app.update();

        let cars = player_cars(&mut app);
        assert_eq!(cars.len(), 1);
        assert_eq!(cars[0].1.translation, Vec3::new(1., 0.47, 2.));
        assert!((cars[0].1.rotation * Vec3::Z).distance(Vec3::Z) < 1e-5);
    }

    #[test]
    fn hijack_without_loaded_scenes_despawns_npc_and_spawns_nothing() {
        let mut app = hijack_app(CarRes::default());
        let transform = Transform::from_xyz(0., 1., 0.);
        let npc = app.world_mut().spawn((npc_car(), transform)).id();
        let _ = app.world_mut().write_message(HijackRequest {
            npc,
            transform,
            speed: 5.,
            kind: VehicleKind::Sedan,
        });
        app.update();

        assert!(app.world().get_entity(npc).is_err());
        assert!(player_cars(&mut app).is_empty());
    }
}
