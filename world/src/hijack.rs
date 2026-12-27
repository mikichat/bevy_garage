// 도보 플레이어가 NPC 차를 탈취하면 NPC를 운전 가능한 물리 차량으로 교체하는 시스템
use bevy::prelude::*;
use bevy_garage_car::{spawn_car_with_spec, CarRes, CarSpec, CarWheels, SEDAN_CAR_MASS};
use bevy_rapier3d::dynamics::{ImpulseJoint, TypedJoint};
use bevy_rapier3d::prelude::Velocity;

use crate::npc_models::{spawn_car_model, PhysicalWheelRig};
use crate::{
    spawn_vehicle_visual, HijackRequest, NpcCar, VehicleColor, VehicleKind, VehicleModels,
};

/// Extra clearance above the resting body height when a hijacked car spawns,
/// matching the original 0.47 m spawn for the 0.41 m-resting Sedan (it drops
/// the last few centimetres onto its wheels).
const SPAWN_CLEARANCE: f32 = 0.06;

/// Chassis collision half-height for the NPC Sedan, equal to the legacy reference car's
/// `hh`. Larger kinds scale the collision half-height with `dims().height`
/// while keeping the same ratio, so the whole collision box is proportional to
/// the kind's outer size.
const SEDAN_BODY_HH: f32 = 0.35;

/// Wheel torque per kilogram of body mass: the legacy reference car has 1200 N·m
/// for 1000 kg, and scaling it with mass keeps heavy kinds (Bus, Truck) from having
/// sluggish starts without making light cars overpowered.
const TORQUE_PER_KG: f32 = 1.2;

fn max_speed(kind: VehicleKind) -> f32 {
    match kind {
        VehicleKind::Sedan | VehicleKind::Hatchback | VehicleKind::Suv => 45.0,
        VehicleKind::Van => 38.0,
        VehicleKind::Truck => 28.0,
        VehicleKind::Bus => 25.0,
    }
}

/// Maximum front-wheel steering angle (radians) for `kind`. The car crate's
/// default of 45° lets a Bus or Truck pivot almost in place, so larger kinds
/// get smaller angles. Turning radius is `wheelbase / tan(angle)` with
/// `wheelbase = front_z - physical_rear_z`: about 3.4 m for the Sedan, 2.9 m
/// Hatchback, 3.8 m Suv, 4.8 m Van, 7.4 m Truck and 13.2 m Bus. Every kind
/// stays under 20 m, so each can turn through a ROAD intersection of 20 m or
/// less on a 120 m block. `esp.rs` scales this angle by the same speed-based
/// steering gain for every kind.
fn max_steer_angle(kind: VehicleKind) -> f32 {
    let degrees = match kind {
        VehicleKind::Sedan | VehicleKind::Hatchback => 40.0,
        VehicleKind::Suv => 38.0,
        VehicleKind::Van => 35.0,
        VehicleKind::Truck => 30.0,
        VehicleKind::Bus => 28.0,
    };
    f32::to_radians(degrees)
}

/// Chassis half-height proportional to the kind's outer height, anchored so
/// the NPC Sedan keeps the legacy reference `hh` (0.35 m).
fn body_half_height(kind: VehicleKind) -> f32 {
    SEDAN_BODY_HH * (kind.dims().height / VehicleKind::Sedan.dims().height)
}

/// Physics spec for a hijacked vehicle of `kind`: body half-extents from
/// `dims()`, wheel size and axle positions from `wheel_layout()` (the same
/// values the NPC visual wheels use), top speed, mass-proportional torque, and
/// the per-kind maximum steering angle.
/// The 4-wheel physical rear axle sits at the midpoint of the visual rear
/// axles, so the 3-axle Truck gets one rear pair between its two rear axles.
pub(crate) fn vehicle_spec(kind: VehicleKind) -> CarSpec {
    let dims = kind.dims();
    let wheels = kind.wheel_layout();
    let mut spec = CarSpec::with_body(
        dims.width * 0.5,
        body_half_height(kind),
        dims.length * 0.5,
        wheels.radius,
        wheels.width,
        max_speed(kind),
        kind.mass() * TORQUE_PER_KG,
    )
    .with_axles(wheels.half_track, wheels.front_z, wheels.physical_rear_z());
    spec.wheel_max_angle = max_steer_angle(kind);
    spec
}

/// Spawn height for the body origin of a hijacked `kind`: its resting height
/// above the ground plus the same spawn clearance the Sedan used at 0.47 m.
fn spawn_height(kind: VehicleKind) -> f32 {
    vehicle_spec(kind).ground_offset() + SPAWN_CLEARANCE
}

/// Momentum (linear velocity, m/s) to apply to a freshly hijacked car body and
/// its wheels on the next frame, once `spawn_car_with_spec`'s deferred
/// commands have materialized `CarWheels` on the body.
#[derive(Component)]
pub struct HijackMomentum(Vec3);

/// Spawn transform for a physical car of `kind` replacing an NPC car: keeps
/// only the NPC's yaw (pure rotation around +Y, no pitch or roll) at the NPC's
/// x/z and the height that suits the kind's wheel size.
pub fn hijack_spawn_transform_for_kind(npc: &Transform, kind: VehicleKind) -> Transform {
    let forward = npc.rotation * Vec3::Z;
    let yaw = forward.x.atan2(forward.z);
    Transform::from_translation(Vec3::new(
        npc.translation.x,
        spawn_height(kind),
        npc.translation.z,
    ))
    .with_rotation(Quat::from_rotation_y(yaw))
}

/// Sedan spawn transform, kept for callers that predate per-kind vehicles.
/// Equivalent to `hijack_spawn_transform_for_kind(npc, VehicleKind::Sedan)`,
/// yielding the original 0.47 m spawn height.
pub fn hijack_spawn_transform(npc: &Transform) -> Transform {
    hijack_spawn_transform_for_kind(npc, VehicleKind::Sedan)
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

/// Replaces each hijacked `NpcCar` with a drivable physical car of the same
/// `VehicleKind`, keeping the NPC's position, yaw and speed.
///
/// The physical car is built from the kind's dimensions and mass with no body
/// gltf scene. With the real models loaded, the kind's car GLB is attached as its
/// visual (`PhysicalWheelRig`): its wheel nodes follow the physical wheels, and the
/// physical wheels get no kind-specific scene. Until then the kind's box visual is
/// attached and the physics wheels draw the default sedan wheel scene. `ground_offset` aligns the
/// visual's ground plane with the wheels' resting contact plane.
///
/// `spawn_car_with_spec` is fully deferred (it spawns the body and the four
/// wheels through `Commands`), so the new wheel entities cannot be queried in
/// the same system run. Inserting `Velocity` for the body would safely
/// override its `Velocity::zero()` (the later command wins), but the wheel
/// entities are only known once those commands apply. The car body is therefore
/// tagged with `HijackMomentum`, and on the next frame's run of this system the
/// body and its `CarWheels` entities receive the same linear velocity so the
/// car starts rolling as one unit.
///
/// Every `HijackRequest` is consumed. If the `CarRes` wheel scene is not loaded
/// yet (only possible if `car_start_system` has not run, which cannot happen in
/// the open-world schedule), a warning is logged and no physical car is spawned;
/// the NPC is still despawned and the on-foot character is already gone, so in
/// that impossible case the player is left without a car.
pub fn hijack_system(
    mut commands: Commands,
    mut requests: MessageReader<HijackRequest>,
    car_res: Res<CarRes>,
    models: Res<VehicleModels>,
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

        let Some(wheel_scene) = car_res.wheel_scene.as_ref() else {
            // The world crate does not enable bevy's `bevy_log` feature, so the
            // `warn!` macro is unavailable here; report on stderr instead.
            eprintln!(
                "warning: hijack: CarRes wheel scene is not loaded; cannot spawn a physical car for the hijacked NPC"
            );
            continue;
        };

        let kind = request.kind;
        let spec = vehicle_spec(kind);
        let ground_offset = spec.ground_offset();
        let transform = hijack_spawn_transform_for_kind(&request.transform, kind);
        let forward = transform.rotation * Vec3::Z;
        // Car::new (used by spawn_car_with_spec) starts with gas = 0, brake = 0
        // and steering = 0, so the pedals are neutral without extra work.
        // A default handle never loads, so the physics wheels draw nothing when the car GLB
        // provides the wheels.
        let no_wheel_scene = Handle::<WorldAsset>::default();
        let real = models.real.as_ref();
        let physical_wheel_scene = if real.is_some() {
            &no_wheel_scene
        } else {
            wheel_scene
        };
        let car = spawn_car_with_spec(
            &mut commands,
            None,
            physical_wheel_scene,
            true,
            transform,
            spec,
            kind.mass(),
        );
        commands.entity(car).insert((
            kind,
            VehicleColor(request.color_index),
            HijackMomentum(forward * request.speed),
        ));
        match real {
            Some(real) => {
                let visual = spawn_car_model(
                    &mut commands,
                    car,
                    real,
                    kind,
                    request.color_index,
                    ground_offset,
                    true,
                );
                commands.entity(visual).insert(PhysicalWheelRig::new(car));
            }
            None => {
                spawn_vehicle_visual(
                    &mut commands,
                    car,
                    &models,
                    kind,
                    request.color_index,
                    ground_offset,
                    false,
                );
            }
        }
    }
}

/// Resting world transform of a parked physical vehicle at ground x/z and yaw.
/// `None` kind is the default sedan; its resting height matches `CarSpec::default()`.
pub fn parked_vehicle_transform(x: f32, z: f32, yaw: f32, kind: Option<VehicleKind>) -> Transform {
    let spec = match kind {
        Some(kind) => vehicle_spec(kind),
        None => CarSpec::default(),
    };
    Transform::from_xyz(x, spec.ground_offset(), z).with_rotation(Quat::from_rotation_y(yaw))
}

/// Queues switching the contacts between a car's body and its own wheels.
///
/// A parked car's body uses the obstacle group `STATIC_GROUP` so other cars hit
/// it, which also lets it touch its wheels (their filter includes
/// `STATIC_GROUP`). Rapier joints allow contacts by default, so the wheels
/// overlapping the body would push the car up at about 130 m/s. Contacts stay
/// off while the car is parked and come back on when it is driven again. The
/// command runs after the car's `CarWheels` exists and before physics steps.
pub fn queue_wheel_body_contacts(commands: &mut Commands, car: Entity, enabled: bool) {
    commands.queue(move |world: &mut World| {
        let Some(wheels) = world.get::<CarWheels>(car).map(|wheels| wheels.entities) else {
            return;
        };
        for wheel in wheels {
            if let Some(mut impulse) = world.get_mut::<ImpulseJoint>(wheel) {
                if let TypedJoint::GenericJoint(joint) = &mut impulse.data {
                    joint.set_contacts_enabled(enabled);
                }
            }
        }
    });
}

/// Spawns a drivable physical car for a server-parked car of `kind`:
/// `None` builds the default sedan with its sedan scene, while a
/// `VehicleKind` builds the same per-kind physics body and visual the hijack
/// system uses. With `models` available the kind's car model is attached;
/// otherwise the box vehicle visual is used. The returned body is ready for
/// the parked-car components and becomes drivable when a player enters it.
pub fn spawn_parked_vehicle(
    commands: &mut Commands,
    models: Option<&VehicleModels>,
    car_res: Option<&CarRes>,
    kind: Option<VehicleKind>,
    color_index: usize,
    transform: Transform,
) -> Entity {
    let Some(kind) = kind else {
        let car_scene = car_res.and_then(|res| res.car_scene.as_ref());
        let wheel_scene = car_res
            .and_then(|res| res.wheel_scene.clone())
            .unwrap_or_default();
        // The default player sedan mass is defined with the car spec in bevy_garage_car.
        let car = spawn_car_with_spec(
            commands,
            car_scene,
            &wheel_scene,
            false,
            transform,
            CarSpec::default(),
            SEDAN_CAR_MASS,
        );
        queue_wheel_body_contacts(commands, car, false);
        return car;
    };
    let spec = vehicle_spec(kind);
    let ground_offset = spec.ground_offset();
    let real = models.and_then(|models| models.real.as_ref());
    let wheel_scene = car_res
        .and_then(|res| res.wheel_scene.clone())
        .unwrap_or_default();
    let no_wheel_scene = Handle::<WorldAsset>::default();
    let physical_wheel_scene = if real.is_some() {
        &no_wheel_scene
    } else {
        &wheel_scene
    };
    let car = spawn_car_with_spec(
        commands,
        None,
        physical_wheel_scene,
        false,
        transform,
        spec,
        kind.mass(),
    );
    queue_wheel_body_contacts(commands, car, false);
    commands.entity(car).insert((kind, VehicleColor(color_index)));
    match (real, models) {
        (Some(real), Some(_models)) => {
            let visual = spawn_car_model(
                commands,
                car,
                real,
                kind,
                color_index,
                ground_offset,
                true,
            );
            commands.entity(visual).insert(PhysicalWheelRig::new(car));
        }
        (None, Some(models)) => {
            spawn_vehicle_visual(
                commands,
                car,
                models,
                kind,
                color_index,
                ground_offset,
                false,
            );
        }
        _ => {}
    }
    car
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VehicleKind;
    use bevy_garage_car::{Car, Player};
    use bevy_rapier3d::prelude::{Collider, ColliderMassProperties, ColliderView};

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
        let mut meshes = Assets::<Mesh>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let models = VehicleModels::build(&mut meshes, &mut materials);
        app.add_message::<HijackRequest>()
            .insert_resource(car_res)
            .insert_resource(models)
            .add_systems(Update, hijack_system);
        app
    }

    fn hijacked_car(app: &mut App, kind: VehicleKind, yaw: f32) -> Entity {
        let npc_transform = Transform::from_xyz(5., 1.05, -3.)
            .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.25));
        let npc = app.world_mut().spawn((npc_car(), npc_transform)).id();
        let _ = app.world_mut().write_message(HijackRequest {
            npc,
            transform: npc_transform,
            speed: SPEED,
            kind,
            color_index: 0,
        });
        app.update();
        player_cars(app).into_iter().next().expect("hijacked car").0
    }

    fn collider_half_extents(app: &App, entity: Entity) -> Vec3 {
        let collider = app
            .world()
            .entity(entity)
            .get::<Collider>()
            .expect("Collider on the hijacked car");
        match collider.as_typed_shape() {
            ColliderView::RoundCuboid(round) => {
                round.inner_shape().half_extents() + Vec3::splat(round.border_radius())
            }
            other => panic!("expected round cuboid collider, got {other:?}"),
        }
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
            color_index: 0,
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
            color_index: 0,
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
            color_index: 0,
        });
        app.update();

        assert!(app.world().get_entity(npc).is_err());
        assert!(player_cars(&mut app).is_empty());
    }

    #[test]
    fn hijack_keeps_kind_mass_collider_and_visual_alignment() {
        let sedan_dims = VehicleKind::Sedan.dims();
        let expected_hh_ratio = SEDAN_BODY_HH / sedan_dims.height;
        let mut spawn_heights = Vec::new();

        for kind in VehicleKind::ALL {
            let mut app = hijack_app(loaded_car_res());
            let car = hijacked_car(&mut app, kind, 0.4);
            let dims = kind.dims();
            let spec = vehicle_spec(kind);
            let ground_offset = spec.ground_offset();
            let y = player_cars(&mut app)[0].1.translation.y;
            spawn_heights.push((kind, y));

            // The physical car keeps the hijacked kind.
            assert_eq!(
                app.world().entity(car).get::<VehicleKind>(),
                Some(&kind),
                "{kind:?} VehicleKind"
            );
            // No body gltf scene is attached; the kind visual is a child instead.
            let body = app.world().entity(car);
            assert!(
                body.get::<WorldAssetRoot>().is_none(),
                "{kind:?} body scene"
            );
            assert!(
                body.get::<Visibility>().is_some(),
                "{kind:?} body Visibility"
            );

            // Mass follows the kind.
            let mass = match app
                .world()
                .entity(car)
                .get::<ColliderMassProperties>()
                .expect("body ColliderMassProperties")
            {
                ColliderMassProperties::MassProperties(props) => props.mass,
                other => panic!("expected MassProperties, got {other:?}"),
            };
            assert!(
                (mass - kind.mass()).abs() < 1e-3,
                "{kind:?} mass {mass} != {}",
                kind.mass()
            );

            // Body half-extents and the collider scale with the kind's dims.
            assert!((spec.size.hw - dims.width * 0.5).abs() < 1e-5);
            assert!((spec.size.hl - dims.length * 0.5).abs() < 1e-5);
            assert!((spec.size.hh / dims.height - expected_hh_ratio).abs() < 1e-5);
            let extents = collider_half_extents(&app, car);
            assert!(
                (extents.x - spec.size.hw).abs() < 1e-4,
                "{kind:?} collider hw"
            );
            assert!(
                (extents.y - spec.size.hh).abs() < 1e-4,
                "{kind:?} collider hh"
            );
            assert!(
                (extents.z - spec.size.hl).abs() < 1e-4,
                "{kind:?} collider hl"
            );

            // Spawn height is the kind's resting height plus the spawn clearance.
            assert!(
                (y - (ground_offset + SPAWN_CLEARANCE)).abs() < 1e-4,
                "{kind:?} spawn height {y} != {}",
                ground_offset + SPAWN_CLEARANCE
            );

            // The kind's visual root sits below the body so the body bottom is
            // on the ground when the wheels rest on it.
            let children: Vec<(Entity, Vec3, bool)> = {
                let world = app.world_mut();
                let mut query = world.query::<(Entity, &Transform, &ChildOf, &Name)>();
                query
                    .iter(world)
                    .filter(|(_, _, parent, _)| parent.0 == car)
                    .map(|(entity, tf, _, name)| {
                        (entity, tf.translation, name.as_str() == "vehicle-visual")
                    })
                    .collect()
            };
            assert_eq!(children.len(), 1, "{kind:?} one visual root child");
            let (visual_root, visual_pos, is_visual) = children[0];
            assert!(is_visual);
            assert!(
                (visual_pos.y + ground_offset).abs() < 1e-4,
                "{kind:?} visual root y {} != -{ground_offset}",
                visual_pos.y
            );
            // The visual has body parts (their count depends on the kind's model;
            // vehicle.rs tests cover `with_wheels = false` drawing no wheels).
            let body_children = {
                let world = app.world_mut();
                let mut query = world.query::<&ChildOf>();
                query
                    .iter(world)
                    .filter(|parent| parent.0 == visual_root)
                    .count()
            };
            assert!(body_children > 0, "{kind:?} has body mesh children");

            // Physics wheels use the kind's wheel layout size and are scaled to it.
            let layout = kind.wheel_layout();
            let wheels = app
                .world()
                .entity(car)
                .get::<CarWheels>()
                .expect("CarWheels")
                .entities;
            for wheel in wheels {
                let entity = app.world().entity(wheel);
                let wheel_data = entity.get::<bevy_garage_car::Wheel>().expect("Wheel");
                assert!((wheel_data.radius - layout.radius).abs() < 1e-5);
                assert!((wheel_data.width - layout.width).abs() < 1e-5);
                let tf = entity.get::<Transform>().expect("wheel Transform");
                let expected_scale =
                    Vec3::new(layout.radius * 2., layout.width, layout.radius * 2.);
                assert!((tf.scale - expected_scale).length() < 1e-4);
            }
        }

        // Larger kinds spawn higher above the ground.
        let sedan_y = spawn_heights
            .iter()
            .find(|(k, _)| *k == VehicleKind::Sedan)
            .unwrap()
            .1;
        let bus_y = spawn_heights
            .iter()
            .find(|(k, _)| *k == VehicleKind::Bus)
            .unwrap()
            .1;
        assert_eq!(sedan_y, 0.47, "Sedan keeps the original spawn height");
        assert!(bus_y > sedan_y);
    }

    #[test]
    fn physical_wheels_line_up_with_visual_wheel_layout() {
        for kind in VehicleKind::ALL {
            let mut app = hijack_app(loaded_car_res());
            let car = hijacked_car(&mut app, kind, 0.7);
            let layout = kind.wheel_layout();
            let spec = vehicle_spec(kind);
            let ground_offset = spec.ground_offset();

            // Visual wheel centres in the car body's local frame: the visual
            // root is at y = -ground_offset and visual wheels sit at y = radius
            // in the ground plane frame.
            let mut visual_centers = Vec::new();
            for z in std::iter::once(layout.front_z).chain(layout.rear_z.iter().copied()) {
                for side in [-1., 1.] {
                    visual_centers.push(Vec3::new(
                        side * layout.half_track,
                        layout.radius - ground_offset,
                        z,
                    ));
                }
            }

            // Physical wheel centres in the body's local frame.
            let car_tf = *app.world().entity(car).get::<Transform>().unwrap();
            let wheels = app
                .world()
                .entity(car)
                .get::<CarWheels>()
                .expect("CarWheels")
                .entities;
            assert_eq!(wheels.len(), 4, "{kind:?} physical wheel count");
            let mut physical_centers = Vec::new();
            for wheel in wheels {
                let tf = *app.world().entity(wheel).get::<Transform>().unwrap();
                let local = car_tf.rotation.inverse() * (tf.translation - car_tf.translation);
                physical_centers.push(local);
                let wheel_data = app
                    .world()
                    .entity(wheel)
                    .get::<bevy_garage_car::Wheel>()
                    .expect("Wheel");
                assert!((wheel_data.radius - layout.radius).abs() < 1e-5);
                assert!((wheel_data.width - layout.width).abs() < 1e-5);
            }

            // Front pair sits exactly on the visual front axle.
            let front: Vec<Vec3> = physical_centers
                .iter()
                .copied()
                .filter(|p| (p.z - layout.front_z).abs() < 1e-4)
                .collect();
            assert_eq!(front.len(), 2, "{kind:?} front axle count");
            for side in [-1., 1.] {
                let expected = Vec3::new(
                    side * layout.half_track,
                    layout.radius - ground_offset,
                    layout.front_z,
                );
                assert!(
                    front.iter().any(|p| p.distance(expected) < 1e-4),
                    "{kind:?} front wheel missing at {expected:?}; got {front:?}"
                );
            }

            // Rear pair: exact visual rear axle for single-axle kinds; midpoint
            // of the two visual rear axles for the 3-axle Truck.
            let expected_rear_z = layout.physical_rear_z();
            let rear: Vec<Vec3> = physical_centers
                .iter()
                .copied()
                .filter(|p| (p.z - expected_rear_z).abs() < 1e-4)
                .collect();
            assert_eq!(rear.len(), 2, "{kind:?} rear axle count");
            for side in [-1., 1.] {
                let expected = Vec3::new(
                    side * layout.half_track,
                    layout.radius - ground_offset,
                    expected_rear_z,
                );
                assert!(
                    rear.iter().any(|p| p.distance(expected) < 1e-4),
                    "{kind:?} rear wheel missing at {expected:?}; got {rear:?}"
                );
            }

            if kind == VehicleKind::Truck {
                assert_eq!(layout.rear_z, &[-1.35, -2.55]);
                assert!((expected_rear_z - (-1.95)).abs() < 1e-5);
                assert_eq!(visual_centers.len(), 6, "Truck visual wheels");
                for center in &visual_centers {
                    assert!(
                        physical_centers
                            .iter()
                            .any(|p| (p.x - center.x).abs() < 1e-4
                                && (p.y - center.y).abs() < 1e-4),
                        "Truck physical wheel column missing for {center:?}"
                    );
                }
            } else {
                assert_eq!(visual_centers.len(), 4, "{kind:?} visual wheels");
                // Every physical centre coincides with its visual wheel centre.
                for center in &visual_centers {
                    assert!(
                        physical_centers.iter().any(|p| p.distance(*center) < 1e-4),
                        "{kind:?} physical/visual wheel mismatch at {center:?}; got {physical_centers:?}"
                    );
                }
            }

            // The body CarSpec carries the same wheel layout.
            let body_spec = app.world().entity(car).get::<CarSpec>().expect("CarSpec");
            assert!((body_spec.wheel_radius - layout.radius).abs() < 1e-5);
            assert!((body_spec.wheel_width - layout.width).abs() < 1e-5);
            for mount in &body_spec.wheel_mount {
                assert!((mount.anchor.x.abs() - layout.half_track).abs() < 1e-5);
                let expected_z = if mount.front {
                    layout.front_z
                } else {
                    expected_rear_z
                };
                assert!((mount.anchor.z - expected_z).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn static_load_ride_height_is_similar_for_default_car_and_bus() {
        use bevy::time::{TimePlugin, TimeUpdateStrategy};
        use bevy_rapier3d::prelude::{
            Friction, NoUserData, RapierPhysicsPlugin, RigidBody, TimestepMode,
        };

        fn settle(spec: CarSpec, mass: f32) -> (f32, f32) {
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
            app.world_mut().spawn((
                Transform::from_xyz(0., -0.5, 0.),
                RigidBody::Fixed,
                Collider::cuboid(20., 0.5, 20.),
                Friction::coefficient(1.0),
            ));
            let wheel_scene = Handle::<WorldAsset>::default();
            let spawn_y = ground_offset + SPAWN_CLEARANCE;
            let car = {
                let mut commands = app.world_mut().commands();
                spawn_car_with_spec(
                    &mut commands,
                    None,
                    &wheel_scene,
                    true,
                    Transform::from_xyz(0., spawn_y, 0.),
                    spec,
                    mass,
                )
            };
            app.world_mut().flush();
            app.finish();
            for _ in 0..240 {
                app.update();
            }
            let y = app
                .world()
                .entity(car)
                .get::<Transform>()
                .expect("car Transform")
                .translation
                .y;
            (ground_offset, y)
        }

        let (default_offset, default_y) = settle(CarSpec::default(), SEDAN_CAR_MASS);
        let bus_spec = vehicle_spec(VehicleKind::Bus);
        let bus_offset = bus_spec.ground_offset();
        let (_, bus_y) = settle(bus_spec, VehicleKind::Bus.mass());
        let default_sag = default_offset - default_y;
        let bus_sag = bus_offset - bus_y;

        // Both settle just below their geometric resting height (millimetres
        // of suspension sag, not sinking or floating away).
        assert!(
            (0.0..0.01).contains(&default_sag),
            "default car sag {default_sag} (offset {default_offset}, y {default_y})"
        );
        assert!(
            (0.0..0.01).contains(&bus_sag),
            "bus sag {bus_sag} (offset {bus_offset}, y {bus_y})"
        );
        // Rapier's AccelerationBased motor makes stiffness/damping per-mass, so
        // the 11x heavier Bus should deflect by about the same amount as the
        // 1600 kg default sedan (mass-scaling the spring would shrink the Bus sag
        // by roughly 11x).
        let ratio = bus_sag / default_sag;
        assert!(
            (0.5..=2.0).contains(&ratio),
            "bus sag {bus_sag} vs default car sag {default_sag} (ratio {ratio})"
        );
    }

    #[test]
    fn hijack_bus_has_heavy_slow_spec_and_proportional_torque() {
        let bus = vehicle_spec(VehicleKind::Bus);
        let sedan = vehicle_spec(VehicleKind::Sedan);
        assert_eq!(bus.max_speed, 25.0);
        assert_eq!(vehicle_spec(VehicleKind::Truck).max_speed, 28.0);
        assert!((sedan.max_speed - 45.0).abs() < 1e-5);
        assert!((bus.wheel_max_torque / VehicleKind::Bus.mass() - TORQUE_PER_KG).abs() < 1e-4);
        assert!((sedan.wheel_max_torque / VehicleKind::Sedan.mass() - TORQUE_PER_KG).abs() < 1e-4);
        assert!(bus.wheel_max_torque > sedan.wheel_max_torque);
    }

    #[test]
    fn hijack_truck_and_bus_steer_less_than_sedan() {
        let sedan = vehicle_spec(VehicleKind::Sedan).wheel_max_angle;
        assert!(vehicle_spec(VehicleKind::Truck).wheel_max_angle < sedan);
        assert!(vehicle_spec(VehicleKind::Bus).wheel_max_angle < sedan);
    }

    #[test]
    fn hijack_turning_radius_under_20m_for_every_kind() {
        for kind in VehicleKind::ALL {
            let wheels = kind.wheel_layout();
            let wheelbase = wheels.front_z - wheels.physical_rear_z();
            let radius = wheelbase / vehicle_spec(kind).wheel_max_angle.tan();
            assert!(radius < 20.0, "{kind:?} turning radius {radius} m");
        }
    }
}
