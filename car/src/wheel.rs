use crate::{WheelMount, CAR_TRAINING_GROUP, STATIC_GROUP};
use bevy::prelude::*;
use bevy_rapier3d::prelude::*;
use std::f32::consts::PI;

#[derive(Component, Debug, Reflect)]
#[reflect(Component)]
pub struct WheelSpec {
    pub radius: f32,
    pub width: f32,
}

impl WheelSpec {
    pub fn new(radius: f32, width: f32) -> Self {
        Self { radius, width }
    }
}

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct Wheel {
    pub radius: f32,
    pub width: f32,
    pub front: bool,
    pub left: bool,
    pub border_radius: f32,
}

impl Wheel {
    pub fn new(spec: &WheelSpec, front: bool, left: bool) -> Self {
        Self {
            radius: spec.radius,
            width: spec.width,
            front,
            left,
            border_radius: 0.05,
        }
    }
}

pub fn spawn_wheel(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] wheel_gl: &Handle<WorldAsset>,
    spec: &WheelSpec,
    mount: &WheelMount,
    car_transform: Transform,
    joint: ImpulseJoint,
) -> Entity {
    #[cfg(feature = "graphics")]
    let entity = spawn_wheel_with_props(
        cmd,
        wheel_gl,
        spec,
        mount,
        car_transform,
        joint,
        15.,
        Vec3::ONE * 0.3,
    );
    #[cfg(not(feature = "graphics"))]
    let entity =
        spawn_wheel_with_props(cmd, spec, mount, car_transform, joint, 15., Vec3::ONE * 0.3);
    entity
}

/// Spawns a wheel with an explicit mass and principal inertia (used by cars
/// whose body mass differs from the default 1000 kg).
///
/// The wheel gltf scene is assumed to be unit-sized (1 m diameter, 1 m wide);
/// the entity transform scales it to `2 * radius` diameter and `width`, so the
/// rendered wheel matches the physics wheel for any radius.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_wheel_with_props(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] wheel_gl: &Handle<WorldAsset>,
    spec: &WheelSpec,
    mount: &WheelMount,
    car_transform: Transform,
    joint: ImpulseJoint,
    mass: f32,
    principal_inertia: Vec3,
) -> Entity {
    let wheel = Wheel::new(spec, mount.front, mount.left);
    let diameter = wheel.radius * 2.;

    let translation = car_transform.translation + car_transform.rotation.mul_vec3(mount.anchor);
    let transform = Transform::from_translation(translation)
        .with_rotation(Quat::from_axis_angle(Vec3::Y, PI))
        .with_scale(Vec3::new(diameter, spec.width, diameter));

    let collider = Collider::round_cylinder(
        spec.width / 2. - wheel.border_radius,
        spec.radius - wheel.border_radius,
        wheel.border_radius,
    );

    cmd.spawn((
        Name::new("wheel"),
        wheel,
        joint,
        #[cfg(feature = "graphics")]
        (WorldAssetRoot(wheel_gl.clone()), transform),
        #[cfg(not(feature = "graphics"))]
        transform,
        (
            collider,
            ActiveHooks::MODIFY_SOLVER_CONTACTS,
            ColliderMassProperties::MassProperties(MassProperties {
                local_center_of_mass: Vec3::ZERO,
                mass,
                principal_inertia,
                ..default()
            }),
            CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP),
            Damping {
                linear_damping: 0.05,
                angular_damping: 0.05,
            },
            Friction {
                combine_rule: CoefficientCombineRule::Average,
                coefficient: 5.0,
                ..default()
            },
            // Restitution::coefficient(0.7),
            Restitution::coefficient(0.),
        ),
        (
            Ccd::enabled(),
            ColliderScale::Absolute(Vec3::ONE),
            ExternalForce::default(),
            ExternalImpulse::default(),
            RigidBody::Dynamic,
            Sleeping::disabled(),
            Velocity::zero(),
        ),
    ))
    .id()
}
