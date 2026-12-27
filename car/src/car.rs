use crate::joint::build_joint;
use crate::{spawn_wheel_with_props, CarSpec, WheelSpec};
use bevy::prelude::*;
use bevy_rapier3d::prelude::*;

/// 플레이어 기본 차인 세단의 차체 질량(kg). 바퀴 무게는 여기에 더해진다.
pub const SEDAN_CAR_MASS: f32 = 1600.0;
/// 옛 1000 kg 경주차에서 유래한 참조값. 기본 차 질량이 아니라 다른 차종의
/// 질량 비율·관성·바퀴 무게 계산을 안정적으로 유지하기 위해 그대로 둔다.
const REFERENCE_CAR_MASS: f32 = 1000.0;
const REFERENCE_BODY_HW: f32 = 1.0;
const REFERENCE_BODY_HH: f32 = 0.35;
const REFERENCE_BODY_HL: f32 = 2.2;
const REFERENCE_PRINCIPAL_INERTIA: Vec3 = Vec3::new(5000., 5000., 2000.);
const REFERENCE_WHEEL_MASS: f32 = 15.0;
const REFERENCE_WHEEL_INERTIA: f32 = 0.3;
const REFERENCE_WHEEL_RADIUS: f32 = 0.35;
/// 차체의 평상시 감쇠. 정지 유지가 풀리면 이 값으로 돌아간다.
pub(crate) const BODY_DAMPING: Damping = Damping {
    linear_damping: 0.05,
    angular_damping: 0.1,
};
/// 바퀴의 평상시 감쇠. 정지 유지가 풀리면 이 값으로 돌아간다.
pub(crate) const WHEEL_DAMPING: Damping = Damping {
    linear_damping: 0.05,
    angular_damping: 0.05,
};

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct Player;

#[derive(Component, Debug, Reflect)]
#[reflect(Component)]
pub struct Car {
    pub gas: f32,
    pub brake: f32,
    pub steering: f32,
    pub spawn_transform: Transform,
    pub prev_steering: f32,
    pub prev_torque: f32,
    pub prev_dir: f32,
    /// 입력 없이 거의 멈춘 상태가 이어진 시간(s). 정지 유지 판정에 쓴다.
    pub idle_secs: f32,
    /// 정지 유지(차체·바퀴 강한 감쇠)가 걸려 있는지.
    pub holding: bool,
}
impl Default for Car {
    fn default() -> Self {
        Self {
            gas: 0.,
            brake: 0.,
            steering: 0.,
            prev_steering: 0.,
            prev_torque: 0.,
            prev_dir: 0.,
            spawn_transform: Transform::default(),
            idle_secs: 0.,
            holding: false,
        }
    }
}
impl Car {
    pub fn new(spawn_transform: Transform) -> Self {
        Self {
            spawn_transform,
            ..default()
        }
    }
}
#[derive(Component, Debug, Reflect)]
#[reflect(Component)]
pub struct CarWheels {
    pub entities: [Entity; 4],
}
impl CarWheels {
    pub fn new(entities: [Entity; 4]) -> Self {
        Self { entities }
    }
    pub fn despawn(&mut self, cmd: &mut Commands) {
        for e in self.entities.iter() {
            cmd.entity(*e).despawn();
        }
    }
}

pub const STATIC_GROUP: Group = Group::GROUP_1;
pub const CAR_TRAINING_GROUP: Group = Group::GROUP_10;

#[cfg(feature = "graphics")]
pub fn car_start_system(mut config: ResMut<crate::CarRes>, asset_server: Res<AssetServer>) {
    let wheel_scene: Handle<WorldAsset> = asset_server.load("sedan_wheel.glb#Scene0");
    let car_scene: Handle<WorldAsset> = asset_server.load("sedan.glb#Scene0");

    config.wheel_scene = Some(wheel_scene);
    config.car_scene = Some(car_scene);
}

pub fn spawn_car(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] car_scene: &Handle<WorldAsset>,
    #[cfg(feature = "graphics")] wheel_scene: &Handle<WorldAsset>,
    player: bool,
    transform: Transform,
) -> Entity {
    #[cfg(feature = "graphics")]
    let car = spawn_car_with_spec(
        cmd,
        Some(car_scene),
        wheel_scene,
        player,
        transform,
        CarSpec::default(),
        SEDAN_CAR_MASS,
    );
    #[cfg(not(feature = "graphics"))]
    let car = spawn_car_with_spec(cmd, player, transform, CarSpec::default(), SEDAN_CAR_MASS);
    car
}

/// Spawns a drivable physical car from a custom `CarSpec` and body `mass`.
///
/// `car_scene` is optional: with `Some`, the body renders that gltf scene as
/// before; with `None`, it has no `WorldAssetRoot` and only a `Visibility`
/// component, leaving room for an external body visual (e.g. the open world's
/// per-kind vehicle visual). Wheel mass and inertia scale with the body mass
/// and wheel radius so heavy vehicles keep the default car's mass ratio and
/// stay stable in the solver.
pub fn spawn_car_with_spec(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] car_scene: Option<&Handle<WorldAsset>>,
    #[cfg(feature = "graphics")] wheel_scene: &Handle<WorldAsset>,
    player: bool,
    transform: Transform,
    spec: CarSpec,
    mass: f32,
) -> Entity {
    let wheel_spec = WheelSpec::new(spec.wheel_radius, spec.wheel_width);
    let mounts = spec.wheel_mount.clone();
    let wheel_mass_scale = mass / REFERENCE_CAR_MASS;
    let wheel_radius_scale = spec.wheel_radius / REFERENCE_WHEEL_RADIUS;
    let wheel_mass = REFERENCE_WHEEL_MASS * wheel_mass_scale;
    let wheel_inertia = Vec3::ONE
        * (REFERENCE_WHEEL_INERTIA
            * wheel_mass_scale
            * wheel_radius_scale
            * wheel_radius_scale);

    #[cfg(feature = "graphics")]
    let car_id = spawn_car_body_with_spec(cmd, car_scene, Car::new(transform), spec, mass);
    #[cfg(not(feature = "graphics"))]
    let car_id = spawn_car_body_with_spec(cmd, Car::new(transform), spec, mass);

    // The wheel joints keep the default spring values: Rapier's
    // AccelerationBased motor model already scales them by body mass.
    let wheels = CarWheels::new(mounts.map(|mount| {
        let joint = ImpulseJoint::new(car_id, build_joint(mount.anchor, mount.left));
        #[cfg(feature = "graphics")]
        let wheel_id = spawn_wheel_with_props(
            cmd,
            wheel_scene,
            &wheel_spec,
            &mount,
            transform,
            joint,
            wheel_mass,
            wheel_inertia,
        );
        #[cfg(not(feature = "graphics"))]
        let wheel_id = spawn_wheel_with_props(
            cmd,
            &wheel_spec,
            &mount,
            transform,
            joint,
            wheel_mass,
            wheel_inertia,
        );
        wheel_id
    }));
    cmd.entity(car_id).insert(wheels);
    if player {
        cmd.entity(car_id).insert(Player);
    }
    car_id
}

pub fn spawn_car_body(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] car_gl: &Handle<WorldAsset>,
    car: Car,
    spec: CarSpec,
) -> Entity {
    #[cfg(feature = "graphics")]
    let entity = spawn_car_body_with_spec(cmd, Some(car_gl), car, spec, SEDAN_CAR_MASS);
    #[cfg(not(feature = "graphics"))]
    let entity = spawn_car_body_with_spec(cmd, car, spec, SEDAN_CAR_MASS);
    entity
}

/// Principal inertia proportional to body mass and size, normalised against the
/// legacy 1000 kg reference car so non-default vehicle kinds keep their values.
/// X (pitch) scales with height and length, Y (yaw) with width and length,
/// Z (roll) with width and height.
fn body_principal_inertia(spec: &CarSpec, mass: f32) -> Vec3 {
    let mass_scale = mass / REFERENCE_CAR_MASS;
    let size = &spec.size;
    Vec3::new(
        REFERENCE_PRINCIPAL_INERTIA.x
            * mass_scale
            * (size.hh / REFERENCE_BODY_HH)
            * (size.hl / REFERENCE_BODY_HL),
        REFERENCE_PRINCIPAL_INERTIA.y
            * mass_scale
            * (size.hw / REFERENCE_BODY_HW)
            * (size.hl / REFERENCE_BODY_HL),
        REFERENCE_PRINCIPAL_INERTIA.z
            * mass_scale
            * (size.hw / REFERENCE_BODY_HW)
            * (size.hh / REFERENCE_BODY_HH),
    )
}

fn spawn_car_body_with_spec(
    cmd: &mut Commands,
    #[cfg(feature = "graphics")] car_gl: Option<&Handle<WorldAsset>>,
    car: Car,
    spec: CarSpec,
    mass: f32,
) -> Entity {
    let car_border_radius = 0.1;
    let local_center_of_mass = Vec3::new(0., -spec.size.hh, 0.);
    let collider = Collider::round_cuboid(
        spec.size.hw - car_border_radius,
        spec.size.hh - car_border_radius,
        spec.size.hl - car_border_radius,
        car_border_radius,
    );
    let principal_inertia = body_principal_inertia(&spec, mass);
    let transform = car.spawn_transform;
    let mut entity = cmd.spawn((
        Name::new("car"),
        car,
        spec,
        transform,
        (
            collider,
            ColliderMassProperties::MassProperties(MassProperties {
                local_center_of_mass,
                mass,
                principal_inertia,
                ..default()
            }),
            BODY_DAMPING,
            Friction::coefficient(0.5),
            Restitution::coefficient(0.),
            CollisionGroups::new(CAR_TRAINING_GROUP, STATIC_GROUP),
            ActiveEvents::COLLISION_EVENTS,
            ContactForceEventThreshold(0.1),
        ),
        (
            Ccd::enabled(),
            ColliderScale::Absolute(Vec3::ONE),
            ExternalForce::default(),
            ReadMassProperties::default(),
            RigidBody::Dynamic,
            Sleeping::disabled(),
            Velocity::zero(),
            // 화면이 60 Hz 물리보다 빠를 때 단계 사이를 이어 그린다. 없으면 차가 앞뒤로 떨려 보인다.
            TransformInterpolation::default(),
        ),
    ));
    #[cfg(feature = "graphics")]
    match car_gl {
        Some(car_gl) => {
            entity.insert(WorldAssetRoot(car_gl.clone()));
        }
        None => {
            entity.insert(Visibility::Inherited);
        }
    }
    #[cfg(not(feature = "graphics"))]
    {
        entity.insert(Visibility::Inherited);
    }
    entity.id()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    /// 옛 기준차 관성 (5000, 5000, 2000)은 기본 세단에는 더는 적용되지 않는다.
    fn sedan_body_mass_and_inertia_follow_new_dimensions() {
        let spec = CarSpec::default();
        let inertia = body_principal_inertia(&spec, SEDAN_CAR_MASS);
        let expected = Vec3::new(8909.091, 8463.637, 3040.0);
        assert!(
            inertia.distance(expected) < 1e-3,
            "세단 관성 {inertia} != {expected}"
        );
        assert_eq!(spec.ground_offset(), 0.41);
    }

    #[test]
    fn inertia_grows_with_mass_and_size() {
        let small = CarSpec::with_body(0.9, 0.35, 2.3, 0.35, 0.34, 45., 1560.);
        let bus = CarSpec::with_body(1.25, 0.7724, 5.75, 0.5, 0.45, 25., 13200.);
        let small_i = body_principal_inertia(&small, 1300.);
        let bus_i = body_principal_inertia(&bus, 11000.);
        assert!(bus_i.x > small_i.x);
        assert!(bus_i.y > small_i.y);
        assert!(bus_i.z > small_i.z);
        // Doubling mass at the same size doubles every principal inertia.
        let double = body_principal_inertia(&small, 2600.);
        for axis in 0..3 {
            assert!((double[axis] - small_i[axis] * 2.).abs() < 1e-3);
        }
    }
}
