// 차 한 대를 도로 위에서 입력별로 굴려 정지 이동과 구동 지표를 재는 물리 시험 하네스
use crate::{aero_system, esp_system, spawn_car_with_spec, Car, CarRes, CarSpec, CarWheels, Wheel};
use bevy::asset::AssetPlugin;
use bevy::prelude::*;
use bevy::time::{TimePlugin, TimeUpdateStrategy};
use bevy::transform::TransformPlugin;
use bevy::world_serialization::WorldAsset;
use bevy_rapier3d::plugin::{NoUserData, RapierPhysicsPlugin, WriteRapierContext};
use bevy_rapier3d::prelude::{
    AllowFastRotation, Collider, Damping, ExternalForce, Friction, RigidBody, TimestepMode, Velocity,
};
use std::time::Duration;

pub const DT: f32 = 1.0 / 60.0;
/// 도로 바닥 마찰(world/src/roads.rs와 같은 값).
pub const ROAD_FRICTION: f32 = 3.0;
/// 지면 반폭(m). 150 s 주행이 가장자리에서 떨어지지 않도록 넓게 잡는다.
pub const GROUND_HALF: f32 = 20000.0;

/// 최고 속도 원인 실험 전용 스위치. 게임은 넣지 않고, 하나만 0으로 바꿔 원인을 가린다.
#[derive(Resource, Debug, Clone, Copy)]
pub struct DriveExperiment {
    pub linear_damping_scale: f32,
    pub wheel_angular_damping_scale: f32,
    pub downforce_scale: f32,
    pub drag_scale: f32,
    pub allow_wheel_fast_rotation: bool,
}

impl Default for DriveExperiment {
    fn default() -> Self {
        Self {
            linear_damping_scale: 1.0,
            wheel_angular_damping_scale: 1.0,
            downforce_scale: 1.0,
            drag_scale: 1.0,
            allow_wheel_fast_rotation: false,
        }
    }
}

/// `aero_system` 뒤에서 실험 항만 되돌린다. 구름저항과 실구동 토크는 그대로 둔다.
fn experiment_aero(
    experiment: Option<Res<DriveExperiment>>,
    mut cars: Query<(&Velocity, &mut ExternalForce), With<Car>>,
) {
    let Some(experiment) = experiment.as_deref() else {
        return;
    };
    for (velocity, mut force) in &mut cars {
        let speed = velocity.linear.length();
        if experiment.downforce_scale != 1.0 {
            force.force.y +=
                velocity.linear.length_squared() * 2.0 * (1.0 - experiment.downforce_scale);
        }
        if speed > 1e-4 && experiment.drag_scale != 1.0 {
            let drag = 0.5 * 1.2 * speed * speed * 0.2 * 1.5;
            force.force += velocity.linear.normalize() * drag * (1.0 - experiment.drag_scale);
        }
    }
}

/// `esp_system` 뒤에서 감쇠 항만 되돌린다. 정지 유지 실험은 이 리소스를 쓰지 않는다.
fn experiment_damping(
    experiment: Option<Res<DriveExperiment>>,
    mut parts: Query<(&mut Damping, Option<&Wheel>)>,
) {
    let Some(experiment) = experiment.as_deref() else {
        return;
    };
    for (mut damping, wheel) in &mut parts {
        if experiment.linear_damping_scale != 1.0 {
            damping.linear_damping *= experiment.linear_damping_scale;
        }
        if wheel.is_some() && experiment.wheel_angular_damping_scale != 1.0 {
            damping.angular_damping *= experiment.wheel_angular_damping_scale;
        }
    }
}

/// 게임 설정(world의 configure_game_rapier)과 같은 솔버 값.
fn configure_game_rapier(mut context: WriteRapierContext) {
    let Ok(mut context) = context.single_mut() else {
        return;
    };
    let params = &mut context.simulation.integration_parameters;
    params.num_solver_iterations = 6;
    params.warmstart_coefficient = 0.0;
    params.contact_softness.natural_frequency = 50.0;
    params.contact_softness.damping_ratio = 50.0;
}

pub struct Rig {
    pub app: App,
    pub car: Entity,
}

impl Rig {
    /// 도로 위에 `spec`/`mass` 차를 open world와 같은 높이로 놓는다.
    pub fn new(spec: CarSpec, mass: f32) -> Self {
        Self::with_ground(spec, mass, GROUND_HALF)
    }

    /// 지면 반폭을 정해서 놓는다. 지면 크기가 결과에 영향을 주므로 비교할 때는 같은 값을 쓴다.
    pub fn with_ground(spec: CarSpec, mass: f32, ground_half: f32) -> Self {
        Self::with_ground_experiment(spec, mass, ground_half, DriveExperiment::default())
    }

    /// 원인 실험용 하네스. `DriveExperiment`의 항을 하나만 바꿔 비교한다.
    pub fn with_ground_experiment(
        spec: CarSpec,
        mass: f32,
        ground_half: f32,
        experiment: DriveExperiment,
    ) -> Self {
        let mut app = App::new();
        app.add_plugins((
            AssetPlugin::default(),
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ));
        app.insert_resource(TimestepMode::Interpolated {
            dt: DT,
            time_scale: 1.0,
            substeps: 20,
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            DT,
        )));
        app.init_asset::<WorldAsset>();
        app.init_resource::<CarRes>();
        app.add_systems(Startup, configure_game_rapier);
        app.insert_resource(experiment);
        app.add_systems(
            Update,
            (
                aero_system,
                experiment_aero,
                esp_system,
                experiment_damping,
            )
                .chain(),
        );
        app.world_mut().spawn((
            Transform::from_xyz(0.0, -0.5, 0.0),
            RigidBody::Fixed,
            Collider::cuboid(ground_half, 0.5, ground_half),
            Friction::coefficient(ROAD_FRICTION),
        ));
        let height = spec.ground_offset() + 0.06;
        let car = {
            let mut commands = app.world_mut().commands();
            spawn_car_with_spec(
                &mut commands,
                None,
                &Handle::<WorldAsset>::default(),
                true,
                Transform::from_xyz(0.0, height, 0.0),
                spec,
                mass,
            )
        };
        app.world_mut().flush();
        if experiment.allow_wheel_fast_rotation {
            let wheels = app
                .world()
                .entity(car)
                .get::<CarWheels>()
                .expect("car has four wheels")
                .entities;
            for wheel in wheels {
                app.world_mut().entity_mut(wheel).insert(AllowFastRotation);
            }
        }
        app.finish();
        Self { app, car }
    }

    pub fn step(&mut self) {
        self.app.update();
    }

    pub fn run(&mut self, seconds: f32) {
        for _ in 0..(seconds / DT).round() as usize {
            self.step();
        }
    }

    pub fn set_input(&mut self, gas: f32, brake: f32, steering: f32) {
        let mut entity = self.app.world_mut().entity_mut(self.car);
        let mut car = entity.get_mut::<Car>().unwrap();
        car.gas = gas;
        car.brake = brake;
        car.steering = steering;
    }

    pub fn set_velocity(&mut self, linear: Vec3) {
        let mut entity = self.app.world_mut().entity_mut(self.car);
        entity.get_mut::<Velocity>().unwrap().linear = linear;
    }

    /// 차체 속도와 네 바퀴의 굴림 각속도를 같은 전방 속도로 맞춘다.
    pub fn set_matching_velocity(&mut self, forward_linear: Vec3) {
        let (spec, forward, right) = {
            let entity = self.app.world().entity(self.car);
            let spec = entity.get::<CarSpec>().expect("car has a spec").clone();
            let transform = entity.get::<Transform>().copied().expect("car transform");
            let forward = (transform.rotation * Vec3::Z).normalize_or_zero();
            let right = (transform.rotation * Vec3::X).normalize_or_zero();
            (spec, forward, right)
        };
        let projection = forward_linear.dot(forward);
        let angular = right * (projection / spec.wheel_radius);
        let mut entity = self.app.world_mut().entity_mut(self.car);
        entity.get_mut::<Velocity>().unwrap().linear = forward_linear;
        let wheels = entity.get::<CarWheels>().expect("car wheels").entities;
        for wheel in wheels {
            self.app
                .world_mut()
                .entity_mut(wheel)
                .get_mut::<Velocity>()
                .unwrap()
                .angular = angular;
        }
    }

    /// 바퀴 관절은 로컬 좌표를 쓰므로, 원점에서 떨어진 시험장 비교를 위해
    /// 차체와 바퀴 엔티티를 함께 평행 이동한다.
    pub fn translate(&mut self, offset: Vec3) {
        let wheels = self
            .app
            .world()
            .entity(self.car)
            .get::<CarWheels>()
            .expect("car wheels")
            .entities;
        self.app
            .world_mut()
            .entity_mut(self.car)
            .get_mut::<Transform>()
            .unwrap()
            .translation += offset;
        for wheel in wheels {
            self.app
                .world_mut()
                .entity_mut(wheel)
                .get_mut::<Transform>()
                .unwrap()
                .translation += offset;
        }
    }

    /// 정지 유지가 걸려 있는지.
    pub fn holding(&self) -> bool {
        self.app
            .world()
            .entity(self.car)
            .get::<Car>()
            .unwrap()
            .holding
    }

    pub fn velocity(&self) -> Velocity {
        *self.app.world().entity(self.car).get::<Velocity>().unwrap()
    }

    pub fn transform(&self) -> Transform {
        *self
            .app
            .world()
            .entity(self.car)
            .get::<Transform>()
            .unwrap()
    }

    /// 수평 속도(m/s). 서스펜션의 수직 떨림은 제외한다.
    pub fn speed(&self) -> f32 {
        let v = self.velocity().linear;
        Vec2::new(v.x, v.z).length()
    }

    /// 차 전방 방향 속도(m/s). 음수면 후진이다.
    pub fn forward_speed(&self) -> f32 {
        let v = self.velocity().linear;
        let f = self.forward_xz();
        v.x * f.x + v.z * f.y
    }

    pub fn pos_xz(&self) -> Vec2 {
        let t = self.transform().translation;
        Vec2::new(t.x, t.z)
    }

    /// 차 전방(로컬 +Z)을 XZ 평면에 투영한 방향.
    pub fn forward_xz(&self) -> Vec2 {
        let f = self.transform().rotation * Vec3::Z;
        Vec2::new(f.x, f.z).normalize()
    }
}

/// 한 차종의 구동 지표. 각도는 도, 거리는 m, 속도는 m/s, 시간은 s.
#[derive(Debug, Clone, Copy, Default)]
pub struct DriveMetrics {
    /// 가스 전개 후 0→20 m/s 도달 시간.
    pub accel_0_20: f32,
    /// 가스 전개 후 0→100 km/h(27.78 m/s) 도달 시간.
    pub accel_0_100_kmh: f32,
    /// 가스 150 s 후 마지막 10 s 최고 수평 속도.
    pub top_speed: f32,
    /// 20 m/s에서 브레이크를 밟은 뒤 전진 속도가 0 이하가 될 때까지 거리.
    pub brake_20: f32,
    /// 100 km/h에서 브레이크를 밟은 뒤 전진 속도가 0 이하가 될 때까지 거리.
    pub brake_100_kmh: f32,
    /// 5 m/s 정속에서 최대 조향 시 회전 반경.
    pub turn_radius: f32,
    /// 10 m/s에서 입력을 뗀 뒤 5 s 동안 전방이 돈 각(+는 차 로컬 +X쪽).
    pub release_yaw_deg: f32,
    /// 같은 5 s 동안 횡이동(+는 차 로컬 +X쪽).
    pub release_lateral: f32,
}

impl DriveMetrics {
    pub fn summary(&self) -> String {
        format!(
            "accel_0_20={:.4} accel_0_100_kmh={:.4} top={:.3} brake_20={:.3} brake_100_kmh={:.3} radius={:.3} yaw_deg={:.4} lateral={:.4}",
            self.accel_0_20,
            self.accel_0_100_kmh,
            self.top_speed,
            self.brake_20,
            self.brake_100_kmh,
            self.turn_radius,
            self.release_yaw_deg,
            self.release_lateral
        )
    }
}

/// 여러 시작 조건의 결과를 항목별 중앙값으로 묶는다.
pub fn median_metrics(runs: &[DriveMetrics]) -> DriveMetrics {
    fn median(mut v: Vec<f32>) -> f32 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }
    let col = |f: fn(&DriveMetrics) -> f32| median(runs.iter().map(f).collect());
    DriveMetrics {
        accel_0_20: col(|m| m.accel_0_20),
        accel_0_100_kmh: col(|m| m.accel_0_100_kmh),
        top_speed: col(|m| m.top_speed),
        brake_20: col(|m| m.brake_20),
        brake_100_kmh: col(|m| m.brake_100_kmh),
        turn_radius: col(|m| m.turn_radius),
        release_yaw_deg: col(|m| m.release_yaw_deg),
        release_lateral: col(|m| m.release_lateral),
    }
}

/// 입력 없는 정지 시험 결과.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdleDrift {
    /// 측정 구간 시작부터 끝까지 순이동(m).
    pub displacement: f32,
    /// 1 s 창 안 수평 속도 크기의 평균들 중 최대(m/s).
    pub max_avg_speed_1s: f32,
    /// 측정 구간 동안 전방 방향이 시작 방향에서 벗어난 최대 각(도).
    pub max_yaw_deg: f32,
    /// 측정 구간 동안 3D 속도 크기 최대(m/s). 속도계가 보여 주는 값과 같은 기준이다.
    pub max_speed_3d: f32,
}

pub(crate) fn signed_angle(from: Vec2, to: Vec2) -> f32 {
    // 전방 벡터의 (x, z) 각도 차. Z에서 X 방향으로 도는 쪽이 양수.
    to.x.atan2(to.y) - from.x.atan2(from.y)
}

pub(crate) fn wrap_angle(a: f32) -> f32 {
    let two_pi = std::f32::consts::TAU;
    (a + std::f32::consts::PI).rem_euclid(two_pi) - std::f32::consts::PI
}

fn accel_and_top(rig: &mut Rig, settle_s: f32) -> (f32, f32, f32) {
    rig.run(settle_s);
    rig.set_input(1.0, 0.0, 0.0);
    let mut t20 = None;
    let target_100_kmh = 100.0 * 1000.0 / 3600.0;
    let mut t100_kmh = None;
    let mut top = 0.0f32;
    for i in 0..(150.0 / DT) as usize {
        rig.step();
        let t = (i + 1) as f32 * DT;
        let v = rig.speed();
        if t20.is_none() && v >= 20.0 {
            t20 = Some(t);
        }
        if t100_kmh.is_none() && v >= target_100_kmh {
            t100_kmh = Some(t);
        }
        if t >= 140.0 {
            top = top.max(v);
        }
    }
    (
        t20.unwrap_or(f32::INFINITY),
        t100_kmh.unwrap_or(f32::INFINITY),
        top,
    )
}

/// 정지 상태에서 목표 속도까지 최대 60초만 가속한다. 불안정한 시험 차가
/// 목표에 못 미치면 측정을 무한히 붙잡지 않도록 함께 쓴다.
fn accelerate_from_rest(rig: &mut Rig, settle_s: f32, target_speed: f32) -> bool {
    rig.run(settle_s);
    rig.set_input(1.0, 0.0, 0.0);
    let mut elapsed = 0.0;
    while rig.speed() < target_speed {
        rig.step();
        elapsed += DT;
        if elapsed >= 60.0 {
            return false;
        }
    }
    true
}

fn brake_distance_from(rig: &mut Rig, settle_s: f32, from_speed: f32) -> f32 {
    if !accelerate_from_rest(rig, settle_s, from_speed) {
        return f32::INFINITY;
    }
    rig.set_input(0.0, 1.0, 0.0);
    let mut dist = 0.0f32;
    let mut last = rig.pos_xz();
    for _ in 0..(60.0 / DT) as usize {
        rig.step();
        let p = rig.pos_xz();
        dist += (p - last).length();
        last = p;
        // 정지 뒤에는 브레이크가 후진 페달이 되므로, 전진 속도가 처음 0 이하인 순간에 끝낸다.
        if rig.forward_speed() <= 0.0 {
            break;
        }
    }
    dist
}

fn brake_distance(rig: &mut Rig, settle_s: f32) -> f32 {
    brake_distance_from(rig, settle_s, 20.0)
}

fn turn_radius(rig: &mut Rig, settle_s: f32) -> f32 {
    rig.run(settle_s);
    let hold = 8.0 / DT;
    let window = 2.0 / DT;
    let (mut yaw, mut speed_sum) = (0.0f32, 0.0f32);
    for i in 0..hold as usize {
        let gas = ((5.0 - rig.speed()) * 0.5).clamp(0.0, 1.0);
        rig.set_input(gas, 0.0, 1.0);
        let before = rig.forward_xz();
        rig.step();
        if (i as f32) >= hold - window {
            yaw += wrap_angle(signed_angle(before, rig.forward_xz()));
            speed_sum += rig.speed();
        }
    }
    let yaw_rate = (yaw / 2.0).abs();
    let mean_speed = speed_sum / window;
    mean_speed / yaw_rate
}

fn release_drift(rig: &mut Rig, settle_s: f32) -> (f32, f32) {
    if !accelerate_from_rest(rig, settle_s, 10.0) {
        return (0.0, 0.0);
    }
    rig.set_input(0.0, 0.0, 0.0);
    let f0 = rig.forward_xz();
    let right0 = {
        let r = rig.transform().rotation * Vec3::X;
        Vec2::new(r.x, r.z)
    };
    let p0 = rig.pos_xz();
    rig.run(5.0);
    let yaw = signed_angle(f0, rig.forward_xz()).to_degrees();
    let lateral = (rig.pos_xz() - p0).dot(right0);
    (yaw, lateral)
}

/// 착지 뒤 `settle_s` 초 기다린 다음 가스를 밟아 0→20 m/s에 걸리는 시간(s).
pub fn accel_0_20(spec: CarSpec, mass: f32, settle_s: f32) -> f32 {
    let mut rig = Rig::new(spec, mass);
    rig.run(settle_s);
    rig.set_input(1.0, 0.0, 0.0);
    let mut t = 0.0f32;
    let mut prev = rig.speed();
    while t < 60.0 {
        rig.step();
        t += DT;
        let v = rig.speed();
        if v >= 20.0 {
            // 프레임 사이를 선형 보간해서 1/60 s 눈금에 묶이지 않게 한다.
            return t - DT + DT * (20.0 - prev) / (v - prev).max(1e-6);
        }
        prev = v;
    }
    f32::INFINITY
}

/// 0→100 km/h 도달 시간(s). 착지 뒤 `settle_s` 초를 기다린다.
pub fn accel_0_100_kmh(spec: CarSpec, mass: f32, settle_s: f32) -> f32 {
    accel_and_top(&mut Rig::new(spec, mass), settle_s).1
}

/// 한 차종의 구동 지표 전체를 잰다. 착지 뒤 `settle_s` 초를 기다린 뒤 각 시험을 시작한다.
pub fn measure(make_spec: impl Fn() -> CarSpec, mass: f32, settle_s: f32) -> DriveMetrics {
    let (accel, accel_100, top) = accel_and_top(&mut Rig::new(make_spec(), mass), settle_s);
    let brake = brake_distance(&mut Rig::new(make_spec(), mass), settle_s);
    let brake_100_kmh =
        brake_distance_from(&mut Rig::new(make_spec(), mass), settle_s, 100. * 1000. / 3600.);
    let radius = turn_radius(&mut Rig::new(make_spec(), mass), settle_s);
    let (yaw, lateral) = release_drift(&mut Rig::new(make_spec(), mass), settle_s);
    DriveMetrics {
        accel_0_20: accel,
        accel_0_100_kmh: accel_100,
        top_speed: top,
        brake_20: brake,
        brake_100_kmh,
        turn_radius: radius,
        release_yaw_deg: yaw,
        release_lateral: lateral,
    }
}

/// 입력 없이 `settle_s` 초 착지시킨 뒤 60 s 정지 이동을 잰다.
/// 1 s 평균은 창 안 수평 속도 크기의 평균으로 잡는다(떨림이 상쇄되지 않게 보수적으로).
pub fn idle_drift(spec: CarSpec, mass: f32, settle_s: f32) -> IdleDrift {
    let mut rig = Rig::new(spec, mass);
    rig.run(settle_s);
    let start = rig.pos_xz();
    let start_forward = rig.forward_xz();
    let steps_per_s = (1.0 / DT).round() as usize;
    let mut max_avg = 0.0f32;
    let mut max_yaw = 0.0f32;
    let mut max_speed_3d = 0.0f32;
    for _ in 0..60 {
        let mut sum = 0.0f32;
        for _ in 0..steps_per_s {
            rig.step();
            sum += rig.speed();
            max_yaw = max_yaw.max(signed_angle(start_forward, rig.forward_xz()).abs());
            max_speed_3d = max_speed_3d.max(rig.velocity().linear.length());
        }
        max_avg = max_avg.max(sum / steps_per_s as f32);
    }
    IdleDrift {
        displacement: (rig.pos_xz() - start).length(),
        max_avg_speed_1s: max_avg,
        max_yaw_deg: max_yaw.to_degrees(),
        max_speed_3d,
    }
}

/// 조향 반응을 잴 목표 속도(m/s).
pub const STEERING_SPEEDS: [f32; 4] = [5.0, 14.0, 28.0, 42.0];

/// 한 속도에서의 조향 반응. 각도는 도, 속도는 m/s, 가속도는 m/s^2.
#[derive(Debug, Clone, Copy, Default)]
pub struct SteeringMetrics {
    /// 조향 1.0을 준 뒤 마지막 1 s 동안의 평균 yaw rate(도/s).
    pub yaw_rate_deg_s: f32,
    /// 마지막 1 s 평균 속도 × yaw rate(m/s^2).
    pub lateral_accel: f32,
    /// 조향 2 s 동안 진행 방향과 차체 전방 방향이 벌어진 최대 옆미끄럼 각(도).
    pub max_slip_deg: f32,
    /// 조향 2 s 동안 차체가 지면 수직에서 기울어진 최대 각(도).
    pub max_tilt_deg: f32,
    /// 조향 시작 뒤 0.3 s 동안 돈 yaw(도).
    pub yaw_0_3s_deg: f32,
    /// 마지막 1 s 동안의 실제 평균 수평 속도(m/s).
    pub avg_speed: f32,
}

impl SteeringMetrics {
    pub fn summary(&self) -> String {
        format!(
            "avg_speed={:.3} yaw_rate_deg_s={:.3} lat_accel={:.3} max_slip_deg={:.3} max_tilt_deg={:.3} yaw_0_3s_deg={:.3}",
            self.avg_speed,
            self.yaw_rate_deg_s,
            self.lateral_accel,
            self.max_slip_deg,
            self.max_tilt_deg,
            self.yaw_0_3s_deg
        )
    }
}

fn body_tilt_deg(rotation: Quat) -> f32 {
    let up = rotation * Vec3::Y;
    up.y.clamp(-1.0, 1.0).acos().to_degrees()
}

/// 착지 뒤 `settle_s` 초 기다리고 `target_speed`까지 가속한 다음, 가스로 속도를 유지하며
/// 조향 1.0을 2 s 준다. 마지막 1 s의 평균 yaw rate·횡가속·평균 속도, 조향 2 s 동안의
/// 최대 옆미끄럼 각·최대 기울기, 조향 시작 뒤 0.3 s 동안 돈 yaw를 잰다.
pub fn steering_by_speed(
    spec: CarSpec,
    mass: f32,
    settle_s: f32,
    target_speed: f32,
) -> SteeringMetrics {
    let mut rig = Rig::new(spec, mass);
    rig.run(settle_s);

    rig.set_input(1.0, 0.0, 0.0);
    for _ in 0..(120.0 / DT) as usize {
        if rig.speed() >= target_speed {
            break;
        }
        rig.step();
    }

    let steer_steps = (2.0 / DT).round() as usize;
    let early_steps = (0.3 / DT).round() as usize;
    let window_steps = (1.0 / DT).round() as usize;
    let window_start = steer_steps - window_steps;
    let window_s = window_steps as f32 * DT;
    let (mut yaw_window, mut yaw_early, mut speed_window) = (0.0f32, 0.0f32, 0.0f32);
    let (mut max_slip, mut max_tilt) = (0.0f32, 0.0f32);
    for i in 0..steer_steps {
        // turn_radius와 같은 비례 제어로 가스만 써서 목표 속도를 유지한다.
        let gas = ((target_speed - rig.speed()) * 0.5).clamp(0.0, 1.0);
        rig.set_input(gas, 0.0, 1.0);
        let before = rig.forward_xz();
        rig.step();
        let after = rig.forward_xz();
        let dyaw = wrap_angle(signed_angle(before, after));
        if i < early_steps {
            yaw_early += dyaw;
        }
        let speed = rig.speed();
        if i >= window_start {
            yaw_window += dyaw;
            speed_window += speed;
        }
        if speed > 0.1 {
            let v = rig.velocity().linear;
            let vdir = Vec2::new(v.x, v.z).normalize();
            let slip = wrap_angle(signed_angle(after, vdir)).abs().to_degrees();
            max_slip = max_slip.max(slip);
        }
        max_tilt = max_tilt.max(body_tilt_deg(rig.transform().rotation));
    }
    let yaw_rate_rad_s = yaw_window.abs() / window_s;
    let avg_speed = speed_window / window_steps as f32;
    SteeringMetrics {
        yaw_rate_deg_s: yaw_rate_rad_s.to_degrees(),
        lateral_accel: avg_speed * yaw_rate_rad_s,
        max_slip_deg: max_slip,
        max_tilt_deg: max_tilt,
        yaw_0_3s_deg: yaw_early.abs().to_degrees(),
        avg_speed,
    }
}
