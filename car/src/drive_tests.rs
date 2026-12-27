// 기본 세단 정지 이동 회귀 테스트와 구동 지표 측정 출력
use crate::drive_harness::{
    idle_drift, measure, steering_by_speed, DriveExperiment, Rig, STEERING_SPEEDS,
};
use crate::CarSpec;
use crate::{coasting_rolling_force, Car};
use bevy::prelude::*;
use bevy_rapier3d::prelude::{ActiveEvents, Collider, ColliderMassProperties, RigidBody, Velocity};

const SEDAN_MASS: f32 = crate::SEDAN_CAR_MASS;
/// 착지 후 안정화 시간(s). 경주차는 0.5 s 안에 착지하고, 정지 유지가 1 s 판정과 0.5 s 램프로 걸리는 시간을 더 둔다.
const SETTLE_S: f32 = 3.0;

#[test]
fn parked_sedan_stays_put_for_60s_without_input() {
    let drift = idle_drift(CarSpec::default(), SEDAN_MASS, SETTLE_S);
    assert!(
        drift.displacement <= 0.05,
        "입력 없이 60 s 순이동 {:.4} m",
        drift.displacement
    );
    assert!(
        drift.max_yaw_deg <= 0.5,
        "60 s 동안 최대 yaw 변화 {:.3}도",
        drift.max_yaw_deg
    );
    assert!(
        drift.max_speed_3d < 0.05,
        "속도계(3D) 최대 {:.4} m/s",
        drift.max_speed_3d
    );
}

#[test]
fn pressing_gas_on_held_car_releases_hold_at_once() {
    let mut rig = Rig::new(CarSpec::default(), SEDAN_MASS);
    rig.run(SETTLE_S);
    assert!(rig.holding(), "정지 유지가 걸리지 않았다");
    rig.set_input(1.0, 0.0, 0.0);
    rig.step();
    assert!(
        !rig.holding(),
        "가스를 밟았는데 한 프레임 안에 풀리지 않았다"
    );
}

#[test]
fn heavy_body_hitting_held_car_releases_hold_and_moves_it() {
    let mut rig = Rig::new(CarSpec::default(), SEDAN_MASS);
    rig.run(SETTLE_S);
    assert!(rig.holding(), "정지 유지가 걸리지 않았다");
    rig.app.world_mut().spawn((
        Transform::from_xyz(-6.0, 0.5, 0.0),
        RigidBody::Dynamic,
        Collider::ball(0.5),
        ColliderMassProperties::Mass(800.0),
        ActiveEvents::COLLISION_EVENTS,
        Velocity {
            linear: Vec3::X * 5.0,
            angular: Vec3::ZERO,
        },
    ));
    let mut released = false;
    for _ in 0..(3.0 / crate::drive_harness::DT) as usize {
        rig.step();
        if !rig.holding() {
            released = true;
            break;
        }
    }
    assert!(released, "부딪혔는데 정지 유지가 풀리지 않았다");
    let start = rig.pos_xz();
    rig.run(1.0);
    let moved = (rig.pos_xz() - start).length();
    assert!(
        moved > 0.05,
        "풀린 뒤에도 차가 움직이지 않았다 ({moved:.4} m)"
    );
}

#[test]
fn pedal_pressed_gives_exactly_zero_rolling_force() {
    let linear = Vec3::new(0.3, 0.0, 12.0);
    let pressed = [
        Car {
            gas: 1.0,
            ..Car::default()
        },
        Car {
            gas: 0.2,
            ..Car::default()
        },
        Car {
            brake: 1.0,
            ..Car::default()
        },
        Car {
            brake: 0.3,
            ..Car::default()
        },
    ];
    for car in &pressed {
        assert_eq!(
            coasting_rolling_force(car, linear, 1000.0),
            Vec3::ZERO,
            "{car:?}"
        );
    }
}

#[test]
fn coasting_car_gets_rolling_force_opposing_its_velocity() {
    let linear = Vec3::new(0.0, 0.0, 10.0);
    let car = Car::default();
    let force = coasting_rolling_force(&car, linear, 1000.0);
    assert!(force.z < 0.0 && force.x == 0.0, "힘 {force:?}");
    // Crr(0.015) × 무게(1000 kg × 9.81) = 147.15 N
    assert!(
        (force.length() - 147.15).abs() < 0.01,
        "크기 {}",
        force.length()
    );
}

#[test]
fn sedan_pushed_at_2mps_keeps_rolling_for_5s() {
    let mut rig = Rig::new(CarSpec::default(), SEDAN_MASS);
    rig.run(1.0);
    rig.set_velocity(Vec3::Z * 2.0);
    let start = rig.pos_xz();
    rig.run(5.0);
    let moved = (rig.pos_xz() - start).length();
    assert!(moved > 3.0, "2 m/s로 밀었지만 5 s 동안 {moved:.3} m만 이동");
}

#[test]
#[ignore = "구동 지표 중앙값 측정 출력용(착지 뒤 시작 시점 5회). --ignored --nocapture로 실행"]
fn print_sedan_drive_metrics() {
    // 최고 속도 시험이 150 s 시뮬레이션인 관계로 3개 시작 조건의 중앙값을 쓴다.
    let settles = [2.0f32, 3.0, 4.0];
    let runs: Vec<_> = settles
        .iter()
        .map(|&s| measure(CarSpec::default, SEDAN_MASS, s))
        .collect();
    for (i, m) in runs.iter().enumerate() {
        eprintln!("RUN sedan {} {}", i, m.summary());
    }
    eprintln!(
        "MEDIAN sedan {}",
        crate::drive_harness::median_metrics(&runs).summary()
    );
}

#[test]
#[ignore = "가속 시간 중앙값 측정 출력용(시작 조건 5회)"]
fn print_sedan_accel_medians() {
    let settles = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0];
    let mut times: Vec<f32> = settles
        .iter()
        .map(|&settle| crate::drive_harness::accel_0_20(CarSpec::default(), SEDAN_MASS, settle))
        .collect();
    eprintln!("ACCEL_RUNS {times:?}");
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!("ACCEL_MEDIAN {:.4}", times[times.len() / 2]);
}

#[test]
#[ignore = "0→100 km/h 시간 중앙값 측정 출력용. --ignored --nocapture로 실행"]
fn print_sedan_accel_0_100_kmh_median() {
    let settles = [1.0f32, 2.0, 3.0];
    let mut times: Vec<f32> = settles
        .iter()
        .map(
            |&settle| crate::drive_harness::accel_0_100_kmh(CarSpec::default(), SEDAN_MASS, settle),
        )
        .collect();
    eprintln!("ACCEL_0_100_RUNS {times:?}");
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!("ACCEL_0_100_MEDIAN {:.4}", times[times.len() / 2]);
}

/// 바꾸기 전 경주차 값으로 옛 성능을 다시 잰다. 기본값이 아니라 명시적 옛 spec을 쓴다.
#[test]
#[ignore = "옛 경주차 기준 지표 비교 출력용. --ignored --nocapture로 실행"]
fn print_legacy_race_drive_metrics() {
    let metrics = measure(
        || CarSpec::with_body(1.0, 0.35, 2.2, 0.35, 0.34, 300. * 1000. / 3600., 1200.),
        1000.0,
        SETTLE_S,
    );
    eprintln!("LEGACY_RACE {}", metrics.summary());
}

/// 새 목표 중 측정이 안정적인 0→100 km/h와 엔진 제한 설정을 잠근다.
#[test]
fn sedan_acceleration_and_speed_limit_meet_targets() {
    let spec = CarSpec::default();
    let target_100 = 100. * 1000. / 3600.;
    assert!(
        spec.max_speed >= 215. * 1000. / 3600.
            && spec.max_speed <= 225. * 1000. / 3600.,
        "max_speed {:.3} m/s는 220 km/h ±5 km/h여야 한다",
        spec.max_speed
    );
    let accel = crate::drive_harness::accel_0_100_kmh(spec, SEDAN_MASS, SETTLE_S);
    assert!(
        (7.0..=9.0).contains(&accel),
        "0→{:.1} m/s 시간 {accel:.3} s는 8 s ±1 s여야 한다",
        target_100
    );
}

/// 한 실험 스위치만 바꿔 150 s 풀가스 주행을 잰다. 각 시험은 1분 안에 끝낸다.
#[test]
#[ignore = "최고 속도 원인 실험 전체 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_baseline() {
    experiment_top_speed("BASELINE", DriveExperiment::default());
}

#[test]
#[ignore = "차체·바퀴 선형 감쇠 0 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_linear_damping() {
    experiment_top_speed(
        "NO_LINEAR_DAMPING",
        DriveExperiment {
            linear_damping_scale: 0.,
            ..default()
        },
    );
}

#[test]
#[ignore = "바퀴 회전 감쇠 0 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_wheel_angular_damping() {
    experiment_top_speed(
        "NO_WHEEL_ANGULAR_DAMPING",
        DriveExperiment {
            wheel_angular_damping_scale: 0.,
            ..default()
        },
    );
}

#[test]
#[ignore = "하향력 0 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_downforce() {
    experiment_top_speed(
        "NO_DOWNFORCE",
        DriveExperiment {
            downforce_scale: 0.,
            ..default()
        },
    );
}

#[test]
#[ignore = "공기저항 0 대조 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_drag() {
    experiment_top_speed(
        "NO_DRAG",
        DriveExperiment {
            drag_scale: 0.,
            ..default()
        },
    );
}

#[test]
#[ignore = "슬립 토크 감쇠 0 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_slip_damping() {
    experiment_top_speed(
        "NO_SLIP_DAMPING",
        DriveExperiment {
            front_slip: 1.0e9,
            rear_slip: 1.0e9,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 한계 10 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_rear_slip_10() {
    experiment_top_speed(
        "REAR_SLIP_10",
        DriveExperiment {
            rear_slip: 10.,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 한계 12 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_rear_slip_12() {
    experiment_top_speed(
        "REAR_SLIP_12",
        DriveExperiment {
            rear_slip: 12.,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 한계 15 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_rear_slip_15() {
    experiment_top_speed(
        "REAR_SLIP_15",
        DriveExperiment {
            rear_slip: 15.,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 한계 20 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_rear_slip_20() {
    experiment_top_speed(
        "REAR_SLIP_20",
        DriveExperiment {
            rear_slip: 20.,
            ..default()
        },
    );
}

#[test]
#[ignore = "앞바퀴 슬립 감쇠만 끔. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_front_slip_damping() {
    experiment_top_speed(
        "NO_FRONT_SLIP",
        DriveExperiment {
            front_slip: 1.0e9,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 감쇠만 끔. --ignored --nocapture로 실행"]
fn top_speed_experiment_no_rear_slip_damping() {
    experiment_top_speed(
        "NO_REAR_SLIP",
        DriveExperiment {
            rear_slip: 1.0e9,
            ..default()
        },
    );
}

#[test]
#[ignore = "Rapier 회전 상한 해제 실험 출력용. --ignored --nocapture로 실행"]
fn top_speed_experiment_fast_rotation() {
    experiment_top_speed(
        "FAST_ROTATION",
        DriveExperiment {
            allow_wheel_fast_rotation: true,
            ..default()
        },
    );
}

#[test]
#[ignore = "뒷바퀴 슬립 20과 212 km/h 제한 조합. --ignored --nocapture로 실행"]
fn top_speed_experiment_rear_slip_20_speed_limit_212() {
    experiment_top_speed_spec(
        CarSpec::with_body(0.95, 0.35, 2.45, 0.345, 0.26, 212. * 1000. / 3600., 680.),
        "REAR20_LIMIT212",
        DriveExperiment {
            rear_slip: 20.,
            ..default()
        },
    );
}

fn experiment_top_speed(name: &'static str, experiment: DriveExperiment) {
    experiment_top_speed_spec(CarSpec::default(), name, experiment);
}

fn experiment_top_speed_spec(spec: CarSpec, name: &'static str, experiment: DriveExperiment) {
    let mut rig = Rig::with_ground_experiment(
        spec,
        SEDAN_MASS,
        crate::drive_harness::GROUND_HALF,
        experiment,
    );
    rig.run(SETTLE_S);
    rig.set_input(1.0, 0.0, 0.0);
    let mut forward = 0.0;
    for checkpoint in [30., 60., 90., 120., 150.] {
        rig.run(30.0);
        forward = rig.forward_speed();
        let transform = rig.transform();
        let yaw = transform.rotation.to_euler(EulerRot::YXZ).0.to_degrees();
        let tilt = (transform.rotation * Vec3::Y)
            .angle_between(Vec3::Y)
            .to_degrees();
        eprintln!(
            "{name} t={checkpoint:.0}s speed={:.3} forward={forward:.3} yaw={yaw:.2} tilt={tilt:.2}",
            rig.speed()
        );
    }
    let mut wheels: Vec<(bool, bool, f32, f32)> = rig
        .app
        .world_mut()
        .query::<(&crate::Wheel, &Velocity)>()
        .iter(rig.app.world())
        .map(|(wheel, velocity)| {
            (
                wheel.front,
                wheel.left,
                velocity.angular.x,
                velocity.angular.x * wheel.radius,
            )
        })
        .collect();
    wheels.sort_by_key(|a| (a.0, a.1));
    for (front, left, angular, surface) in wheels {
        eprintln!(
            "{name} wheel front={front} left={left} angular_x={angular:.3} surface={surface:.3} forward_minus_surface={:.3}",
            forward - surface
        );
    }
}

#[test]
#[ignore = "속도별 조향 반응 측정 출력용. --ignored --nocapture로 실행"]
fn print_steering_by_speed() {
    eprintln!(
        "STEER  target  avg_speed  yaw_rate_deg_s  lat_accel  max_slip_deg  max_tilt_deg  yaw_0_3s_deg"
    );
    for &target in &STEERING_SPEEDS {
        let m = steering_by_speed(CarSpec::default(), SEDAN_MASS, SETTLE_S, target);
        eprintln!(
            "STEER  {:6.1}  {:9.3}  {:14.3}  {:9.3}  {:12.3}  {:12.3}  {:12.3}",
            target,
            m.avg_speed,
            m.yaw_rate_deg_s,
            m.lateral_accel,
            m.max_slip_deg,
            m.max_tilt_deg,
            m.yaw_0_3s_deg
        );
    }
}

/// 옛 경주차 spec의 같은 속도 조향 반응을 비교 출력한다.
#[test]
#[ignore = "옛 경주차 속도별 조향 반응 비교 출력용. --ignored --nocapture로 실행"]
fn print_legacy_steering_by_speed() {
    let legacy = || {
        CarSpec::with_body(1.0, 0.35, 2.2, 0.35, 0.34, 300. * 1000. / 3600., 1200.)
    };
    eprintln!(
        "LEGACY_STEER  target  avg_speed  yaw_rate_deg_s  lat_accel  max_slip_deg  max_tilt_deg  yaw_0_3s_deg"
    );
    for &target in &STEERING_SPEEDS {
        let m = steering_by_speed(legacy(), 1000.0, SETTLE_S, target);
        eprintln!(
            "LEGACY_STEER  {:6.1}  {:9.3}  {:14.3}  {:9.3}  {:12.3}  {:12.3}  {:12.3}",
            target,
            m.avg_speed,
            m.yaw_rate_deg_s,
            m.lateral_accel,
            m.max_slip_deg,
            m.max_tilt_deg,
            m.yaw_0_3s_deg
        );
    }
}

/// 100·150·200 km/h에서 2초 끝 조향의 기울기와 속도 유지를 출력한다.
#[test]
#[ignore = "고속 끝 조향 안정성 진단 출력용. --ignored --nocapture로 실행"]
fn print_full_steering_stability_by_kmh() {
    let targets = [100.0f32, 150., 200.];
    for target_kmh in targets {
        let target = target_kmh * 1000. / 3600.;
        let mut rig = Rig::new(CarSpec::default(), SEDAN_MASS);
        rig.run(SETTLE_S);
        rig.set_velocity(Vec3::Z * target);
        let mut max_tilt = 0.0f32;
        let mut max_slip = 0.0f32;
        let mut yaw = 0.0f32;
        for _ in 0..(2.0 / crate::drive_harness::DT) as usize {
            let gas = ((target - rig.speed()) * 0.5).clamp(0.0, 1.0);
            let before = rig.forward_xz();
            rig.set_input(gas, 0.0, 1.0);
            rig.step();
            yaw += crate::drive_harness::wrap_angle(
                crate::drive_harness::signed_angle(rig.forward_xz(), before).abs(),
            );
            let rotation = rig.transform().rotation;
            max_tilt = max_tilt
                .max((rotation * Vec3::Y).angle_between(Vec3::Y).to_degrees());
            let velocity = rig.velocity().linear;
            if rig.speed() > 0.1 {
                let travel = Vec2::new(velocity.x, velocity.z).normalize();
                let body = rig.forward_xz();
                max_slip = max_slip.max(
                    crate::drive_harness::wrap_angle(
                        travel.x.atan2(travel.y) - body.x.atan2(body.y),
                    )
                    .abs()
                    .to_degrees(),
                );
            }
        }
        eprintln!(
            "FULL_STEER target_kmh={target_kmh} start={target:.3} final={:.3} max_tilt_deg={max_tilt:.3} max_slip_deg={max_slip:.3} yaw_mag_deg={:.3}",
            rig.speed(),
            yaw.to_degrees()
        );
    }
}

#[test]
fn sedan_steering_yaw_0_3s_shrinks_with_speed_without_rolling_over() {
    let measured: Vec<_> = STEERING_SPEEDS
        .iter()
        .map(|&target| {
            (
                target,
                steering_by_speed(CarSpec::default(), SEDAN_MASS, SETTLE_S, target),
            )
        })
        .collect();
    for (target, m) in &measured {
        assert!(
            m.max_tilt_deg < 30.0,
            "{target:.0} m/s에서 조향 1.0을 2 s 주었을 때 최대 기울기 {:.3}도(30도 미만이어야 함), yaw_0_3s={:.3}도",
            m.max_tilt_deg,
            m.yaw_0_3s_deg
        );
    }
    // STEERING_SPEEDS = [5, 14, 28, 42]
    let yaw_14 = measured[1].1.yaw_0_3s_deg;
    let yaw_28 = measured[2].1.yaw_0_3s_deg;
    let yaw_42 = measured[3].1.yaw_0_3s_deg;
    assert!(
        yaw_28 < yaw_14,
        "조향 0.3 s 동안 돈 yaw: 14 m/s {yaw_14:.3}도, 28 m/s {yaw_28:.3}도"
    );
    assert!(
        yaw_42 < yaw_28,
        "조향 0.3 s 동안 돈 yaw: 28 m/s {yaw_28:.3}도, 42 m/s {yaw_42:.3}도"
    );
}
