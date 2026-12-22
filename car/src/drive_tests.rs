// 경주차 정지 이동 회귀 테스트와 구동 지표 측정 출력
use crate::drive_harness::{idle_drift, measure, Rig};
use crate::CarSpec;
use crate::{coasting_rolling_force, Car};
use bevy::prelude::*;

const RACE_CAR_MASS: f32 = 1000.0;
/// 착지 후 안정화 시간(s). 경주차는 0.5 s 안에 착지한다.
const SETTLE_S: f32 = 2.0;

#[test]
fn parked_race_car_stays_put_for_60s_without_input() {
    let drift = idle_drift(CarSpec::default(), RACE_CAR_MASS, SETTLE_S);
    assert!(
        drift.displacement <= 1.5,
        "입력 없이 60 s 순이동 {:.3} m",
        drift.displacement
    );
    assert!(
        drift.max_avg_speed_1s <= 0.05,
        "1 s 평균 수평 속도 최대 {:.4} m/s",
        drift.max_avg_speed_1s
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
fn race_car_pushed_at_2mps_keeps_rolling_for_5s() {
    let mut rig = Rig::new(CarSpec::default(), RACE_CAR_MASS);
    rig.run(1.0);
    rig.set_velocity(Vec3::Z * 2.0);
    let start = rig.pos_xz();
    rig.run(5.0);
    let moved = (rig.pos_xz() - start).length();
    assert!(moved > 3.0, "2 m/s로 밀었지만 5 s 동안 {moved:.3} m만 이동");
}

#[test]
#[ignore = "구동 지표 중앙값 측정 출력용(착지 뒤 시작 시점 5회). --ignored --nocapture로 실행"]
fn print_race_car_drive_metrics() {
    let settles = [1.0f32, 1.25, 1.5, 1.75, 2.0];
    let runs: Vec<_> = settles
        .iter()
        .map(|&s| measure(CarSpec::default, RACE_CAR_MASS, s))
        .collect();
    for (i, m) in runs.iter().enumerate() {
        eprintln!("RUN race {} {}", i, m.summary());
    }
    eprintln!(
        "MEDIAN race {}",
        crate::drive_harness::median_metrics(&runs).summary()
    );
}

#[test]
#[ignore = "가속 시간 중앙값 측정 출력용(시작 조건 5회)"]
fn print_race_accel_median() {
    let settles = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0];
    let mut times: Vec<f32> = settles
        .iter()
        .map(|&settle| crate::drive_harness::accel_0_20(CarSpec::default(), RACE_CAR_MASS, settle))
        .collect();
    eprintln!("ACCEL_RUNS {times:?}");
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!("ACCEL_MEDIAN {:.4}", times[times.len() / 2]);
}
