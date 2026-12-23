// 오픈월드 구성에서 플레이어 차를 입력 없이 60 s 두고 위치·yaw·속도·바퀴 회전을 0.5 s마다 기록하는 측정 도구
//! Idle probe for the open-world player car: after a 3 s settle, no input for
//! 60 s, sampling the pose, heading, velocity (the speedometer uses the full 3D
//! length), and wheel spin every 0.5 s. Prints PROBE lines and a SUMMARY line,
//! then exits.
//!
//!     cargo run --example car_idle_probe

use bevy::{
    prelude::*,
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::{CarWheels, Player};
use bevy_rapier3d::prelude::Velocity;

/// 차가 나타난 뒤 착지와 정지 유지가 걸리도록 기다리는 시간(s). 측정은 이 뒤에 시작한다.
const SETTLE_SECS: f32 = 3.0;
const RUN_SECS: f32 = 60.0;
const SAMPLE_SECS: f32 = 0.5;

#[derive(Resource, Default)]
struct Probe {
    started: Option<f32>,
    next_sample: f32,
    first_xz: Option<Vec2>,
    first_yaw: f32,
    max_speed: f32,
    max_speed_t: f32,
    max_vy: f32,
    max_vy_t: f32,
    samples: u32,
}

fn heading_deg(forward: Vec3) -> f32 {
    forward.x.atan2(forward.z).to_degrees()
}

fn probe_system(
    time: Res<Time>,
    mut probe: ResMut<Probe>,
    players: Query<(&Transform, &Velocity, &CarWheels), With<Player>>,
    wheels: Query<&Velocity>,
    mut exit: MessageWriter<AppExit>,
) {
    let Ok((transform, velocity, car_wheels)) = players.single() else {
        return;
    };
    let now = time.elapsed_secs();
    let t0 = *probe.started.get_or_insert(now);
    if now - t0 < SETTLE_SECS {
        return;
    }
    let t = now - t0 - SETTLE_SECS;
    let p = transform.translation;
    let xz = Vec2::new(p.x, p.z);
    let first = *probe.first_xz.get_or_insert(xz);
    if probe.samples == 0 {
        probe.first_yaw = heading_deg(transform.rotation * Vec3::Z);
    }
    let yaw = heading_deg(transform.rotation * Vec3::Z);
    let v = velocity.linear;
    let speed_total = v.length();
    let speed_h = Vec2::new(v.x, v.z).length();
    let spin: Vec<f32> = car_wheels
        .entities
        .iter()
        .map(|e| wheels.get(*e).map(|w| w.angular.x).unwrap_or(f32::NAN))
        .collect();
    if speed_total > probe.max_speed {
        probe.max_speed = speed_total;
        probe.max_speed_t = t;
    }
    if v.y.abs() > probe.max_vy {
        probe.max_vy = v.y.abs();
        probe.max_vy_t = t;
    }
    if t >= probe.next_sample {
        probe.next_sample += SAMPLE_SECS;
        probe.samples += 1;
        eprintln!(
            "PROBE t={t:.2} x={:.3} z={:.3} dist={:.4} yaw={:.3} dyaw={:.3} y={:.4} \
             v=({:.3},{:.3},{:.3}) speed_total={speed_total:.4} speed_h={speed_h:.4} \
             wx=[{:.3},{:.3},{:.3},{:.3}]",
            p.x,
            p.z,
            (xz - first).length(),
            yaw,
            yaw - probe.first_yaw,
            p.y,
            v.x,
            v.y,
            v.z,
            spin[0],
            spin[1],
            spin[2],
            spin[3],
        );
    }
    if t >= RUN_SECS {
        eprintln!(
            "SUMMARY run_secs={RUN_SECS} displacement={:.4} yaw_change_deg={:.3} \
             max_speed_total={:.4} at t={:.2} max_abs_vy={:.4} at t={:.2}",
            (xz - first).length(),
            yaw - probe.first_yaw,
            probe.max_speed,
            probe.max_speed_t,
            probe.max_vy,
            probe.max_vy_t,
        );
        exit.write(AppExit::Success);
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Car Idle Probe".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    app.init_resource::<Probe>();
    open_world_app(&mut app).add_systems(Last, probe_system);
    app.run();
}
