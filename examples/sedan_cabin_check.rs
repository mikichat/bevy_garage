// 세단 실내·조향·등화를 차에 붙은 전용 카메라로 촬영하고 스스로 끝내는 예제
//! `target/sedan_cabin_*.png`에 HUD 없는 여섯 장을 저장한다.
//!
//!     cargo run --example sedan_cabin_check

use bevy::{
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowFocused, WindowPlugin, WindowResolution},
};
use bevy_garage::open_world_app;
use bevy_garage_car::Player;
use bevy_garage_world::{signal_blink_on, SedanCabin, SedanDriver};

const OUT_DIR: &str = "target";
const READY_TIMEOUT_SECS: f32 = 30.;
const TOTAL_TIMEOUT_SECS: f32 = 55.;

#[derive(Resource)]
struct Run {
    start: Option<f32>,
    ready: Option<f32>,
    phase: usize,
    pending: Vec<(f32, &'static str)>,
    side_scheduled: bool,
}

#[derive(Component)]
struct ShotCamera;

fn ignore_focus(mut events: ResMut<Messages<WindowFocused>>) {
    events.clear();
}

fn remove_hud(mut commands: Commands, roots: Query<(Entity, &Node), Without<ChildOf>>) {
    for (entity, _) in &roots {
        commands.entity(entity).try_despawn();
    }
}

fn select_cameras(
    mut cameras: Query<&mut Camera, Without<ShotCamera>>,
    mut shot: Query<&mut Camera, With<ShotCamera>>,
) {
    for mut camera in &mut cameras {
        camera.is_active = false;
    }
    for mut camera in &mut shot {
        camera.is_active = true;
    }
}

fn set_keys(keys: &mut ButtonInput<KeyCode>, (gas, brake, left, right): (bool, bool, bool, bool)) {
    for (key, pressed) in [
        (KeyCode::ArrowUp, gas),
        (KeyCode::ArrowDown, brake),
        (KeyCode::ArrowLeft, left),
        (KeyCode::ArrowRight, right),
    ] {
        if pressed {
            keys.press(key);
        } else {
            keys.release(key);
        }
    }
}

fn control_sedan(time: Res<Time>, run: Res<Run>, mut keys: ResMut<ButtonInput<KeyCode>>) {
    let Some(ready) = run.ready else {
        return;
    };
    match time.elapsed_secs() - ready {
        0.0..=4.8 => set_keys(&mut keys, (false, false, false, false)),
        4.8..=6.3 => set_keys(&mut keys, (false, false, true, false)),
        6.3..=7.8 => set_keys(&mut keys, (false, false, false, true)),
        _ => set_keys(&mut keys, (false, true, true, false)),
    }
}

fn place_shot_camera(
    mut cars: Query<(Entity, &Transform), With<Player>>,
    mut commands: Commands,
    mut run: ResMut<Run>,
) {
    let Ok((car, _)) = cars.single_mut() else {
        return;
    };
    if run.phase > 0 {
        return;
    }
    commands.spawn((
        Name::new("sedan-shot-camera"),
        Camera3d::default(),
        Camera {
            order: 100,
            is_active: true,
            ..default()
        },
        Transform::from_translation(Vec3::new(2.3, 0.95, 0.35))
            .looking_at(Vec3::new(0.4, 0.55, -0.1), Vec3::Y),
        ShotCamera,
        ChildOf(car),
    ));
    run.phase = 1;
}

fn shoot_and_exit(
    mut commands: Commands,
    time: Res<Time>,
    mut shot_camera: Query<&mut Transform, With<ShotCamera>>,
    cabins: Query<(&SedanCabin, &SedanDriver)>,
    mut run: ResMut<Run>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    let start = *run.start.get_or_insert(now);
    if run.ready.is_none() {
        if cabins.iter().any(|(cabin, driver)| {
            cabin.steering.is_some() && cabin.brake.is_some() && driver.joints.is_some()
        }) {
            run.ready = Some(now);
        } else if now - start > READY_TIMEOUT_SECS {
            eprintln!("SEDAN_CABIN not ready within {READY_TIMEOUT_SECS} s");
            exit.write(AppExit::error());
        }
        return;
    }
    if now - start > TOTAL_TIMEOUT_SECS {
        eprintln!("SEDAN_CABIN run exceeded {TOTAL_TIMEOUT_SECS} s");
        exit.write(AppExit::error());
        return;
    }
    if let Some(index) = run.pending.iter().position(|(due, _)| now >= *due) {
        let (_, name) = run.pending.remove(index);
        save(&mut commands, name);
    }
    let Some(ready) = run.ready else {
        return;
    };
    let since = now - ready;
    if run.phase == 1 && !run.side_scheduled {
        run.pending.push((now + 2.2, "sedan_cabin_side_outside"));
        run.side_scheduled = true;
    }
    let Ok(mut camera) = shot_camera.single_mut() else {
        return;
    };
    match (run.phase, since) {
        (1, s) if s >= 2.5 => {
            // 등을 끈 뒷모습. 켠 모습과 비교한다.
            camera.translation = Vec3::new(1.3, 0.85, -3.9);
            camera.look_at(Vec3::new(0.35, 0.42, -2.3), Vec3::Y);
            run.pending.push((now + 0.5, "sedan_cabin_lights_off"));
            run.phase = 9;
        }
        (9, s) if s >= 3.2 => {
            camera.translation = Vec3::new(0.25, 1.05, 2.10);
            camera.look_at(Vec3::new(0.35, 0.60, -0.15), Vec3::Y);
            run.pending.push((now + 0.6, "sedan_cabin_front_outside"));
            run.phase = 2;
        }
        (2, s) if s >= 4.0 => {
            camera.translation = Vec3::new(-0.60, 0.80, 0.30);
            camera.look_at(Vec3::new(0.37, 0.52, -0.10), Vec3::Y);
            run.pending.push((now + 0.6, "sedan_cabin_passenger_view"));
            run.phase = 3;
        }
        (3, s) if s >= 5.2 => {
            camera.translation = Vec3::new(0.25, 1.05, 2.10);
            camera.look_at(Vec3::new(0.35, 0.60, -0.15), Vec3::Y);
            run.pending.push((now + 0.6, "sedan_cabin_turn_left"));
            run.phase = 4;
        }
        (4, s) if s >= 6.5 => {
            camera.translation = Vec3::new(0.25, 1.05, 2.10);
            camera.look_at(Vec3::new(0.35, 0.60, -0.15), Vec3::Y);
            run.pending.push((now + 0.6, "sedan_cabin_turn_right"));
            run.phase = 5;
        }
        (5, s) if s >= 8.0 => {
            camera.translation = Vec3::new(1.3, 0.85, -3.9);
            camera.look_at(Vec3::new(0.35, 0.42, -2.3), Vec3::Y);
            let next_on = if signal_blink_on(now) {
                now
            } else {
                now + 0.35 - now % 0.35
            };
            run.pending
                .push((next_on + 0.05, "sedan_cabin_lights_rear"));
            run.phase = 6;
        }
        (6, s) if s >= 9.5 => {
            camera.translation = Vec3::new(0.37, 0.845, -0.25);
            camera.look_at(Vec3::new(0.37, 0.65, 1.00), Vec3::Y);
            run.pending.push((now + 0.6, "sedan_cabin_driver_view"));
            run.phase = 7;
        }
        (7, s) if s >= 10.5 => {
            println!("SEDAN_CABIN_OK");
            exit.write(AppExit::Success);
            run.phase = 8;
        }
        _ => {}
    }
}

fn save(commands: &mut Commands, name: &str) {
    let path = format!("{OUT_DIR}/{name}.png");
    println!("SCREENSHOT {path}");
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
}

fn main() {
    std::fs::create_dir_all(OUT_DIR).expect("create the target folder");
    let mut app = App::new();
    app.add_plugins((DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Bevy Garage — Sedan Cabin Check".to_string(),
            resolution: WindowResolution::new(1280, 720),
            ..default()
        }),
        ..default()
    }),))
        .insert_resource(Run {
            start: None,
            ready: None,
            phase: 0,
            pending: Vec::new(),
            side_scheduled: false,
        });
    open_world_app(&mut app)
        .add_systems(PreUpdate, ignore_focus)
        .add_systems(PreUpdate, control_sedan.after(InputSystems))
        .add_systems(Update, (place_shot_camera, shoot_and_exit, select_cameras))
        .add_systems(Last, (remove_hud, select_cameras));
    app.run();
}
