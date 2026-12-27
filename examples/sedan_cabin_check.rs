// 세단 실내·조향·등화 상태를 여섯 시점으로 저장하고 스스로 끝내는 확인 예제
//! Open-world start car을 세단 상태가 준비될 때까지 기다린 뒤 촬영한다.
//! 결과는 `target/sedan_cabin_*.png`에 저장된다.
//!
//!     cargo run --example sedan_cabin_check

use bevy::{
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::open_world_app;
use bevy_garage_camera::{
    camera_controller_system, CameraConfig, CameraFollowView, CameraLook, CameraMode,
    CarCameraPlugin,
};
use bevy_garage_car::Player;
use bevy::input::InputSystems;
use bevy::window::WindowFocused;
use bevy_garage_world::{SedanCabin, SedanDriver};

const OUT_DIR: &str = "target";
const READY_TIMEOUT_SECS: f32 = 30.;
const TOTAL_TIMEOUT_SECS: f32 = 55.;

#[derive(Resource)]
struct Run {
    start: Option<f32>,
    ready: Option<f32>,
    phase: usize,
    pending: Vec<(f32, &'static str)>,
}

#[derive(Resource, Default)]
struct FreeCamera(Option<Vec3>);

#[derive(Resource, Default)]
struct HideHead(bool);

fn place_free_camera(
    offset: Option<Res<FreeCamera>>,
    player: Query<&Transform, (With<Player>, Without<Camera>)>,
    mut cameras: Query<&mut Transform, (With<Camera>, Without<Player>)>,
) {
    let Some(offset) = offset.as_ref().and_then(|state| state.0) else {
        return;
    };
    let Ok(car) = player.single() else {
        return;
    };
    let Ok(mut camera) = cameras.single_mut() else {
        return;
    };
    camera.translation = car.translation + offset;
    camera.look_at(car.translation + Vec3::new(0., 0.45, 0.), Vec3::Y);
}

fn hide_driver_head(hide: Res<HideHead>, mut parts: Query<(&Name, &mut Visibility)>) {
    for (name, mut visibility) in &mut parts {
        let lower = name.as_str().to_ascii_lowercase();
        let target = if hide.0 && (lower.contains("head") || lower.contains("hair")) {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        if *visibility != target {
            *visibility = target;
        }
    }
}

fn control_sedan(time: Res<Time>, run: Res<Run>, mut keys: ResMut<ButtonInput<KeyCode>>) {
    let Some(ready) = run.ready else {
        return;
    };
    let since = time.elapsed_secs() - ready;
    // 정지 촬영 구간에서는 페달을 두고, 좌우 꺾기에서만 전진 입력을 준다.
    match since {
        0.0..=2.4 => set_keys(&mut keys, (true, false, false, false)),
        2.5..=4.4 => set_keys(&mut keys, (true, false, true, false)),
        4.5..=6.4 => set_keys(&mut keys, (true, false, false, true)),
        _ => set_keys(&mut keys, (false, true, false, false)),
    };
}

/// Arrow keys in game order: gas, brake, left, right.
fn set_keys(
    keys: &mut ButtonInput<KeyCode>,
    (gas, brake, left, right): (bool, bool, bool, bool),
) {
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

fn ignore_focus(mut events: ResMut<Messages<WindowFocused>>) {
    events.clear();
}
#[allow(clippy::too_many_arguments)]
fn shoot_and_exit(
    mut commands: Commands,
    time: Res<Time>,
    mut config: ResMut<CameraConfig>,
    mut look: ResMut<CameraLook>,
    mut free: ResMut<FreeCamera>,
    mut head: ResMut<HideHead>,
    cars: Query<(Entity, &SedanCabin, &SedanDriver)>,
    mut run: ResMut<Run>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    let start = *run.start.get_or_insert(now);
    if run.ready.is_none() {
        if cars.iter().any(|(_, cabin, driver)| {
            cabin.steering.is_some() && cabin.brake.is_some() && driver.joints.is_some()
        }) {
            run.ready = Some(now);
        } else if now - start > READY_TIMEOUT_SECS {
            eprintln!("SEDAN_CABIN nodes or driver rig were not ready in {READY_TIMEOUT_SECS} s");
            exit.write(AppExit::error());
        }
        return;
    }
    // 카메라를 바꾼 프레임이 아니라 다음 프레임을 저장해 실제 카메라 자세를 담는다.
    let (due, later): (Vec<_>, Vec<_>) = std::mem::take(&mut run.pending)
        .into_iter()
        .partition(|(due, _)| now >= *due);
    run.pending = later;
    for (_, name) in due {
            save(&mut commands, name);
    }
    let since = now - run.ready.expect("ready time was just set");
    if now - start > TOTAL_TIMEOUT_SECS {
        eprintln!("SEDAN_CABIN run exceeded {TOTAL_TIMEOUT_SECS} s");
        exit.write(AppExit::error());
        return;
    }
    match (run.phase, since) {
        (0, s) if s >= 2.5 => {
            config.chase();
            *look = CameraLook::default();
            free.0 = None;
            *look = CameraLook::default();
            free.0 = None;
            run.pending.push((now + 0.6, "sedan_cabin_side_outside"));
            run.phase = 1;
        }
        (1, s) if s >= 3.5 => {
            config.mode = CameraMode::Follow(
                CameraFollowView::Windshield,
                Vec3::new(0.20, 0.78, -0.05),
                Vec3::new(0.20, 0.62, 0.90),
            );
            *look = CameraLook::default();
            free.0 = None;
            head.0 = true;
            *look = CameraLook::default();
            free.0 = None;
            run.pending.push((now + 0.6, "sedan_cabin_front_outside"));
            run.phase = 2;
        }
        (2, s) if s >= 4.5 => {
            config.driver();
            *look = CameraLook::default();
            free.0 = None;
            head.0 = true;
            run.pending.push((now + 0.6, "sedan_cabin_interior"));
            run.phase = 3;
        }
        (3, s) if s >= 6.0 => {
            config.chase();
            *look = CameraLook::default();
            free.0 = None;
            head.0 = false;
            run.pending.push((now + 0.6, "sedan_cabin_turn_left"));
            run.phase = 4;
        }
        (4, s) if s >= 7.5 => {
            config.chase();
            *look = CameraLook::default();
            free.0 = None;
            head.0 = false;
            run.pending.push((now + 0.6, "sedan_cabin_turn_right"));
            run.phase = 5;
        }
        (5, s) if s >= 9.0 => {
            config.chase();
            *look = CameraLook::default();
            free.0 = None;
            head.0 = false;
            run.pending.push((now + 0.6, "sedan_cabin_lights_rear"));
            run.phase = 6;
        }
        (6, s) if s >= 10.0 => {
            println!("SEDAN_CABIN_OK");
            exit.write(AppExit::Success);
            run.phase = 7;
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
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Sedan Cabin Check".to_string(),
                resolution: WindowResolution::new(1280, 720),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ))
    .insert_resource(Run {
        start: None,
        ready: None,
        phase: 0,
        pending: Vec::new(),
    })
    .init_resource::<FreeCamera>()
    .init_resource::<HideHead>();
    open_world_app(&mut app)
        .add_systems(
            Update,
            (
                shoot_and_exit,
            ),
        )
        .add_systems(PreUpdate, ignore_focus)
        .add_systems(PreUpdate, control_sedan.after(InputSystems));
    app.add_systems(
        Update,
        (
            place_free_camera
                .after(shoot_and_exit)
                .after(camera_controller_system),
            hide_driver_head
                .after(shoot_and_exit)
                .after(camera_controller_system),
        ),
    );
    app.run();
}
