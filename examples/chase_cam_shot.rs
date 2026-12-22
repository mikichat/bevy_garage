// 오픈월드 추적 시점에서 몇 초 주행한 화면을 chase_cam_shot.png로 저장하고 종료하는 예제
//! Chase-camera screenshot: drives the open-world player car forward for a few
//! seconds in the default Chase view, saves chase_cam_shot.png, and exits.
//!
//! Run with:
//!
//!     cargo run --example chase_cam_shot

use bevy::{
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;

const SHOT_PATH: &str = "chase_cam_shot.png";
/// Virtual time to hold the gas before the screenshot is requested.
const DRIVE_TIME: f32 = 6.0;
/// Virtual time to wait after the screenshot request so the file is written.
const SAVE_DELAY: f32 = 1.0;

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Chase Cam Shot".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    open_world_app(&mut app)
        .add_systems(PreUpdate, drive_forward.after(InputSystems))
        .add_systems(Update, shoot_and_exit);
    app.run();
}

/// Holds ArrowUp (gas) until DRIVE_TIME, then releases it.
fn drive_forward(mut keys: ResMut<ButtonInput<KeyCode>>, time: Res<Time>) {
    if time.elapsed_secs() < DRIVE_TIME {
        keys.press(KeyCode::ArrowUp);
    } else {
        keys.release(KeyCode::ArrowUp);
    }
}

#[derive(Default)]
struct ShotState {
    requested_at: Option<f32>,
}

fn shoot_and_exit(
    mut commands: Commands,
    time: Res<Time>,
    mut state: Local<ShotState>,
    mut exit: MessageWriter<AppExit>,
) {
    let t = time.elapsed_secs();
    match state.requested_at {
        None if t >= DRIVE_TIME => {
            println!("SHOT {SHOT_PATH} t={t:.2}");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(SHOT_PATH));
            state.requested_at = Some(t);
        }
        Some(t0) if t - t0 >= SAVE_DELAY => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
