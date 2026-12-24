// 설치형 게임 실행 파일: 시작 메뉴에서 닉네임을 정하고 혼자 하거나 방에 들어가 오픈월드를 플레이한다
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#[cfg(debug_assertions)]
mod autoplay;
mod files;
mod game_log;
mod menu;
#[cfg(debug_assertions)]
mod shot;
mod update;

use bevy::{log::LogPlugin, prelude::*, window::WindowResolution};
use bevy_garage::{fps_limit::FpsLimitPlugin, open_world_app};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_net_client::NetClientPlugin;

/// Window size: the screenshot tool may set it in debug builds only.
#[cfg(debug_assertions)]
fn window_resolution() -> WindowResolution {
    shot::window_resolution().unwrap_or_default()
}

#[cfg(not(debug_assertions))]
fn window_resolution() -> WindowResolution {
    WindowResolution::default()
}

fn main() -> AppExit {
    game_log::install_panic_hook();
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Bevy Garage".to_string(),
                    resolution: window_resolution(),
                    ..default()
                }),
                ..default()
            })
            .set(AssetPlugin {
                file_path: files::asset_dir().to_string_lossy().into_owned(),
                ..default()
            })
            .set(LogPlugin {
                custom_layer: game_log::log_file_layer,
                ..default()
            }),
        CarCameraPlugin,
        NetClientPlugin { connect: None },
        menu::MenuPlugin,
        update::UpdatePlugin,
    ));
    #[cfg(debug_assertions)]
    app.add_plugins((shot::ShotPlugin, autoplay::AutoplayPlugin));
    // Tests set this to cap the frame rate; normal play follows vsync.
    if let Some(fps) = std::env::var("BEVY_GARAGE_FPS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|fps| *fps >= 1.0)
    {
        app.add_plugins(FpsLimitPlugin(fps));
    }
    open_world_app(&mut app);
    app.run()
}
