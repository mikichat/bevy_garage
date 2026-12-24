// 설치형 게임 실행 파일: 시작 메뉴에서 닉네임을 정하고 혼자 하거나 방에 들어가 오픈월드를 플레이한다
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use bevy::prelude::*;
use bevy_garage::{fps_limit::FpsLimitPlugin, open_world_app};
use bevy_garage_camera::CarCameraPlugin;

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage".to_string(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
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
