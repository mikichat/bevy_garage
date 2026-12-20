// 오픈월드 모드(격자 도시·교통·도보 플레이어)로 게임을 실행하는 예제
use bevy::{prelude::*, window::WindowResolution};
use bevy_garage::open_world_app;
use bevy_garage_camera::CarCameraPlugin;

fn main() {
    let mut app = App::new();
    #[cfg(not(target_arch = "wasm32"))]
    let res = WindowResolution::default();
    #[cfg(target_arch = "wasm32")]
    let res = WindowResolution::new(720, 360);
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Open World".to_string(),
                resolution: res,
                canvas: Some("#bevy-garage".to_string()),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));

    open_world_app(&mut app).run();
}
