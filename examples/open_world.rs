// 오픈월드 모드(격자 도시·교통·도보 플레이어)로 게임을 실행하는 예제
use bevy::{prelude::*, window::WindowResolution};
use bevy_garage::{fps_limit::FpsLimitPlugin, open_world_app};
use bevy_garage_camera::CarCameraPlugin;
#[cfg(not(target_arch = "wasm32"))]
use bevy_garage_net_client::NetClientPlugin;
#[cfg(not(target_arch = "wasm32"))]
use std::net::SocketAddr;

#[cfg(not(target_arch = "wasm32"))]
const MAX_NAME_CHARS: usize = 24;

#[cfg(not(target_arch = "wasm32"))]
fn parse_net_args<I: Iterator<Item = String>>(args: I) -> Result<Option<NetClientPlugin>, String> {
    let mut args = args;
    let mut connect: Option<SocketAddr> = None;
    let mut name: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--connect" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--connect needs <ip:port>".to_string())?;
                let addr: SocketAddr = value
                    .parse()
                    .map_err(|_| format!("invalid --connect address: {value}"))?;
                connect = Some(addr);
            }
            "--name" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--name needs a value".to_string())?;
                if value.is_empty() {
                    return Err("--name must not be empty".to_string());
                }
                if value.chars().count() > MAX_NAME_CHARS {
                    return Err(format!(
                        "--name must be at most {MAX_NAME_CHARS} characters"
                    ));
                }
                name = Some(value);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    match connect {
        Some(server) => Ok(Some(NetClientPlugin {
            server,
            name: name.unwrap_or_else(|| "Player".to_string()),
        })),
        None if name.is_some() => Err("--name requires --connect".to_string()),
        None => Ok(None),
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    let net = match parse_net_args(std::env::args().skip(1)) {
        Ok(net) => net,
        Err(message) => {
            eprintln!("error: {message}");
            eprintln!("usage: open_world [--connect <ip:port>] [--name <name>]");
            std::process::exit(2);
        }
    };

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

    // Tests set this to cap the frame rate; normal play follows vsync.
    if let Some(fps) = std::env::var("BEVY_GARAGE_FPS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|fps| *fps >= 1.0)
    {
        app.add_plugins(FpsLimitPlugin(fps));
    }
    open_world_app(&mut app);
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(plugin) = net {
        app.add_plugins(plugin);
    }
    app.run();
}
