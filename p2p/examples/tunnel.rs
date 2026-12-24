// 손으로 통로를 시험하는 예제: `host <port>`는 방 코드를 보여 주고, `join <code>`는 게임 클라이언트가 붙을 주소를 보여 준다
use std::{env, net::SocketAddr, process, thread, time::Duration};

use bevy_garage_p2p::{HostStatus, HostTunnel, JoinStatus, JoinTunnel, RoomCode};

fn usage() -> ! {
    eprintln!("usage: tunnel host <port> | tunnel join <code>");
    process::exit(2);
}

/// Prints the status whenever it changes. Runs until Ctrl-C.
fn watch<S: PartialEq + std::fmt::Debug>(name: &str, status: impl Fn() -> S) -> ! {
    let mut last = None;
    loop {
        let current = status();
        if last.as_ref() != Some(&current) {
            println!("{name}: {current:?}");
            last = Some(current);
        }
        thread::sleep(Duration::from_millis(200));
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("host") => {
            let port: u16 = args
                .get(2)
                .and_then(|port| port.parse().ok())
                .unwrap_or_else(|| usage());
            let server = SocketAddr::from(([127, 0, 0, 1], port));
            let code = RoomCode::generate();
            println!("room code: {code}");
            let tunnel = HostTunnel::start(code, server);
            watch("host", || -> HostStatus { tunnel.status() });
        }
        Some("join") => {
            let code: RoomCode = args
                .get(2)
                .and_then(|code| code.parse().ok())
                .unwrap_or_else(|| usage());
            let tunnel = JoinTunnel::start(code);
            watch("join", || -> JoinStatus { tunnel.status() });
        }
        _ => usage(),
    }
}
