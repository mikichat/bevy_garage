// 멀티플레이 서버 실행 파일: 명령줄 인자를 읽고 고정 틱으로 서버를 돌린다
use std::{
    net::SocketAddr,
    process::ExitCode,
    thread,
    time::{Duration, Instant},
};

use bevy_garage_net::{DEFAULT_PORT, TICK_HZ};
use bevy_garage_server::{Activity, GameServer, ServerConfig};

const USAGE: &str = "Usage: bevy_garage_server [--bind <ip:port>] [--max-players <1..=64>] [--help]\n";
const DEFAULT_MAX_PLAYERS: usize = 16;
const MAX_PLAYERS: usize = 64;

enum Command {
    Run(ServerConfig),
    Help,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut bind = SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT));
    let mut max_players = DEFAULT_MAX_PLAYERS;
    let mut iter = args.into_iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--bind" => {
                let value = iter.next().ok_or_else(|| "--bind requires <ip:port>".to_string())?;
                bind = value
                    .parse()
                    .map_err(|_| format!("invalid bind address: {value}"))?;
            }
            "--max-players" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--max-players requires a number".to_string())?;
                let parsed: usize = value
                    .parse()
                    .map_err(|_| format!("invalid max players: {value}"))?;
                if !(1..=MAX_PLAYERS).contains(&parsed) {
                    return Err(format!("max players must be in 1..={MAX_PLAYERS}: {value}"));
                }
                max_players = parsed;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Command::Run(ServerConfig { bind, max_players }))
}

fn run(config: ServerConfig) -> ExitCode {
    let mut server = match GameServer::new(config) {
        Ok(server) => server,
        Err(err) => {
            eprintln!("failed to start server: {err}");
            return ExitCode::from(1);
        }
    };

    println!("listening on {}", server.local_addr());
    let tick = Duration::from_secs_f64(1.0 / f64::from(TICK_HZ));
    let mut last_tick = Instant::now();
    let mut next_tick = last_tick + tick;
    loop {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(last_tick);
        last_tick = now;
        if let Err(err) = server.tick(elapsed) {
            eprintln!("tick error: {err}");
        }
        for activity in server.take_activity() {
            match activity {
                Activity::Joined { id, slot, name } => println!("joined id={id} slot={slot} name={name}"),
                Activity::Left { id } => println!("left id={id}"),
            }
        }
        let now = Instant::now();
        if now < next_tick {
            thread::sleep(next_tick - now);
        }
        let after_sleep = Instant::now();
        next_tick += tick;
        if next_tick <= after_sleep {
            // Skip missed ticks after a long stall instead of bursting them.
            next_tick = after_sleep + tick;
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(args) {
        Ok(Command::Help) => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Command::Run(config)) => run(config),
        Err(message) => {
            eprintln!("error: {message}");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn defaults_to_localhost_and_16_players() {
        match parse(&[]).unwrap() {
            Command::Run(config) => {
                assert_eq!(config.bind, SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT)));
                assert_eq!(config.max_players, 16);
            }
            Command::Help => panic!("expected run"),
        }
    }

    #[test]
    fn parses_bind_and_max_players() {
        match parse(&["--bind", "0.0.0.0:7777", "--max-players", "64"]).unwrap() {
            Command::Run(config) => {
                assert_eq!(config.bind, "0.0.0.0:7777".parse().unwrap());
                assert_eq!(config.max_players, 64);
            }
            Command::Help => panic!("expected run"),
        }
        match parse(&["--max-players", "1"]).unwrap() {
            Command::Run(config) => assert_eq!(config.max_players, 1),
            Command::Help => panic!("expected run"),
        }
    }

    #[test]
    fn help_flag_is_recognized() {
        assert!(matches!(parse(&["--help"]).unwrap(), Command::Help));
    }

    #[test]
    fn invalid_arguments_are_errors() {
        assert!(parse(&["--bind"]).is_err());
        assert!(parse(&["--bind", "not-an-addr"]).is_err());
        assert!(parse(&["--max-players"]).is_err());
        assert!(parse(&["--max-players", "0"]).is_err());
        assert!(parse(&["--max-players", "65"]).is_err());
        assert!(parse(&["--max-players", "abc"]).is_err());
        assert!(parse(&["--unknown"]).is_err());
        assert!(parse(&["extra"]).is_err());
    }
}
