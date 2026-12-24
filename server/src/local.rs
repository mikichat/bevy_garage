// 게임 안에서 서버를 별도 스레드로 띄우는 내장 서버 (방장 PC용)
use std::net::SocketAddr;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc, Arc,
};
use std::thread::{self, JoinHandle};

use crate::{run_tick_loop, GameServer, ServerConfig};

/// A `GameServer` running on its own thread, bound to a free port on `127.0.0.1` only.
/// Dropping it stops the thread.
pub struct LocalServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    players: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

/// Clears the shared flags when the server thread exits, including on a panic.
struct RunningGuard {
    running: Arc<AtomicBool>,
    players: Arc<AtomicUsize>,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        self.players.store(0, Ordering::Relaxed);
    }
}

impl LocalServer {
    pub fn start(max_players: usize) -> Result<Self, String> {
        Self::start_with(max_players, |_| {})
    }

    /// `on_tick` runs after every tick, in addition to the player count update.
    fn start_with(
        max_players: usize,
        mut on_tick: impl FnMut(&GameServer) + Send + 'static,
    ) -> Result<Self, String> {
        let bind = SocketAddr::from(([127, 0, 0, 1], 0));
        let stop = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));
        let players = Arc::new(AtomicUsize::new(0));
        let thread_stop = Arc::clone(&stop);
        let thread_running = Arc::clone(&running);
        let thread_players = Arc::clone(&players);
        // `GameServer` holds a Bevy `App`, which is not `Send`, so the server is
        // built on its own thread and only its bound address comes back.
        let (ready_tx, ready_rx) = mpsc::channel::<Result<SocketAddr, String>>();
        let handle = thread::Builder::new()
            .name("bevy_garage_local_server".to_string())
            .spawn(move || {
                let _guard = RunningGuard {
                    running: thread_running,
                    players: Arc::clone(&thread_players),
                };
                let mut server = match GameServer::new(ServerConfig { bind, max_players }) {
                    Ok(server) => server,
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!("failed to start local server: {error}")));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(server.local_addr()));
                run_tick_loop(
                    &mut server,
                    || thread_stop.load(Ordering::Relaxed),
                    |_| {},
                    move |server| {
                        thread_players.store(server.player_count(), Ordering::Relaxed);
                        on_tick(server);
                    },
                );
            })
            .map_err(|error| format!("failed to spawn local server thread: {error}"))?;
        let addr = match ready_rx.recv() {
            Ok(Ok(addr)) => addr,
            Ok(Err(error)) => {
                let _ = handle.join();
                return Err(error);
            }
            Err(_) => {
                let _ = handle.join();
                return Err("local server thread ended before it started".to_string());
            }
        };
        Ok(Self {
            addr,
            stop,
            running,
            players,
            thread: Some(handle),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// False once the server thread has ended, for example after a panic.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Players in the game right now, the host included.
    pub fn player_count(&self) -> usize {
        self.players.load(Ordering::Relaxed)
    }
}

impl Drop for LocalServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};
    use std::time::{Duration, Instant};

    #[test]
    fn binds_loopback_ephemeral_port_and_stops_on_drop() {
        let first = LocalServer::start(4).expect("first local server");
        let second = LocalServer::start(4).expect("second local server");
        assert_eq!(first.addr().ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(second.addr().ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_ne!(first.addr().port(), 0);
        assert_ne!(first.addr().port(), second.addr().port());
        assert_eq!(first.player_count(), 0);
        assert_eq!(second.player_count(), 0);
        assert!(first.is_running());
        assert!(second.is_running());

        let started = Instant::now();
        drop(first);
        assert!(started.elapsed() < Duration::from_secs(1));
        let started = Instant::now();
        drop(second);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn rejects_invalid_max_players() {
        assert!(LocalServer::start(0).is_err());
        assert!(LocalServer::start(65).is_err());
    }

    #[test]
    fn server_thread_panic_clears_running_without_killing_the_caller() {
        let server = LocalServer::start_with(2, |_| panic!("injected server panic"))
            .expect("local server starts");
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.is_running() {
            assert!(Instant::now() < deadline, "panicked server still reports running");
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(server.player_count(), 0);
        // Dropping after the panic must not panic the caller.
        drop(server);
    }
}
