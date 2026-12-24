// 게임 안에서 서버를 별도 스레드로 띄우는 내장 서버 (방장 PC용)
use std::net::SocketAddr;

/// A `GameServer` running on its own thread, bound to a free port on `127.0.0.1` only.
/// Dropping it stops the thread.
pub struct LocalServer {}

impl LocalServer {
    pub fn start(_max_players: usize) -> Result<Self, String> {
        Err("not implemented".to_string())
    }

    pub fn addr(&self) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], 0))
    }

    /// False once the server thread has ended, for example after a panic.
    pub fn is_running(&self) -> bool {
        false
    }

    /// Players in the game right now, the host included.
    pub fn player_count(&self) -> usize {
        0
    }
}
