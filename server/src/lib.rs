// 오픈월드 멀티플레이 전용 서버: 접속 관리, 상태 검증, 스냅샷 방송
use std::{error::Error, net::SocketAddr, time::Duration};

pub struct ServerConfig {
    /// Port 0 picks a free port; read it back with `GameServer::local_addr`.
    pub bind: SocketAddr,
    pub max_players: usize,
}

pub struct GameServer {}

impl GameServer {
    pub fn new(_config: ServerConfig) -> Result<Self, Box<dyn Error>> {
        todo!("mp-server")
    }

    pub fn local_addr(&self) -> SocketAddr {
        todo!("mp-server")
    }

    /// Players that completed `Hello`.
    pub fn player_count(&self) -> usize {
        todo!("mp-server")
    }

    /// Advances the server by `dt`: receives, validates, broadcasts, sends.
    pub fn tick(&mut self, _dt: Duration) -> Result<(), Box<dyn Error>> {
        todo!("mp-server")
    }
}
