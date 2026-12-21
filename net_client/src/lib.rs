// 오픈월드 멀티플레이 클라이언트: 서버 접속, 내 상태 전송, 다른 플레이어 표시
use bevy::prelude::*;
use std::net::SocketAddr;

/// Connects to `server` at startup. Without this plugin the game is single player.
pub struct NetClientPlugin {
    pub server: SocketAddr,
    pub name: String,
}

impl Plugin for NetClientPlugin {
    fn build(&self, _app: &mut App) {
        todo!("mp-client")
    }
}
