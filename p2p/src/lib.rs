// 방 코드로 PC끼리 직접 연결해 게임 UDP 패킷을 암호화 통로로 나르는 P2P 계층 (Bevy 비의존)
//! The game keeps talking plain UDP to `127.0.0.1`. A tunnel carries those packets
//! between the PCs, so the unencrypted game server is never exposed to the network.
//!
//! Every type here is non-blocking: `start` returns at once, the work runs on a
//! background thread, `status` is polled once per frame, and dropping the tunnel closes it.
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};

mod code;
mod frame;
mod host;
mod join;
mod keys;
mod net;
mod worker;

#[cfg(test)]
mod tunnel_tests;

pub use code::{InvalidRoomCode, RoomCode};

use net::Net;
use worker::{lock, Worker};

/// Why a tunnel failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum P2pError {
    /// This PC has no usable network, or the relay cannot be reached.
    Offline,
    /// No open room answers to this code.
    RoomNotFound,
    /// The host refused the join (wrong secret).
    Rejected,
    /// The host runs another game version.
    VersionMismatch,
    /// The connection was up and then broke.
    Lost,
    /// Anything else, with a short English detail for the log.
    Other(String),
}

/// How packets currently travel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Direct,
    Relay,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostStatus {
    Starting,
    /// The room can be joined. `peers` is the number of connected PCs.
    Open {
        peers: usize,
    },
    Failed(P2pError),
}

/// Host side: accepts PCs that know `code` and forwards their packets to `server`.
pub struct HostTunnel {
    status: Arc<Mutex<HostStatus>>,
    _worker: Worker,
}

impl HostTunnel {
    pub fn start(code: RoomCode, server: SocketAddr) -> Self {
        Self::start_with(code, server, Net::Public, keys::alpn())
    }

    fn start_with(code: RoomCode, server: SocketAddr, net: Net, alpn: Vec<u8>) -> Self {
        let status = Arc::new(Mutex::new(HostStatus::Starting));
        let worker = host::spawn(code, server, net, alpn, status.clone());
        Self {
            status,
            _worker: worker,
        }
    }

    pub fn status(&self) -> HostStatus {
        lock(&self.status).clone()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JoinStatus {
    Connecting,
    /// Connect the game client to `local`; packets sent there reach the host's server.
    Ready {
        local: SocketAddr,
        path: Path,
    },
    Failed(P2pError),
}

/// Joining side: finds the host by `code` and opens a local UDP address for the game client.
pub struct JoinTunnel {
    status: Arc<Mutex<JoinStatus>>,
    _worker: Worker,
}

impl JoinTunnel {
    pub fn start(code: RoomCode) -> Self {
        Self::start_with(code, Net::Public, keys::alpn())
    }

    fn start_with(code: RoomCode, net: Net, alpn: Vec<u8>) -> Self {
        let status = Arc::new(Mutex::new(JoinStatus::Connecting));
        let worker = join::spawn(code, net, alpn, status.clone());
        Self {
            status,
            _worker: worker,
        }
    }

    pub fn status(&self) -> JoinStatus {
        lock(&self.status).clone()
    }
}
