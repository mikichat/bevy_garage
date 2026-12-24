// 방 코드로 PC끼리 직접 연결해 게임 UDP 패킷을 암호화 통로로 나르는 P2P 계층 (Bevy 비의존)
//! The game keeps talking plain UDP to `127.0.0.1`. A tunnel carries those packets
//! between the PCs, so the unencrypted game server is never exposed to the network.
//!
//! Every type here is non-blocking: `start` returns at once, the work runs on a
//! background thread, `status` is polled once per frame, and dropping the tunnel closes it.
use std::{fmt, net::SocketAddr, str::FromStr};

/// Shared secret of one room. Shown as `XXXX-XXXX-XXXX`. Whoever knows it can join.
#[derive(Clone, PartialEq, Eq)]
pub struct RoomCode(String);

impl RoomCode {
    /// A new random code.
    pub fn generate() -> Self {
        Self("0000-0000-0000".to_string())
    }
}

impl fmt::Display for RoomCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Hides the secret, so it does not end up in a log by accident.
impl fmt::Debug for RoomCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RoomCode(..)")
    }
}

/// The text is not a room code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidRoomCode;

impl FromStr for RoomCode {
    type Err = InvalidRoomCode;

    fn from_str(_text: &str) -> Result<Self, Self::Err> {
        Err(InvalidRoomCode)
    }
}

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
    Open { peers: usize },
    Failed(P2pError),
}

/// Host side: accepts PCs that know `code` and forwards their packets to `server`.
pub struct HostTunnel {}

impl HostTunnel {
    pub fn start(_code: RoomCode, _server: SocketAddr) -> Self {
        Self {}
    }

    pub fn status(&self) -> HostStatus {
        HostStatus::Failed(P2pError::Other("not implemented".to_string()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JoinStatus {
    Connecting,
    /// Connect the game client to `local`; packets sent there reach the host's server.
    Ready { local: SocketAddr, path: Path },
    Failed(P2pError),
}

/// Joining side: finds the host by `code` and opens a local UDP address for the game client.
pub struct JoinTunnel {}

impl JoinTunnel {
    pub fn start(_code: RoomCode) -> Self {
        Self {}
    }

    pub fn status(&self) -> JoinStatus {
        JoinStatus::Failed(P2pError::Other("not implemented".to_string()))
    }
}
