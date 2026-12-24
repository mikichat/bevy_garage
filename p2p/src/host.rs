// 방장 쪽 통로: 참가자의 토큰을 확인한 뒤 연결마다 전용 UDP 소켓으로 게임 서버와 패킷을 주고받는 모듈
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use iroh::{
    endpoint::{Connection, Incoming},
    Endpoint,
};
use tokio::{net::UdpSocket, sync::oneshot, time::timeout};

use crate::{
    keys::{self, Keys, TOKEN_LEN},
    net::{self, Net},
    worker::{lock, Worker},
    HostStatus, P2pError, RoomCode,
};

/// Connections in total, whether they passed the token check or not.
const MAX_CONNECTIONS: usize = 16;
/// Connections that have not passed the token check yet.
const MAX_PENDING: usize = 8;
/// Time a new connection has to connect and send the right token.
const AUTH_TIMEOUT: Duration = Duration::from_secs(5);
/// Time the host has to reach a relay before it reports `Offline`.
const ONLINE_TIMEOUT: Duration = Duration::from_secs(10);
/// Time a rejected joiner has to close its side before the host does.
const REJECT_WAIT: Duration = Duration::from_secs(1);
const CLOSE_TIMEOUT: Duration = Duration::from_millis(300);
const ACK_ACCEPTED: u8 = 1;
const ACK_REJECTED: u8 = 0;
/// Application close code sent to a joiner with the wrong token.
const CLOSE_REJECTED: u32 = 1;

pub(crate) fn spawn(
    code: RoomCode,
    server: SocketAddr,
    net: Net,
    alpn: Vec<u8>,
    status: Arc<Mutex<HostStatus>>,
) -> Worker {
    Worker::spawn(move |stop| async move {
        // Key derivation takes about a second, so it runs on the worker thread.
        let keys = Keys::derive(&code);
        run(keys, server, net, alpn, status, stop).await;
    })
}

#[derive(Default)]
struct Counts {
    total: usize,
    pending: usize,
}

/// Shared state of one open room.
struct Room {
    token: [u8; TOKEN_LEN],
    server: SocketAddr,
    status: Arc<Mutex<HostStatus>>,
    counts: Mutex<Counts>,
}

impl Room {
    fn set_peers(&self, joined: bool) {
        if let HostStatus::Open { peers } = &mut *lock(&self.status) {
            *peers = if joined {
                *peers + 1
            } else {
                peers.saturating_sub(1)
            };
        }
    }
}

/// One admitted connection. Dropping it frees its place.
struct Slot {
    room: Arc<Room>,
    authenticated: bool,
}

impl Slot {
    fn admit(room: &Arc<Room>) -> Option<Slot> {
        let mut counts = lock(&room.counts);
        if counts.total >= MAX_CONNECTIONS || counts.pending >= MAX_PENDING {
            return None;
        }
        counts.total += 1;
        counts.pending += 1;
        Some(Slot {
            room: room.clone(),
            authenticated: false,
        })
    }

    fn mark_authenticated(&mut self) {
        self.authenticated = true;
        lock(&self.room.counts).pending -= 1;
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut counts = lock(&self.room.counts);
        counts.total -= 1;
        if !self.authenticated {
            counts.pending -= 1;
        }
    }
}

async fn run(
    keys: Keys,
    server: SocketAddr,
    net: Net,
    alpn: Vec<u8>,
    status: Arc<Mutex<HostStatus>>,
    mut stop: oneshot::Receiver<()>,
) {
    let endpoint = match net.host_builder(keys.host_secret(), alpn).bind().await {
        Ok(endpoint) => endpoint,
        Err(_) => return set_failed(&status, P2pError::Offline),
    };
    net.publish(&endpoint);
    if net.waits_online() {
        tokio::select! {
            _ = &mut stop => return close(&endpoint).await,
            online = timeout(ONLINE_TIMEOUT, endpoint.online()) => {
                if online.is_err() {
                    set_failed(&status, P2pError::Offline);
                    close(&endpoint).await;
                    return;
                }
            }
        }
    }
    *lock(&status) = HostStatus::Open { peers: 0 };

    let room = Arc::new(Room {
        token: keys.token,
        server,
        status: status.clone(),
        counts: Mutex::new(Counts::default()),
    });
    tokio::select! {
        _ = accept_loop(&endpoint, &room) => {}
        _ = &mut stop => {}
    }
    close(&endpoint).await;
}

fn set_failed(status: &Mutex<HostStatus>, error: P2pError) {
    *lock(status) = HostStatus::Failed(error);
}

async fn close(endpoint: &Endpoint) {
    let _ = timeout(CLOSE_TIMEOUT, endpoint.close()).await;
}

async fn accept_loop(endpoint: &Endpoint, room: &Arc<Room>) {
    while let Some(incoming) = endpoint.accept().await {
        match Slot::admit(room) {
            Some(slot) => {
                tokio::spawn(serve(incoming, room.clone(), slot));
            }
            None => incoming.refuse(),
        }
    }
}

async fn serve(incoming: Incoming, room: Arc<Room>, mut slot: Slot) {
    let authenticated = timeout(AUTH_TIMEOUT, authenticate(incoming, room.token)).await;
    let Ok(Some(conn)) = authenticated else {
        return;
    };
    slot.mark_authenticated();
    room.set_peers(true);
    if let Ok(socket) = UdpSocket::bind("127.0.0.1:0").await {
        net::pump(&conn, &socket, Some(room.server), false).await;
    }
    room.set_peers(false);
    conn.close(0u32.into(), b"closed");
}

/// Accepts the connection and checks the joiner's token. `None` means the connection is over.
async fn authenticate(incoming: Incoming, token: [u8; TOKEN_LEN]) -> Option<Connection> {
    let conn = incoming.accept().ok()?.await.ok()?;
    let (mut send, mut recv) = conn.accept_bi().await.ok()?;
    let mut given = [0u8; TOKEN_LEN];
    recv.read_exact(&mut given).await.ok()?;
    if !keys::token_matches(&token, &given) {
        let _ = send.write_all(&[ACK_REJECTED]).await;
        let _ = send.finish();
        let _ = timeout(REJECT_WAIT, conn.closed()).await;
        conn.close(CLOSE_REJECTED.into(), b"rejected");
        return None;
    }
    send.write_all(&[ACK_ACCEPTED]).await.ok()?;
    let _ = send.finish();
    Some(conn)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn room() -> Arc<Room> {
        Arc::new(Room {
            token: [0; TOKEN_LEN],
            server: "127.0.0.1:9".parse().unwrap(),
            status: Arc::new(Mutex::new(HostStatus::Starting)),
            counts: Mutex::new(Counts::default()),
        })
    }

    #[test]
    fn unauthenticated_connections_are_capped() {
        let room = room();
        let held: Vec<Slot> = (0..MAX_PENDING)
            .map(|_| Slot::admit(&room).unwrap())
            .collect();
        assert!(Slot::admit(&room).is_none());
        drop(held);
        assert!(Slot::admit(&room).is_some());
    }

    #[test]
    fn authenticated_connections_are_capped_in_total() {
        let room = room();
        let mut held = Vec::new();
        for _ in 0..MAX_CONNECTIONS {
            let mut slot = Slot::admit(&room).unwrap();
            slot.mark_authenticated();
            held.push(slot);
        }
        assert!(Slot::admit(&room).is_none());
        held.pop();
        assert!(Slot::admit(&room).is_some());
    }
}
