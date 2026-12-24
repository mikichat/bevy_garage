// 참가자 쪽 통로: 방 코드로 방장을 찾아 토큰을 보내고, 게임 클라이언트가 붙을 127.0.0.1 UDP 주소를 여는 모듈
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use iroh::{
    endpoint::{ConnectError, ConnectingError, Connection, ConnectionError, TransportErrorCode},
    Endpoint,
};
use tokio::{
    net::UdpSocket,
    sync::oneshot,
    time::{interval, timeout, timeout_at, Instant},
};

use crate::{
    keys::{Keys, TOKEN_LEN},
    net::{self, Net},
    worker::{lock, Worker},
    JoinStatus, P2pError, Path, RoomCode,
};

/// Time the joiner has to reach a relay before it reports `Offline`.
const ONLINE_TIMEOUT: Duration = Duration::from_secs(10);
/// Time, counted from the start, to find a host that answers.
const FIND_BUDGET: Duration = Duration::from_secs(20);
/// Time the host has to answer the token.
const AUTH_TIMEOUT: Duration = Duration::from_secs(5);
const PATH_POLL: Duration = Duration::from_millis(250);
const CLOSE_TIMEOUT: Duration = Duration::from_millis(300);
const ACK_ACCEPTED: u8 = 1;
const ACK_REJECTED: u8 = 0;
/// TLS alert `no_application_protocol`. QUIC reports it when the ALPN does not match.
const TLS_NO_APPLICATION_PROTOCOL: u8 = 120;

pub(crate) fn spawn(
    code: RoomCode,
    net: Net,
    alpn: Vec<u8>,
    status: Arc<Mutex<JoinStatus>>,
) -> Worker {
    Worker::spawn(move |stop| async move {
        // Key derivation takes about a second, so it runs on the worker thread.
        let keys = Keys::derive(&code);
        run(keys, net, alpn, status, stop).await;
    })
}

fn set_failed(status: &Mutex<JoinStatus>, error: P2pError) {
    *lock(status) = JoinStatus::Failed(error);
}

async fn close(endpoint: &Endpoint) {
    let _ = timeout(CLOSE_TIMEOUT, endpoint.close()).await;
}

async fn run(
    keys: Keys,
    net: Net,
    alpn: Vec<u8>,
    status: Arc<Mutex<JoinStatus>>,
    mut stop: oneshot::Receiver<()>,
) {
    let deadline = Instant::now() + FIND_BUDGET;
    let endpoint = match net.join_builder().bind().await {
        Ok(endpoint) => endpoint,
        Err(_) => return set_failed(&status, P2pError::Offline),
    };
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
    let Some(target) = net.target(keys.host_id()) else {
        set_failed(&status, P2pError::Other("host address unknown".to_string()));
        close(&endpoint).await;
        return;
    };

    let connect = endpoint.connect(target, &alpn);
    let conn = tokio::select! {
        _ = &mut stop => return close(&endpoint).await,
        found = timeout_at(deadline, connect) => match found {
            Err(_) => Err(P2pError::RoomNotFound),
            Ok(Err(err)) => Err(classify(&err)),
            Ok(Ok(conn)) => Ok(conn),
        },
    };
    let conn = match conn {
        Ok(conn) => conn,
        Err(error) => {
            set_failed(&status, error);
            return close(&endpoint).await;
        }
    };

    let auth = tokio::select! {
        _ = &mut stop => return close(&endpoint).await,
        auth = authenticate(&conn, &keys.token) => auth,
    };
    match auth {
        Auth::Accepted => {}
        Auth::Rejected => {
            set_failed(&status, P2pError::Rejected);
            conn.close(1u32.into(), b"rejected");
            return close(&endpoint).await;
        }
        Auth::Broken => {
            set_failed(&status, P2pError::Lost);
            conn.close(1u32.into(), b"broken");
            return close(&endpoint).await;
        }
    }

    let socket = match UdpSocket::bind("127.0.0.1:0").await {
        Ok(socket) => socket,
        Err(err) => {
            set_failed(&status, P2pError::Other(format!("local socket: {err}")));
            conn.close(0u32.into(), b"bye");
            return close(&endpoint).await;
        }
    };
    let Ok(local) = socket.local_addr() else {
        set_failed(
            &status,
            P2pError::Other("local socket has no address".to_string()),
        );
        conn.close(0u32.into(), b"bye");
        return close(&endpoint).await;
    };
    *lock(&status) = JoinStatus::Ready {
        local,
        path: selected_path(&conn).unwrap_or(Path::Relay),
    };

    let watch = tokio::spawn(watch_path(conn.clone(), status.clone()));
    let lost = tokio::select! {
        _ = &mut stop => false,
        _ = net::pump(&conn, &socket, None, true) => true,
    };
    watch.abort();
    if lost {
        set_failed(&status, P2pError::Lost);
    }
    conn.close(0u32.into(), b"bye");
    close(&endpoint).await;
}

/// Keeps the status in step with the path packets currently take.
async fn watch_path(conn: Connection, status: Arc<Mutex<JoinStatus>>) {
    let mut tick = interval(PATH_POLL);
    loop {
        tick.tick().await;
        let Some(path) = selected_path(&conn) else {
            continue;
        };
        if let JoinStatus::Ready { path: current, .. } = &mut *lock(&status) {
            *current = path;
        }
    }
}

fn selected_path(conn: &Connection) -> Option<Path> {
    conn.paths()
        .iter()
        .find(|path| path.is_selected())
        .map(|path| {
            if path.is_ip() {
                Path::Direct
            } else {
                Path::Relay
            }
        })
}

enum Auth {
    Accepted,
    Rejected,
    Broken,
}

/// Sends the token and waits for the host's answer.
async fn authenticate(conn: &Connection, token: &[u8; TOKEN_LEN]) -> Auth {
    let Ok((mut send, mut recv)) = conn.open_bi().await else {
        return Auth::Broken;
    };
    if send.write_all(token).await.is_err() || send.finish().is_err() {
        return Auth::Broken;
    }
    let mut ack = [0u8; 1];
    match timeout(AUTH_TIMEOUT, recv.read_exact(&mut ack)).await {
        Ok(Ok(())) if ack[0] == ACK_ACCEPTED => Auth::Accepted,
        Ok(Ok(())) if ack[0] == ACK_REJECTED => Auth::Rejected,
        _ => Auth::Broken,
    }
}

/// A failed connect is a version mismatch when the ALPN or the QUIC version
/// does not match. Any other failure means no host answered.
fn classify(err: &ConnectError) -> P2pError {
    let source = match err {
        ConnectError::Connecting {
            source: ConnectingError::ConnectionError { source, .. },
            ..
        } => source,
        ConnectError::Connection { source, .. } => source,
        _ => return P2pError::RoomNotFound,
    };
    let no_protocol = TransportErrorCode::crypto(TLS_NO_APPLICATION_PROTOCOL);
    let mismatch = match source {
        ConnectionError::VersionMismatch => true,
        ConnectionError::TransportError(error) => error.code == no_protocol,
        ConnectionError::ConnectionClosed(close) => close.error_code == no_protocol,
        _ => false,
    };
    if mismatch {
        P2pError::VersionMismatch
    } else {
        P2pError::RoomNotFound
    }
}
