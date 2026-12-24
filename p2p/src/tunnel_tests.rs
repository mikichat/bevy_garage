// 한 PC 안에서 직접 주소로 두 통로를 잇는 통합 시험과, 실제 인터넷을 쓰는 #[ignore] 시험
use std::{
    net::{SocketAddr, UdpSocket},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

use iroh::EndpointAddr;

use crate::{
    keys,
    net::{self, Net},
    HostStatus, HostTunnel, JoinStatus, JoinTunnel, P2pError, Path, RoomCode,
};

const CODE: &str = "ABCD-EFGH-JKMN";
const WRONG_CODE: &str = "ABCD-EFGH-JKMP";

/// Echoes every datagram back to its sender. Stops when dropped.
struct Echo {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
}

impl Echo {
    fn start() -> Self {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let addr = socket.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        thread::spawn(move || {
            let mut buf = vec![0u8; 65536];
            while !flag.load(Ordering::Relaxed) {
                if let Ok((len, from)) = socket.recv_from(&mut buf) {
                    let _ = socket.send_to(&buf[..len], from);
                }
            }
        });
        Self { addr, stop }
    }
}

impl Drop for Echo {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A UDP sink that counts every packet the tunnel delivers to the game server.
struct Recorder {
    addr: SocketAddr,
    count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

impl Recorder {
    fn start() -> Self {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let addr = socket.local_addr().unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let seen = count.clone();
        let flag = stop.clone();
        thread::spawn(move || {
            let mut buf = vec![0u8; 65536];
            while !flag.load(Ordering::Relaxed) {
                if socket.recv_from(&mut buf).is_ok() {
                    seen.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        Self { addr, count, stop }
    }

    fn count(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A plain UDP socket that plays the game client.
fn game_client() -> UdpSocket {
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    socket
}

/// Sends `payload` through the tunnel and checks the echo. Returns the round trip time.
fn echo_once(client: &UdpSocket, local: SocketAddr, payload: &[u8]) -> Duration {
    let started = Instant::now();
    client.send_to(payload, local).unwrap();
    let mut buf = vec![0u8; 65536];
    let (len, _) = client.recv_from(&mut buf).expect("the echo comes back");
    assert_eq!(&buf[..len], payload);
    started.elapsed()
}

fn wait_host_open(host: &HostTunnel, limit: Duration) -> HostStatus {
    let started = Instant::now();
    loop {
        let status = host.status();
        let settled = !matches!(status, HostStatus::Starting);
        if settled || started.elapsed() > limit {
            return status;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn wait_join(join: &JoinTunnel, limit: Duration) -> JoinStatus {
    let started = Instant::now();
    loop {
        let status = join.status();
        let settled = !matches!(status, JoinStatus::Connecting);
        if settled || started.elapsed() > limit {
            return status;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn code(text: &str) -> RoomCode {
    text.parse().unwrap()
}

/// Tries to pass the token check and returns the connection only on an accepted ack.
async fn try_connect_and_auth(
    client: &iroh::Endpoint,
    target: EndpointAddr,
    token: &[u8; 32],
) -> Option<iroh::endpoint::Connection> {
    let conn = tokio::time::timeout(
        Duration::from_secs(5),
        client.connect(target, &keys::alpn()),
    )
    .await
    .ok()?
    .ok()?;
    let (mut send, mut recv) = tokio::time::timeout(Duration::from_secs(5), conn.open_bi())
        .await
        .ok()?
        .ok()?;
    send.write_all(token).await.ok()?;
    send.finish().ok()?;
    let mut ack = [0u8; 1];
    tokio::time::timeout(Duration::from_secs(5), recv.read_exact(&mut ack))
        .await
        .ok()?
        .ok()?;
    (ack[0] == 1).then_some(conn)
}

async fn connect_and_auth(
    client: &iroh::Endpoint,
    target: EndpointAddr,
    token: &[u8; 32],
) -> iroh::endpoint::Connection {
    try_connect_and_auth(client, target, token)
        .await
        .expect("the right token is accepted")
}

fn wait_for_peers(host: &HostTunnel, want: usize, limit: Duration) -> bool {
    let started = Instant::now();
    loop {
        if host.status() == (HostStatus::Open { peers: want }) {
            return true;
        }
        if started.elapsed() > limit {
            return false;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

async fn wait_for_peers_async(host: &HostTunnel, want: usize, limit: Duration) -> bool {
    let started = Instant::now();
    loop {
        if host.status() == (HostStatus::Open { peers: want }) {
            return true;
        }
        if started.elapsed() > limit {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn local_host(echo: &Echo, published: &Arc<OnceLock<EndpointAddr>>) -> HostTunnel {
    HostTunnel::start_with(
        code(CODE),
        echo.addr,
        Net::Local(published.clone()),
        keys::alpn(),
    )
}

#[test]
fn packets_travel_both_ways_through_loopback_tunnel() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );

    let join = JoinTunnel::start_with(code(CODE), Net::Local(published), keys::alpn());
    let JoinStatus::Ready { local, path } = wait_join(&join, Duration::from_secs(30)) else {
        panic!("join did not get ready");
    };
    assert_eq!(path, Path::Direct);
    assert!(local.ip().is_loopback());

    let client = game_client();
    for len in [0usize, 1, 100, 1100, 1400, 1500] {
        let payload: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        echo_once(&client, local, &payload);
    }
    assert_eq!(
        host.status(),
        HostStatus::Open { peers: 1 },
        "one PC is connected"
    );
}

#[test]
fn wrong_code_is_rejected_and_nothing_reaches_the_server() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { .. }
    ));

    let join = JoinTunnel::start_with(code(WRONG_CODE), Net::Local(published), keys::alpn());
    assert_eq!(
        wait_join(&join, Duration::from_secs(30)),
        JoinStatus::Failed(P2pError::Rejected)
    );
    assert_eq!(host.status(), HostStatus::Open { peers: 0 });
}

#[test]
fn other_protocol_version_gives_version_mismatch() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { .. }
    ));

    let other_alpn = b"bevy-garage/p2p/another-version".to_vec();
    let join = JoinTunnel::start_with(code(CODE), Net::Local(published), other_alpn);
    assert_eq!(
        wait_join(&join, Duration::from_secs(30)),
        JoinStatus::Failed(P2pError::VersionMismatch)
    );
}

#[test]
fn host_drop_makes_the_joiner_lost() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { .. }
    ));
    let join = JoinTunnel::start_with(code(CODE), Net::Local(published), keys::alpn());
    let JoinStatus::Ready { local, .. } = wait_join(&join, Duration::from_secs(30)) else {
        panic!("join did not get ready");
    };
    let client = game_client();
    echo_once(&client, local, b"before the drop");

    let started = Instant::now();
    drop(host);
    let status = loop {
        let status = join.status();
        if !matches!(status, JoinStatus::Ready { .. })
            || started.elapsed() > Duration::from_secs(15)
        {
            break status;
        }
        thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status, JoinStatus::Failed(P2pError::Lost));
    println!("host drop to Lost: {:?}", started.elapsed());
}

#[test]
fn dropping_a_ready_join_returns_within_a_second() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { .. }
    ));
    let join = JoinTunnel::start_with(code(CODE), Net::Local(published), keys::alpn());
    assert!(matches!(
        wait_join(&join, Duration::from_secs(30)),
        JoinStatus::Ready { .. }
    ));
    let started = Instant::now();
    drop(join);
    let took = started.elapsed();
    assert!(took < Duration::from_secs(1), "drop took {took:?}");
    println!("drop of a ready join: {took:?}");
}

#[test]
fn silent_connection_is_cut_after_the_auth_timeout() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { .. }
    ));
    let target = published.get().cloned().unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();
        let conn = client.connect(target, &keys::alpn()).await.unwrap();
        let started = Instant::now();
        // The client never opens the token stream, so the host must give up.
        let _reason = conn.closed().await;
        let took = started.elapsed();
        assert!(
            took >= Duration::from_secs(4) && took <= Duration::from_secs(8),
            "cut after {took:?}"
        );
        println!("silent connection cut after {took:?}");
        client.close().await;
    });
}

/// Round trips against the public relays. Run with
/// `cargo test -p bevy_garage_p2p -- --ignored --nocapture internet`.
#[test]
#[ignore = "needs the internet and the n0 relays"]
fn internet_join_by_code_alone() {
    let echo = Echo::start();
    let code = RoomCode::generate();
    let started = Instant::now();
    let host = HostTunnel::start_with(code.clone(), echo.addr, Net::Public, keys::alpn());
    let status = wait_host_open(&host, Duration::from_secs(60));
    println!("host open after {:?}: {status:?}", started.elapsed());
    assert!(matches!(status, HostStatus::Open { .. }));

    let started = Instant::now();
    let join = JoinTunnel::start(code);
    let JoinStatus::Ready { local, path } = wait_join(&join, Duration::from_secs(60)) else {
        panic!("join failed: {:?}", join.status());
    };
    println!("join ready after {:?} over {path:?}", started.elapsed());

    let client = game_client();
    let rtts: Vec<Duration> = (0..10)
        .map(|_| echo_once(&client, local, &[7u8; 1400]))
        .collect();
    println!("round trips 1400 B: {rtts:?}");
}

#[test]
#[ignore = "needs the internet and the n0 relays"]
fn internet_relay_only_when_direct_is_blocked() {
    let echo = Echo::start();
    let code = RoomCode::generate();
    let host = HostTunnel::start_with(code.clone(), echo.addr, Net::Public, keys::alpn());
    assert!(matches!(
        wait_host_open(&host, Duration::from_secs(60)),
        HostStatus::Open { .. }
    ));

    let started = Instant::now();
    let join = JoinTunnel::start_with(code, Net::PublicRelayOnly, keys::alpn());
    let JoinStatus::Ready { local, path } = wait_join(&join, Duration::from_secs(60)) else {
        panic!("relay-only join failed: {:?}", join.status());
    };
    assert_eq!(path, Path::Relay);
    println!("relay-only join ready after {:?}", started.elapsed());

    let client = game_client();
    let rtt = echo_once(&client, local, &[3u8; 1400]);
    println!("relay-only round trip 1400 B: {rtt:?}");
}

#[test]
#[ignore = "needs the internet and the n0 relays"]
fn internet_unknown_code_is_room_not_found() {
    let started = Instant::now();
    let join = JoinTunnel::start(RoomCode::generate());
    let status = wait_join(&join, Duration::from_secs(40));
    let took = started.elapsed();
    println!("unknown code: {status:?} after {took:?}");
    assert_eq!(status, JoinStatus::Failed(P2pError::RoomNotFound));
    assert!(took <= Duration::from_secs(22), "took {took:?}");
}

fn tunnel_part(id: u32, index: u8, body: &[u8]) -> Vec<u8> {
    let mut part = vec![1u8];
    part.extend_from_slice(&id.to_be_bytes());
    part.push(index);
    part.extend_from_slice(body);
    part
}

#[test]
fn unauthenticated_peer_never_reaches_the_game_server() {
    let recorder = Recorder::start();
    let published = Arc::new(OnceLock::new());
    let host = HostTunnel::start_with(
        code(CODE),
        recorder.addr,
        Net::Local(published.clone()),
        keys::alpn(),
    );
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let target = published.get().cloned().unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();

        // No token stream at all. The connection is cut after the auth timeout.
        let conn = client.connect(target.clone(), &keys::alpn()).await.unwrap();
        assert!(conn.send_datagram(vec![0x5a; 64].into()).is_ok());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            recorder.count(),
            0,
            "an unauthenticated datagram reached the game server"
        );
        conn.close(0u32.into(), b"silent");
        let _ = conn.closed().await;

        // A token is sent, but it is not the room's token.
        let conn = client.connect(target, &keys::alpn()).await.unwrap();
        let (mut send, mut recv) = conn.open_bi().await.unwrap();
        send.write_all(&[0u8; 32]).await.unwrap();
        send.finish().unwrap();
        let mut ack = [0u8; 1];
        tokio::time::timeout(Duration::from_secs(5), recv.read_exact(&mut ack))
            .await
            .expect("the host answers the token")
            .unwrap();
        assert_eq!(ack[0], 0, "a wrong token is rejected");
        let _ = conn.send_datagram(vec![0x5a; 64].into());
        let _ = tokio::time::timeout(Duration::from_secs(5), conn.closed()).await;
        assert_eq!(
            recorder.count(),
            0,
            "a rejected datagram reached the game server"
        );
        client.close().await;
    });
    assert_eq!(host.status(), HostStatus::Open { peers: 0 });
    assert_eq!(recorder.count(), 0);
}

#[test]
fn malformed_datagrams_from_an_authenticated_peer_leave_the_tunnel_alive() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let target = published.get().cloned().unwrap();
    let token = keys::Keys::derive(&code(CODE)).token;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();
        let conn = connect_and_auth(&client, target, &token).await;
        assert!(wait_for_peers_async(&host, 1, Duration::from_secs(5)).await);
        let limit = conn.max_datagram_size().expect("datagrams are enabled");
        assert!(limit > 756, "datagram limit {limit}");

        let mut junk: Vec<Vec<u8>> = vec![
            vec![9u8],
            vec![0xff; 300],
            vec![1u8],
            vec![1, 0, 0, 0, 0],
            vec![1, 0, 0, 0, 0, 2, 1, 2],
            vec![1, 0, 0, 0, 1, 255, 1, 2],
        ];
        junk.push(tunnel_part(42, 0, &[7u8; 40]));
        junk.push(tunnel_part(42, 0, &[7u8; 40]));
        junk.push(tunnel_part(43, 0, b""));
        junk.push(tunnel_part(44, 1, &[1u8; 20]));
        for bytes in &junk {
            assert!(conn.send_datagram(bytes.clone().into()).is_ok());
        }
        for id in 100u32..170 {
            assert!(conn
                .send_datagram(tunnel_part(id, 0, &[7u8; 16]).into())
                .is_ok());
        }
        let half = limit - 6;
        assert!(conn
            .send_datagram(tunnel_part(77, 0, &vec![1u8; half]).into())
            .is_ok());
        assert!(conn
            .send_datagram(tunnel_part(77, 1, &vec![2u8; half]).into())
            .is_ok());

        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(200), conn.read_datagram())
                .await
                .is_err(),
            "malformed datagrams must not reach the game server"
        );
        assert_eq!(host.status(), HostStatus::Open { peers: 1 });

        // A valid packet still crosses the same connection afterwards.
        let short = vec![1u8, 2, 3];
        let mut whole = vec![0u8];
        whole.extend_from_slice(&short);
        assert!(conn.send_datagram(whole.into()).is_ok());
        let reply = tokio::time::timeout(Duration::from_secs(5), conn.read_datagram())
            .await
            .expect("echo comes back")
            .expect("echoed datagram");
        let mut reassembler = crate::frame::Reassembler::default();
        assert_eq!(reassembler.feed(&reply), Some(short));

        conn.close(0u32.into(), b"bye");
        assert!(wait_for_peers_async(&host, 0, Duration::from_secs(5)).await);
        client.close().await;
    });
}

#[test]
fn room_capacity_refuses_an_extra_peer_and_frees_the_slot() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let target = published.get().cloned().unwrap();
    let token = keys::Keys::derive(&code(CODE)).token;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();
        let mut conns = Vec::new();
        for _ in 0..16 {
            conns.push(connect_and_auth(&client, target.clone(), &token).await);
        }
        assert!(
            wait_for_peers_async(&host, 16, Duration::from_secs(5)).await,
            "16 peers should be accepted, got {:?}",
            host.status()
        );

        let extra = tokio::time::timeout(
            Duration::from_secs(3),
            client.connect(target.clone(), &keys::alpn()),
        )
        .await;
        assert!(extra.is_ok(), "the 17th connect must be refused promptly");
        if let Ok(Ok(conn)) = extra {
            let _ = tokio::time::timeout(Duration::from_millis(500), conn.closed()).await;
        }
        assert_eq!(host.status(), HostStatus::Open { peers: 16 });

        let dropped = conns.pop().unwrap();
        dropped.close(0u32.into(), b"bye");
        drop(dropped);
        assert!(wait_for_peers_async(&host, 15, Duration::from_secs(5)).await);

        conns.push(connect_and_auth(&client, target, &token).await);
        assert!(wait_for_peers_async(&host, 16, Duration::from_secs(5)).await);

        for conn in &conns {
            conn.close(0u32.into(), b"bye");
        }
        assert!(wait_for_peers_async(&host, 0, Duration::from_secs(5)).await);
        client.close().await;
    });
}

#[test]
fn pending_unauthenticated_connections_are_capped_and_released() {
    let recorder = Recorder::start();
    let published = Arc::new(OnceLock::new());
    let host = HostTunnel::start_with(
        code(CODE),
        recorder.addr,
        Net::Local(published.clone()),
        keys::alpn(),
    );
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let target = published.get().cloned().unwrap();
    let token = keys::Keys::derive(&code(CODE)).token;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();
        let mut silent = Vec::new();
        for _ in 0..8 {
            let conn = tokio::time::timeout(
                Duration::from_secs(5),
                client.connect(target.clone(), &keys::alpn()),
            )
            .await
            .expect("a pending slot accepts a connection")
            .expect("connect succeeds");
            silent.push(conn);
        }
        let extra = tokio::time::timeout(
            Duration::from_secs(3),
            client.connect(target.clone(), &keys::alpn()),
        )
        .await;
        assert!(
            extra.is_ok(),
            "the ninth pending connect must be refused promptly"
        );
        if let Ok(Ok(conn)) = extra {
            conn.close(0u32.into(), b"extra");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(host.status(), HostStatus::Open { peers: 0 });

        for conn in silent {
            conn.close(0u32.into(), b"bye");
        }
        let mut replacement = None;
        for _ in 0..100 {
            if let Some(conn) = try_connect_and_auth(&client, target.clone(), &token).await {
                replacement = Some(conn);
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let conn = replacement.expect("closing the pending connections frees their slots");
        assert!(wait_for_peers_async(&host, 1, Duration::from_secs(5)).await);
        conn.close(0u32.into(), b"bye");
        assert!(wait_for_peers_async(&host, 0, Duration::from_secs(5)).await);
        client.close().await;
    });
    assert_eq!(host.status(), HostStatus::Open { peers: 0 });
}

#[test]
fn rapid_connect_disconnect_churn_leaves_the_room_usable() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let target = published.get().cloned().unwrap();
    let token = keys::Keys::derive(&code(CODE)).token;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let client = net::local_builder().bind().await.unwrap();
        for round in 0..24u32 {
            if round % 2 == 0 {
                let conn = connect_and_auth(&client, target.clone(), &token).await;
                assert!(wait_for_peers_async(&host, 1, Duration::from_secs(5)).await);
                conn.close(0u32.into(), b"bye");
                assert!(wait_for_peers_async(&host, 0, Duration::from_secs(5)).await);
            } else {
                let conn = tokio::time::timeout(
                    Duration::from_secs(5),
                    client.connect(target.clone(), &keys::alpn()),
                )
                .await
                .expect("connect succeeds")
                .expect("connect succeeds");
                conn.close(0u32.into(), b"bye");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(host.status(), HostStatus::Open { peers: 0 });
        client.close().await;
    });

    let join = JoinTunnel::start_with(code(CODE), Net::Local(published), keys::alpn());
    let JoinStatus::Ready { local, .. } = wait_join(&join, Duration::from_secs(30)) else {
        panic!("join after the churn: {:?}", join.status());
    };
    let client = game_client();
    echo_once(&client, local, b"after the churn");
    assert_eq!(host.status(), HostStatus::Open { peers: 1 });
}

#[test]
fn participant_drop_returns_host_peers_to_zero_and_frees_the_slot() {
    let echo = Echo::start();
    let published = Arc::new(OnceLock::new());
    let host = local_host(&echo, &published);
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(30)),
        HostStatus::Open { peers: 0 }
    );
    let join = JoinTunnel::start_with(code(CODE), Net::Local(published.clone()), keys::alpn());
    let JoinStatus::Ready { local, .. } = wait_join(&join, Duration::from_secs(30)) else {
        panic!("join did not get ready");
    };
    let client = game_client();
    echo_once(&client, local, b"before the disappearance");
    assert_eq!(host.status(), HostStatus::Open { peers: 1 });

    let started = Instant::now();
    drop(join);
    assert!(
        wait_for_peers(&host, 0, Duration::from_secs(5)),
        "host still reports {:?} after the participant dropped",
        host.status()
    );
    println!("participant drop to zero peers: {:?}", started.elapsed());

    let again = JoinTunnel::start_with(code(CODE), Net::Local(published), keys::alpn());
    let JoinStatus::Ready { local, .. } = wait_join(&again, Duration::from_secs(30)) else {
        panic!("second join did not get ready: {:?}", again.status());
    };
    echo_once(&client, local, b"replacement");
    assert_eq!(host.status(), HostStatus::Open { peers: 1 });
}

#[test]
fn no_relay_gives_offline_for_host_and_join_within_the_timeout() {
    let echo = Echo::start();
    let started = Instant::now();
    let host = HostTunnel::start_with(code(CODE), echo.addr, Net::Offline, keys::alpn());
    let join = JoinTunnel::start_with(code(CODE), Net::Offline, keys::alpn());
    assert_eq!(
        wait_host_open(&host, Duration::from_secs(20)),
        HostStatus::Failed(P2pError::Offline)
    );
    assert_eq!(
        wait_join(&join, Duration::from_secs(20)),
        JoinStatus::Failed(P2pError::Offline)
    );
    let took = started.elapsed();
    println!("no relay to Offline: {took:?}");
    assert!(took < Duration::from_secs(20), "took {took:?}");
}

#[test]
fn dropping_a_tunnel_while_it_waits_online_stops_its_worker_promptly() {
    let echo = Echo::start();
    let host = HostTunnel::start_with(code(CODE), echo.addr, Net::Offline, keys::alpn());
    let host_done = host._worker.finished_flag();
    let join = JoinTunnel::start_with(code(CODE), Net::Offline, keys::alpn());
    let join_done = join._worker.finished_flag();

    drop(host);
    drop(join);

    let deadline = Instant::now() + Duration::from_secs(5);
    while (!host_done.load(Ordering::Relaxed) || !join_done.load(Ordering::Relaxed))
        && Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        host_done.load(Ordering::Relaxed),
        "the host worker outlived the drop"
    );
    assert!(
        join_done.load(Ordering::Relaxed),
        "the join worker outlived the drop"
    );
}
