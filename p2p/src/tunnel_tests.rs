// 한 PC 안에서 직접 주소로 두 통로를 잇는 통합 시험과, 실제 인터넷을 쓰는 #[ignore] 시험
use std::{
    net::{SocketAddr, UdpSocket},
    sync::{
        atomic::{AtomicBool, Ordering},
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
