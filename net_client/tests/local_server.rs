// 내장 서버와 게임 클라이언트를 한 프로세스에서 돌려 접속·끊기·재접속·서버 종료를 검증하는 시험
use std::thread;
use std::time::{Duration, Instant};

use bevy::ecs::resource::IsResource;
use bevy::prelude::*;
use bevy_garage_car::{Car, Player};
use bevy_garage_net::Body;
use bevy_garage_net_client::{NetClientPlugin, NetCommand, NetStatus, RemotePlayer};
use bevy_garage_server::LocalServer;
use bevy_garage_world::{FootCharacter, ParkedCar};

fn client_app() -> App {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(NetClientPlugin { connect: None });
    app.world_mut().spawn((
        Player,
        FootCharacter,
        Transform::from_xyz(3.0, 0.9, -4.0),
    ));
    app
}

fn status(app: &App) -> NetStatus {
    app.world().resource::<NetStatus>().clone()
}

fn remote_players(app: &mut App) -> Vec<RemotePlayer> {
    let world = app.world_mut();
    let mut query = world.query::<&RemotePlayer>();
    let mut found: Vec<RemotePlayer> = query.iter(world).copied().collect();
    found.sort_by_key(|player| player.id);
    found
}

/// Live entities except resource holders. Bevy keeps one entity per resource type
/// after its first insert, so `NetConnection` would count once a client had connected.
fn entity_count(app: &mut App) -> usize {
    let world = app.world_mut();
    let mut query = world.query_filtered::<Entity, Without<IsResource>>();
    query.iter(world).count()
}

fn parked_count(app: &mut App) -> usize {
    let world = app.world_mut();
    let mut query = world.query_filtered::<Entity, With<ParkedCar>>();
    query.iter(world).count()
}

fn settle(a: &mut App, b: &mut App, duration: Duration) {
    let end = Instant::now() + duration;
    while Instant::now() < end {
        a.update();
        b.update();
        thread::sleep(Duration::from_millis(4));
    }
}

fn update_until(
    a: &mut App,
    b: &mut App,
    timeout: Duration,
    mut condition: impl FnMut(&mut App, &mut App) -> bool,
    what: &str,
) {
    let deadline = Instant::now() + timeout;
    loop {
        a.update();
        b.update();
        if condition(a, b) {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(4));
    }
}

fn wait_single(
    app: &mut App,
    timeout: Duration,
    mut condition: impl FnMut(&mut App) -> bool,
    what: &str,
) {
    let deadline = Instant::now() + timeout;
    loop {
        app.update();
        if condition(app) {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(4));
    }
}

#[test]
fn two_clients_connect_disconnect_reconnect_and_lose_server() {
    let server = LocalServer::start(4).expect("local server starts");
    let addr = server.addr();
    let mut a = client_app();
    let mut b = client_app();

    a.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Alice".to_string(),
    });
    b.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Bob".to_string(),
    });
    a.update();
    b.update();
    assert_eq!(status(&a), NetStatus::Connecting);
    assert_eq!(status(&b), NetStatus::Connecting);

    update_until(
        &mut a,
        &mut b,
        Duration::from_secs(10),
        |a, b| {
            status(a) == NetStatus::Connected { players: 2 }
                && status(b) == NetStatus::Connected { players: 2 }
                && server.player_count() == 2
        },
        "both clients connected",
    );

    update_until(
        &mut a,
        &mut b,
        Duration::from_secs(10),
        |a, b| remote_players(a).len() == 1 && remote_players(b).len() == 1,
        "clients see each other",
    );
    let a_sees = remote_players(&mut a);
    let b_sees = remote_players(&mut b);
    assert_eq!(a_sees.len(), 1);
    assert_eq!(b_sees.len(), 1);
    assert_eq!(a_sees[0].body, Body::Foot);
    assert_eq!(b_sees[0].body, Body::Foot);
    assert_ne!(a_sees[0].id, b_sees[0].id);

    // Connect while connected leaves the old session first and starts a new one.
    let previous_b_id = a_sees[0].id;
    b.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Bob2".to_string(),
    });
    b.update();
    assert_eq!(status(&b), NetStatus::Connecting);
    update_until(
        &mut a,
        &mut b,
        Duration::from_secs(10),
        |a, b| {
            let seen = remote_players(a);
            status(a) == NetStatus::Connected { players: 2 }
                && status(b) == NetStatus::Connected { players: 2 }
                && seen.len() == 1
                && seen[0].id != previous_b_id
                && remote_players(b).len() == 1
                && server.player_count() == 2
        },
        "client reconnected while connected",
    );

    // One client leaves: the server frees its player and the other stops seeing it.
    b.world_mut().write_message(NetCommand::Disconnect);
    b.update();
    assert_eq!(status(&b), NetStatus::Offline);
    update_until(
        &mut a,
        &mut b,
        Duration::from_secs(10),
        |a, b| {
            status(a) == NetStatus::Connected { players: 1 }
                && status(b) == NetStatus::Offline
                && remote_players(a).is_empty()
                && remote_players(b).is_empty()
                && server.player_count() == 1
        },
        "one client left",
    );

    // The same app joins again.
    b.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Bob".to_string(),
    });
    update_until(
        &mut a,
        &mut b,
        Duration::from_secs(10),
        |a, b| {
            status(a) == NetStatus::Connected { players: 2 }
                && status(b) == NetStatus::Connected { players: 2 }
                && remote_players(a).len() == 1
                && remote_players(b).len() == 1
                && server.player_count() == 2
        },
        "client joined again",
    );

    // Dropping the server leaves both clients in single player with Lost.
    drop(server);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        a.update();
        b.update();
        if matches!(status(&a), NetStatus::Lost(_)) && matches!(status(&b), NetStatus::Lost(_)) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "clients did not report Lost: {:?} {:?}",
            status(&a),
            status(&b)
        );
        thread::sleep(Duration::from_millis(4));
    }
    for app in [&a, &b] {
        match status(app) {
            NetStatus::Lost(reason) => {
                assert!(!reason.is_empty());
                assert!(reason.is_ascii(), "Lost reason must be English: {reason}");
            }
            other => panic!("expected Lost, got {other:?}"),
        }
    }
    assert!(remote_players(&mut a).is_empty());
    assert!(remote_players(&mut b).is_empty());
}

#[test]
fn five_connect_disconnect_cycles_leave_no_extra_entities() {
    let server = LocalServer::start(4).expect("local server starts");
    let addr = server.addr();
    let mut stay = client_app();
    let mut cyclic = client_app();
    let stay_baseline = entity_count(&mut stay);
    let cyclic_baseline = entity_count(&mut cyclic);

    stay.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Stay".to_string(),
    });
    wait_single(
        &mut stay,
        Duration::from_secs(10),
        |app| status(app) == NetStatus::Connected { players: 1 } && server.player_count() == 1,
        "stay client connected",
    );

    for cycle in 0..5 {
        cyclic.world_mut().write_message(NetCommand::Connect {
            server: addr,
            name: format!("Cycle{cycle}"),
        });
        update_until(
            &mut stay,
            &mut cyclic,
            Duration::from_secs(10),
            |stay, cyclic| {
                status(stay) == NetStatus::Connected { players: 2 }
                    && status(cyclic) == NetStatus::Connected { players: 2 }
                    && remote_players(stay).len() == 1
                    && remote_players(cyclic).len() == 1
                    && server.player_count() == 2
            },
            "cyclic client joined",
        );
        let end = Instant::now() + Duration::from_millis(120);
        while Instant::now() < end {
            stay.update();
            cyclic.update();
            thread::sleep(Duration::from_millis(4));
        }
        assert!(
            entity_count(&mut cyclic) > cyclic_baseline,
            "cycle {cycle}: the remote player visual should add entities"
        );

        cyclic.world_mut().write_message(NetCommand::Disconnect);
        cyclic.update();
        assert_eq!(status(&cyclic), NetStatus::Offline);
        update_until(
            &mut stay,
            &mut cyclic,
            Duration::from_secs(10),
            |stay, cyclic| {
                status(stay) == NetStatus::Connected { players: 1 }
                    && status(cyclic) == NetStatus::Offline
                    && remote_players(stay).is_empty()
                    && remote_players(cyclic).is_empty()
                    && server.player_count() == 1
            },
            "cyclic client left",
        );
        // Flush any deferred despawns before counting.
        stay.update();
        cyclic.update();
        assert_eq!(
            entity_count(&mut stay),
            stay_baseline,
            "cycle {cycle}: stay client kept entities"
        );
        assert_eq!(
            entity_count(&mut cyclic),
            cyclic_baseline,
            "cycle {cycle}: cyclic client kept entities"
        );
    }
    drop(server);
}

#[test]
fn plugin_with_startup_connect_joins_server() {
    let server = LocalServer::start(4).expect("local server starts");
    let addr = server.addr();
    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(NetClientPlugin {
            connect: Some((addr, "Startup".to_string())),
        });
    app.world_mut().spawn((
        Player,
        FootCharacter,
        Transform::from_xyz(-3.0, 0.9, 2.0),
    ));

    wait_single(
        &mut app,
        Duration::from_secs(10),
        |app| status(app) == NetStatus::Connected { players: 1 } && server.player_count() == 1,
        "startup connect",
    );
    drop(server);
}

#[test]
fn registered_parked_car_is_not_duplicated_across_reconnect() {
    let server = LocalServer::start(4).expect("local server starts");
    let addr = server.addr();
    let mut owner = client_app();
    let mut watcher = client_app();

    owner.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Owner".to_string(),
    });
    watcher.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Watcher".to_string(),
    });
    update_until(
        &mut owner,
        &mut watcher,
        Duration::from_secs(10),
        |o, w| {
            status(o) == NetStatus::Connected { players: 2 }
                && status(w) == NetStatus::Connected { players: 2 }
        },
        "both clients connected",
    );
    // The server accepts a park request only after it has the owner's state.
    settle(&mut owner, &mut watcher, Duration::from_millis(400));

    // A car next to the owner's foot position, parked on the local client.
    owner.world_mut().spawn((
        Car::default(),
        Transform::from_xyz(5.0, 0.5, -4.0),
        ParkedCar::new(None),
    ));
    update_until(
        &mut owner,
        &mut watcher,
        Duration::from_secs(10),
        |o, w| parked_count(o) == 1 && parked_count(w) == 1,
        "watcher sees the registered car",
    );

    // Leaving drops the owner's copy; the server keeps the car for the watcher.
    owner.world_mut().write_message(NetCommand::Disconnect);
    owner.update();
    update_until(
        &mut owner,
        &mut watcher,
        Duration::from_secs(10),
        |o, w| parked_count(o) == 0 && parked_count(w) == 1,
        "owner dropped its copy",
    );

    // Rejoining brings the car back once, with no second copy on either side.
    owner.world_mut().write_message(NetCommand::Connect {
        server: addr,
        name: "Owner".to_string(),
    });
    update_until(
        &mut owner,
        &mut watcher,
        Duration::from_secs(10),
        |o, w| {
            status(o) == NetStatus::Connected { players: 2 }
                && parked_count(o) == 1
                && parked_count(w) == 1
        },
        "owner received its car back",
    );
    settle(&mut owner, &mut watcher, Duration::from_millis(300));
    assert_eq!(parked_count(&mut owner), 1, "owner has a duplicate parked car");
    assert_eq!(parked_count(&mut watcher), 1, "watcher has a duplicate parked car");
    drop(server);
}

#[test]
fn connect_to_a_silent_address_reports_lost() {
    // Bind a UDP port and drop it, so nothing answers the connection request.
    let silent = {
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("udp port");
        socket.local_addr().expect("local addr")
    };
    let mut app = client_app();
    app.world_mut().write_message(NetCommand::Connect {
        server: silent,
        name: "Lonely".to_string(),
    });
    wait_single(
        &mut app,
        Duration::from_secs(20),
        |app| matches!(status(app), NetStatus::Lost(_)),
        "the connection attempt to fail",
    );
    match status(&app) {
        NetStatus::Lost(reason) => {
            assert!(!reason.is_empty());
            assert!(reason.is_ascii(), "Lost reason must be English: {reason}");
        }
        other => panic!("expected Lost, got {other:?}"),
    }
    assert!(remote_players(&mut app).is_empty());
}
