// 상태 기계가 정한 일을 LocalServer·통로·NetCommand로 실행하고, 결과를 다시 상태 기계에 넣는다
use super::{
    flow::{Effect, Event},
    ui::UiRequest,
    Menu,
};
use bevy::{log::warn, prelude::*, window::WindowCloseRequested};
use bevy_garage_net_client::{NetCommand, NetStatus};
use bevy_garage_p2p::{HostStatus, HostTunnel, JoinStatus, JoinTunnel, P2pError, RoomCode};
use bevy_garage_server::local::LocalServer;
use std::{collections::VecDeque, str::FromStr};

/// Players allowed in one room, the host included.
const MAX_PLAYERS: usize = 16;
/// Frames the tunnels and the server stay open after `NetCommand::Disconnect`, so the
/// disconnect packet can reach the other PC before the sockets close.
const LEAVE_GRACE_FRAMES: u32 = 30;

/// Network objects the menu owns. A non-send resource, so tunnel types need not be `Sync`.
#[derive(Default)]
pub struct Network {
    server: Option<LocalServer>,
    host: Option<HostTunnel>,
    join: Option<JoinTunnel>,
    host_seen: Option<HostStatus>,
    join_seen: Option<JoinStatus>,
    players_seen: Option<usize>,
    /// Last status seen. Compared by value, because the client may write the same status every frame.
    net_seen: Option<NetStatus>,
    server_stop_reported: bool,
    /// Frames left before a left room is torn down.
    leaving: Option<u32>,
}

impl Network {
    /// Drops the tunnels before the server, and forgets what was reported.
    fn teardown(&mut self) {
        self.host = None;
        self.join = None;
        self.server = None;
        self.host_seen = None;
        self.join_seen = None;
        self.players_seen = None;
        self.server_stop_reported = false;
        self.leaving = None;
    }
}

/// Runs once per frame: applies menu requests, polls the network objects, and carries out
/// the effects the flow returns. Results come back as events in the same frame.
pub fn menu_flow_system(
    mut menu: ResMut<Menu>,
    mut requests: MessageReader<UiRequest>,
    mut network: NonSendMut<Network>,
    net_status: Option<Res<NetStatus>>,
    mut net_commands: Option<MessageWriter<NetCommand>>,
    mut exit: MessageWriter<AppExit>,
    mut closing: MessageReader<WindowCloseRequested>,
) {
    let mut queue: VecDeque<Event> = requests.read().map(|request| request.0.clone()).collect();
    queue.extend(poll(&mut network, net_status.as_ref()));
    if let Some(frames) = network.leaving {
        if frames == 0 {
            network.teardown();
        } else {
            network.leaving = Some(frames - 1);
        }
    }
    // Closing the window sends the same disconnect, but the app exits before a grace period.
    if closing.read().next().is_some() {
        if let Some(writer) = net_commands.as_mut() {
            writer.write(NetCommand::Disconnect);
        }
        network.teardown();
    }
    while let Some(event) = queue.pop_front() {
        for effect in menu.0.step(event) {
            run(
                effect,
                &mut network,
                &mut queue,
                &mut net_commands,
                &mut exit,
            );
        }
    }
}

/// Events for network changes since the last frame. Each change is reported once.
fn poll(network: &mut Network, net_status: Option<&Res<NetStatus>>) -> Vec<Event> {
    let mut events = Vec::new();
    if let Some(server) = &network.server {
        if !server.is_running() && !network.server_stop_reported {
            network.server_stop_reported = true;
            events.push(Event::ServerStopped);
        }
        let count = server.player_count();
        if network.players_seen != Some(count) {
            network.players_seen = Some(count);
            events.push(Event::Players(count));
        }
    }
    if let Some(host) = &network.host {
        let current = host.status();
        if network.host_seen.as_ref() != Some(&current) {
            network.host_seen = Some(current.clone());
            events.push(Event::Room(current));
        }
    }
    if let Some(join) = &network.join {
        let current = join.status();
        if network.join_seen.as_ref() != Some(&current) {
            network.join_seen = Some(current.clone());
            events.push(Event::Join(current));
        }
    }
    if let Some(status) = net_status {
        if network.net_seen.as_ref() != Some(&**status) {
            network.net_seen = Some((**status).clone());
            events.push(Event::Net((**status).clone()));
        }
    }
    events
}

fn run(
    effect: Effect,
    network: &mut Network,
    queue: &mut VecDeque<Event>,
    net_commands: &mut Option<MessageWriter<NetCommand>>,
    exit: &mut MessageWriter<AppExit>,
) {
    // A new room or join cannot wait for the grace period of the room that was left.
    if matches!(effect, Effect::StartServer | Effect::JoinRoom(_)) && network.leaving.is_some() {
        network.teardown();
    }
    match effect {
        Effect::StartServer => match LocalServer::start(MAX_PLAYERS) {
            Ok(server) => {
                let addr = server.addr();
                network.server = Some(server);
                queue.push_back(Event::ServerStarted {
                    addr,
                    code: RoomCode::generate(),
                });
            }
            Err(detail) => queue.push_back(Event::ServerFailed(detail)),
        },
        Effect::OpenRoom(code) => {
            if let Some(server) = &network.server {
                network.host_seen = None;
                network.host = Some(HostTunnel::start(code, server.addr()));
            }
        }
        Effect::JoinRoom(text) => match RoomCode::from_str(&text) {
            Ok(code) => {
                network.join_seen = None;
                network.join = Some(JoinTunnel::start(code));
            }
            Err(_) => queue.push_back(Event::Join(JoinStatus::Failed(P2pError::RoomNotFound))),
        },
        Effect::Connect { server, name } => match net_commands {
            Some(writer) => {
                writer.write(NetCommand::Connect { server, name });
            }
            None => warn!("net client is not installed, so the game cannot connect"),
        },
        Effect::Leave => {
            if let Some(writer) = net_commands {
                writer.write(NetCommand::Disconnect);
            }
            network.leaving = Some(LEAVE_GRACE_FRAMES);
        }
        Effect::Log(detail) => warn!("{detail}"),
        Effect::Quit => {
            network.teardown();
            exit.write(AppExit::Success);
        }
    }
}
