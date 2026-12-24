// 시작 메뉴와 방 화면의 흐름을 정하는 순수 상태 기계 (네트워크 함수를 직접 부르지 않는다)
use super::{
    notice,
    rules::{clean_nickname, room_code_complete, room_code_text},
};
use bevy_garage_net_client::NetStatus;
use bevy_garage_p2p::{HostStatus, JoinStatus, P2pError, RoomCode};
use std::net::SocketAddr;

/// What this PC is in the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Solo,
    Host,
    Guest,
}

/// What the connecting screen is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Hosting,
    Finding,
    Joining,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Start,
    Join,
    Connecting(Step),
    Room,
    Playing,
    Paused,
}

/// Something that happened: a button press, or a result from the network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    PickSolo,
    PickHost {
        name: String,
    },
    PickJoin {
        name: String,
    },
    SubmitJoin {
        code: String,
    },
    Cancel,
    StartGame,
    Pause,
    Resume,
    LeaveGame,
    Quit,
    ServerStarted {
        addr: SocketAddr,
        code: RoomCode,
    },
    ServerFailed(String),
    ServerStopped,
    /// Players in the host's room now, the host included.
    Players(usize),
    Room(HostStatus),
    Join(JoinStatus),
    Net(NetStatus),
}

/// Work the flow asks the executor to do. The flow itself does no I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    StartServer,
    OpenRoom(RoomCode),
    JoinRoom(String),
    Connect {
        server: SocketAddr,
        name: String,
    },
    /// Send `NetCommand::Disconnect`, then drop the tunnel and the server.
    Leave,
    /// English detail for the log only.
    Log(String),
    Quit,
}

#[derive(Clone, Debug)]
pub struct Flow {
    pub screen: Screen,
    pub role: Role,
    /// Korean reason shown on the start screen, when the last attempt failed.
    pub notice: Option<String>,
    /// The room code, host only.
    pub room_code: Option<RoomCode>,
    /// Players connected, the host included.
    pub players: usize,
    name: String,
    server: Option<SocketAddr>,
}

impl Default for Flow {
    fn default() -> Self {
        Self::new()
    }
}

impl Flow {
    pub fn new() -> Self {
        Self {
            screen: Screen::Start,
            role: Role::Solo,
            notice: None,
            room_code: None,
            players: 0,
            name: String::new(),
            server: None,
        }
    }

    /// Puts the flow on a screen without any network work. Only the screenshot tool uses it.
    #[cfg(debug_assertions)]
    pub fn show(
        &mut self,
        screen: Screen,
        role: Role,
        players: usize,
        room_code: Option<RoomCode>,
    ) {
        self.screen = screen;
        self.role = role;
        self.players = players;
        self.room_code = room_code;
    }

    /// Applies one event and returns the work to do. Events that do not fit the
    /// current screen are ignored, so a late result cannot move the flow.
    pub fn step(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::PickSolo if self.screen == Screen::Start => {
                self.enter(Screen::Playing, Role::Solo);
                Vec::new()
            }
            Event::PickHost { name } if self.screen == Screen::Start => match clean_nickname(&name)
            {
                Ok(name) => {
                    self.name = name;
                    self.enter(Screen::Connecting(Step::Hosting), Role::Host);
                    vec![Effect::StartServer]
                }
                Err(problem) => {
                    self.notice = Some(problem.to_string());
                    Vec::new()
                }
            },
            Event::PickJoin { name } if self.screen == Screen::Start => match clean_nickname(&name)
            {
                Ok(name) => {
                    self.name = name;
                    self.enter(Screen::Join, Role::Solo);
                    Vec::new()
                }
                Err(problem) => {
                    self.notice = Some(problem.to_string());
                    Vec::new()
                }
            },
            Event::SubmitJoin { code } if self.screen == Screen::Join => {
                let text = room_code_text(&code);
                if !room_code_complete(&text) {
                    self.notice = Some(notice::CODE_INCOMPLETE.to_string());
                    return Vec::new();
                }
                self.enter(Screen::Connecting(Step::Finding), Role::Guest);
                vec![Effect::JoinRoom(text)]
            }
            Event::Cancel => match self.screen {
                Screen::Join => {
                    self.screen = Screen::Start;
                    Vec::new()
                }
                Screen::Connecting(_) => self.go_start(None),
                _ => Vec::new(),
            },
            Event::ServerStarted { addr, code }
                if self.screen == Screen::Connecting(Step::Hosting) =>
            {
                self.server = Some(addr);
                self.room_code = Some(code.clone());
                vec![Effect::OpenRoom(code)]
            }
            Event::ServerFailed(detail) if self.screen == Screen::Connecting(Step::Hosting) => {
                self.fail(notice::ROOM_OPEN_FAILED, detail)
            }
            Event::ServerStopped if self.role == Role::Host && self.screen != Screen::Start => {
                self.fail(notice::ROOM_CLOSED, "local server stopped".to_string())
            }
            Event::Players(count) if self.role == Role::Host && self.screen != Screen::Start => {
                self.players = count;
                Vec::new()
            }
            Event::Room(HostStatus::Open { .. })
                if self.screen == Screen::Connecting(Step::Hosting) =>
            {
                match self.server {
                    Some(server) => {
                        self.screen = Screen::Room;
                        vec![Effect::Connect {
                            server,
                            name: self.name.clone(),
                        }]
                    }
                    None => Vec::new(),
                }
            }
            Event::Room(HostStatus::Failed(error))
                if self.role == Role::Host && self.screen != Screen::Start =>
            {
                self.fail_p2p(error)
            }
            Event::Join(JoinStatus::Ready { local, .. })
                if self.screen == Screen::Connecting(Step::Finding) =>
            {
                self.screen = Screen::Connecting(Step::Joining);
                vec![Effect::Connect {
                    server: local,
                    name: self.name.clone(),
                }]
            }
            Event::Join(JoinStatus::Failed(error))
                if self.role == Role::Guest && self.screen != Screen::Start =>
            {
                self.fail_p2p(error)
            }
            Event::StartGame if self.screen == Screen::Room => {
                self.screen = Screen::Playing;
                Vec::new()
            }
            Event::Pause if self.screen == Screen::Playing => {
                self.screen = Screen::Paused;
                Vec::new()
            }
            Event::Resume if self.screen == Screen::Paused => {
                self.screen = Screen::Playing;
                Vec::new()
            }
            Event::LeaveGame if self.screen == Screen::Paused => self.go_start(None),
            Event::Quit if self.screen == Screen::Paused => {
                let mut effects = self.leave();
                effects.push(Effect::Quit);
                effects
            }
            Event::Net(status) => self.net(status),
            _ => Vec::new(),
        }
    }

    fn net(&mut self, status: NetStatus) -> Vec<Effect> {
        if self.screen == Screen::Start {
            return Vec::new();
        }
        match status {
            NetStatus::Connected { players } => {
                self.players = players;
                if self.screen == Screen::Connecting(Step::Joining) {
                    self.screen = Screen::Playing;
                }
                Vec::new()
            }
            NetStatus::Lost(detail) => self.fail(notice::CONNECTION_LOST, detail),
            NetStatus::Offline | NetStatus::Connecting => Vec::new(),
        }
    }

    fn enter(&mut self, screen: Screen, role: Role) {
        self.screen = screen;
        self.role = role;
        self.notice = None;
    }

    /// Resets everything network-related. Returns `Leave` only when a network role was set.
    fn leave(&mut self) -> Vec<Effect> {
        let effects = if self.role == Role::Solo {
            Vec::new()
        } else {
            vec![Effect::Leave]
        };
        self.role = Role::Solo;
        self.room_code = None;
        self.server = None;
        self.players = 0;
        effects
    }

    fn go_start(&mut self, notice: Option<&str>) -> Vec<Effect> {
        let effects = self.leave();
        self.screen = Screen::Start;
        self.notice = notice.map(str::to_string);
        effects
    }

    fn fail(&mut self, notice: &str, detail: String) -> Vec<Effect> {
        let mut effects = vec![Effect::Log(detail)];
        effects.extend(self.go_start(Some(notice)));
        effects
    }

    fn fail_p2p(&mut self, error: P2pError) -> Vec<Effect> {
        let detail = format!("{error:?}");
        self.fail(notice::p2p(&error), detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_garage_p2p::Path;

    fn addr() -> SocketAddr {
        "127.0.0.1:4000".parse().unwrap()
    }

    fn code() -> RoomCode {
        RoomCode::generate()
    }

    fn name() -> String {
        "차고지기".to_string()
    }

    /// A host that has its room open and is on the room screen.
    fn hosting_room() -> Flow {
        let mut flow = Flow::new();
        flow.step(Event::PickHost { name: name() });
        flow.step(Event::ServerStarted {
            addr: addr(),
            code: code(),
        });
        flow.step(Event::Room(HostStatus::Open { peers: 0 }));
        flow
    }

    /// A guest that is in the game after a successful join.
    fn guest_playing() -> Flow {
        let mut flow = Flow::new();
        flow.step(Event::PickJoin { name: name() });
        flow.step(Event::SubmitJoin {
            code: "abcdefghijkl".to_string(),
        });
        flow.step(Event::Join(JoinStatus::Ready {
            local: addr(),
            path: Path::Direct,
        }));
        flow.step(Event::Net(NetStatus::Connected { players: 2 }));
        flow
    }

    #[test]
    fn solo_enters_the_game_without_network_work() {
        let mut flow = Flow::new();
        assert!(flow.step(Event::PickSolo).is_empty());
        assert_eq!(flow.screen, Screen::Playing);
        assert_eq!(flow.role, Role::Solo);
    }

    #[test]
    fn empty_nickname_blocks_host_and_join() {
        let mut flow = Flow::new();
        assert!(flow
            .step(Event::PickHost {
                name: "  ".to_string()
            })
            .is_empty());
        assert_eq!(flow.screen, Screen::Start);
        assert!(flow.notice.is_some());
        assert!(flow
            .step(Event::PickJoin {
                name: String::new()
            })
            .is_empty());
        assert_eq!(flow.screen, Screen::Start);
    }

    #[test]
    fn host_path_opens_room_then_connects() {
        let mut flow = Flow::new();
        assert_eq!(
            flow.step(Event::PickHost { name: name() }),
            vec![Effect::StartServer]
        );
        assert_eq!(flow.screen, Screen::Connecting(Step::Hosting));
        let room = code();
        assert_eq!(
            flow.step(Event::ServerStarted {
                addr: addr(),
                code: room.clone()
            }),
            vec![Effect::OpenRoom(room)]
        );
        assert_eq!(
            flow.step(Event::Room(HostStatus::Open { peers: 0 })),
            vec![Effect::Connect {
                server: addr(),
                name: name()
            }]
        );
        assert_eq!(flow.screen, Screen::Room);
        flow.step(Event::StartGame);
        assert_eq!(flow.screen, Screen::Playing);
        assert_eq!(flow.role, Role::Host);
    }

    #[test]
    fn join_path_finds_connects_and_plays() {
        let mut flow = Flow::new();
        flow.step(Event::PickJoin { name: name() });
        assert_eq!(flow.screen, Screen::Join);
        assert_eq!(
            flow.step(Event::SubmitJoin {
                code: "abcdefghijkl".to_string()
            }),
            vec![Effect::JoinRoom("ABCD-EFGH-IJKL".to_string())]
        );
        assert_eq!(flow.screen, Screen::Connecting(Step::Finding));
        assert_eq!(
            flow.step(Event::Join(JoinStatus::Ready {
                local: addr(),
                path: Path::Relay
            })),
            vec![Effect::Connect {
                server: addr(),
                name: name()
            }]
        );
        assert_eq!(flow.screen, Screen::Connecting(Step::Joining));
        assert!(flow
            .step(Event::Net(NetStatus::Connected { players: 3 }))
            .is_empty());
        assert_eq!(flow.screen, Screen::Playing);
        assert_eq!(flow.players, 3);
    }

    #[test]
    fn incomplete_code_stays_on_join_screen() {
        let mut flow = Flow::new();
        flow.step(Event::PickJoin { name: name() });
        assert!(flow
            .step(Event::SubmitJoin {
                code: "ABC".to_string()
            })
            .is_empty());
        assert_eq!(flow.screen, Screen::Join);
        assert!(flow.notice.is_some());
    }

    #[test]
    fn second_press_while_connecting_is_ignored() {
        let mut flow = Flow::new();
        assert_eq!(
            flow.step(Event::PickHost { name: name() }),
            vec![Effect::StartServer]
        );
        assert!(flow.step(Event::PickHost { name: name() }).is_empty());
        assert!(flow.step(Event::PickSolo).is_empty());
        assert_eq!(flow.screen, Screen::Connecting(Step::Hosting));
    }

    #[test]
    fn second_press_on_pause_resume_is_ignored() {
        let mut flow = Flow::new();
        flow.step(Event::PickSolo);
        flow.step(Event::Pause);
        flow.step(Event::Pause);
        assert_eq!(flow.screen, Screen::Paused);
        flow.step(Event::Resume);
        flow.step(Event::Resume);
        assert_eq!(flow.screen, Screen::Playing);
    }

    #[test]
    fn cancel_while_connecting_returns_to_start_and_leaves() {
        let mut flow = Flow::new();
        flow.step(Event::PickJoin { name: name() });
        flow.step(Event::SubmitJoin {
            code: "abcdefghijkl".to_string(),
        });
        assert_eq!(flow.step(Event::Cancel), vec![Effect::Leave]);
        assert_eq!(flow.screen, Screen::Start);
        assert_eq!(flow.role, Role::Solo);
        assert!(flow.notice.is_none());
    }

    #[test]
    fn cancel_on_join_screen_only_goes_back() {
        let mut flow = Flow::new();
        flow.step(Event::PickJoin { name: name() });
        assert!(flow.step(Event::Cancel).is_empty());
        assert_eq!(flow.screen, Screen::Start);
    }

    #[test]
    fn every_failure_returns_to_start_with_a_notice() {
        let p2p_errors = [
            P2pError::Offline,
            P2pError::RoomNotFound,
            P2pError::Rejected,
            P2pError::VersionMismatch,
            P2pError::Lost,
            P2pError::Other("detail".to_string()),
        ];
        for error in p2p_errors {
            let mut host = hosting_room();
            let fx = host.step(Event::Room(HostStatus::Failed(error.clone())));
            assert_eq!(host.screen, Screen::Start, "{error:?}");
            assert!(host.notice.is_some(), "{error:?}");
            assert!(fx.contains(&Effect::Leave), "{error:?}");

            let mut guest = guest_playing();
            guest.step(Event::Join(JoinStatus::Failed(error.clone())));
            assert_eq!(guest.screen, Screen::Start, "{error:?}");
            assert!(guest.notice.is_some(), "{error:?}");
        }

        let mut server_failed = Flow::new();
        server_failed.step(Event::PickHost { name: name() });
        let fx = server_failed.step(Event::ServerFailed("bind failed".to_string()));
        assert_eq!(server_failed.screen, Screen::Start);
        assert!(fx.contains(&Effect::Leave));
        assert!(fx.contains(&Effect::Log("bind failed".to_string())));

        let mut lost = guest_playing();
        let fx = lost.step(Event::Net(NetStatus::Lost("timeout".to_string())));
        assert_eq!(lost.screen, Screen::Start);
        assert_eq!(fx, vec![Effect::Log("timeout".to_string()), Effect::Leave]);

        let mut closed = hosting_room();
        closed.step(Event::StartGame);
        let fx = closed.step(Event::ServerStopped);
        assert_eq!(closed.screen, Screen::Start);
        assert!(fx.contains(&Effect::Leave));
        assert!(closed.notice.is_some());
    }

    #[test]
    fn late_results_on_start_screen_change_nothing() {
        let mut flow = Flow::new();
        assert!(flow
            .step(Event::Room(HostStatus::Open { peers: 1 }))
            .is_empty());
        assert!(flow.step(Event::ServerStopped).is_empty());
        assert!(flow
            .step(Event::Net(NetStatus::Connected { players: 5 }))
            .is_empty());
        assert!(flow
            .step(Event::Join(JoinStatus::Failed(P2pError::Lost)))
            .is_empty());
        assert_eq!(flow.screen, Screen::Start);
        assert!(flow.notice.is_none());
        assert_eq!(flow.players, 0);
    }

    #[test]
    fn host_count_follows_the_server() {
        let mut flow = hosting_room();
        assert!(flow.step(Event::Players(2)).is_empty());
        assert_eq!(flow.players, 2);
        flow.step(Event::Players(1));
        assert_eq!(flow.players, 1);
        let mut guest = guest_playing();
        guest.step(Event::Players(5));
        assert_eq!(guest.players, 2);
    }

    #[test]
    fn pause_menu_leaves_room_or_goes_to_start_when_solo() {
        let mut solo = Flow::new();
        solo.step(Event::PickSolo);
        solo.step(Event::Pause);
        assert!(solo.step(Event::LeaveGame).is_empty());
        assert_eq!(solo.screen, Screen::Start);

        let mut host = hosting_room();
        host.step(Event::StartGame);
        host.step(Event::Pause);
        assert_eq!(host.step(Event::LeaveGame), vec![Effect::Leave]);
        assert_eq!(host.screen, Screen::Start);
        assert!(host.room_code.is_none());
    }

    #[test]
    fn quit_from_pause_leaves_then_quits() {
        let mut solo = Flow::new();
        solo.step(Event::PickSolo);
        solo.step(Event::Pause);
        assert_eq!(solo.step(Event::Quit), vec![Effect::Quit]);

        let mut guest = guest_playing();
        guest.step(Event::Pause);
        assert_eq!(guest.step(Event::Quit), vec![Effect::Leave, Effect::Quit]);
    }

    #[test]
    fn cancel_during_play_does_nothing() {
        let mut flow = guest_playing();
        assert!(flow.step(Event::Cancel).is_empty());
        assert_eq!(flow.screen, Screen::Playing);
    }
}
