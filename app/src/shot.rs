// BEVY_GARAGE_SHOT_DIR가 있으면 메뉴 화면을 차례로 PNG로 남기고 끝내는 시험용 도구
use crate::menu::{
    flow::{Event, Role, Screen, Step},
    Drafts, Menu, MenuSet, UiRequest,
};
use crate::update::UpdateStatus;
use bevy::{
    log::warn,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::WindowResolution,
};
use bevy_garage_p2p::{JoinStatus, P2pError, RoomCode};
use std::{fs, path::PathBuf};

/// Frames to wait after each step, so the UI is laid out and the PNG is written.
const WAIT_FRAMES: u32 = 40;

/// One scripted step. Real flow events are used where the flow can reach the screen
/// without the network; `Show` puts the flow on a screen directly where it cannot.
#[derive(Clone)]
enum Shot {
    Draft {
        nickname: &'static str,
        code: &'static str,
    },
    Request(Event),
    Show {
        screen: Screen,
        role: Role,
        players: usize,
        room: bool,
    },
    Capture(&'static str),
}

fn script() -> Vec<Shot> {
    vec![
        Shot::Draft {
            nickname: "",
            code: "",
        },
        Shot::Capture("start-empty"),
        Shot::Draft {
            nickname: "차고지기",
            code: "",
        },
        Shot::Capture("start"),
        Shot::Request(Event::PickJoin {
            name: "차고지기".to_string(),
        }),
        Shot::Draft {
            nickname: "차고지기",
            code: "abcdefghijkl",
        },
        Shot::Capture("join"),
        Shot::Show {
            screen: Screen::Connecting(Step::Finding),
            role: Role::Guest,
            players: 0,
            room: false,
        },
        Shot::Capture("connecting"),
        Shot::Request(Event::Join(JoinStatus::Failed(P2pError::VersionMismatch))),
        Shot::Capture("failure"),
        Shot::Show {
            screen: Screen::Room,
            role: Role::Host,
            players: 1,
            room: true,
        },
        Shot::Capture("room"),
        Shot::Show {
            screen: Screen::Playing,
            role: Role::Host,
            players: 3,
            room: true,
        },
        Shot::Capture("hud-host"),
        Shot::Show {
            screen: Screen::Paused,
            role: Role::Host,
            players: 3,
            room: true,
        },
        Shot::Capture("pause-host"),
        Shot::Show {
            screen: Screen::Paused,
            role: Role::Solo,
            players: 0,
            room: false,
        },
        Shot::Capture("pause-solo"),
        Shot::Show {
            screen: Screen::Playing,
            role: Role::Guest,
            players: 2,
            room: false,
        },
        Shot::Capture("hud-guest"),
    ]
}

#[derive(Resource)]
struct ShotState {
    dir: PathBuf,
    steps: Vec<Shot>,
    next: usize,
    wait: u32,
}

/// Adds the screenshot driver only when `BEVY_GARAGE_SHOT_DIR` is set.
pub struct ShotPlugin;

impl Plugin for ShotPlugin {
    fn build(&self, app: &mut App) {
        let Some(dir) = std::env::var_os("BEVY_GARAGE_SHOT_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        if let Err(error) = fs::create_dir_all(&dir) {
            warn!("screenshot folder not created: {error}");
            return;
        }
        if let Some(status) = test_update_status() {
            app.insert_resource(status);
        }
        app.insert_resource(ShotState {
            dir,
            steps: script(),
            next: 0,
            wait: 0,
        })
        .add_systems(Update, drive.after(MenuSet::Drafts).before(MenuSet::Flow));
    }
}

/// Debug-only update status for screen tests, from `BEVY_GARAGE_TEST_UPDATE`.
fn test_update_status() -> Option<UpdateStatus> {
    let value = std::env::var("BEVY_GARAGE_TEST_UPDATE").ok()?;
    match value.as_str() {
        "ready" => Some(UpdateStatus::Ready {
            version: "0.1.2".to_string(),
        }),
        "downloading" => Some(UpdateStatus::Downloading {
            version: "0.1.2".to_string(),
            percent: 37,
        }),
        "failed" => Some(UpdateStatus::InstallFailed {
            version: "0.1.2".to_string(),
        }),
        _ => {
            warn!("BEVY_GARAGE_TEST_UPDATE is not ready, downloading or failed: {value}");
            None
        }
    }
}

/// Window size for screenshots, from `BEVY_GARAGE_SHOT_SIZE` such as `1920x1080`.
pub fn window_resolution() -> Option<WindowResolution> {
    let value = std::env::var("BEVY_GARAGE_SHOT_SIZE").ok()?;
    let (width, height) = value.split_once('x')?;
    Some(WindowResolution::new(
        width.parse().ok()?,
        height.parse().ok()?,
    ))
}

fn drive(
    mut commands: Commands,
    mut state: ResMut<ShotState>,
    mut menu: ResMut<Menu>,
    mut drafts: ResMut<Drafts>,
    mut requests: MessageWriter<UiRequest>,
    mut exit: MessageWriter<AppExit>,
) {
    if state.wait > 0 {
        state.wait -= 1;
        return;
    }
    let Some(step) = state.steps.get(state.next).cloned() else {
        exit.write(AppExit::Success);
        return;
    };
    state.next += 1;
    state.wait = WAIT_FRAMES;
    match step {
        Shot::Draft { nickname, code } => {
            drafts.write_from_tool(nickname, code);
        }
        Shot::Request(event) => {
            requests.write(UiRequest(event));
        }
        Shot::Show {
            screen,
            role,
            players,
            room,
        } => {
            let code = room.then(RoomCode::generate);
            menu.0.show(screen, role, players, code);
        }
        Shot::Capture(name) => {
            let path = state.dir.join(format!("{name}.png"));
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
    }
}
