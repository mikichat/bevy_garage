// 디버그 빌드 전용 시험 도구: BEVY_GARAGE_TEST_PLAN 파일의 명령을 차례로 실행해 창 조작 없이 방을 시험한다
use crate::menu::{
    flow::{Event, Screen},
    ui::MenuButton,
    Drafts, Menu, MenuSet, UiRequest,
};
use crate::update::UpdateStatus;
use bevy::{
    log::{info, warn},
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    ui_widgets::Activate,
};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
};

/// Frames a wait may last before the run is stopped, so a stuck test does not hang.
const MAX_WAIT_FRAMES: u32 = 180_000;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Command {
    Log(String),
    Nick(String),
    Host,
    /// Reads the room code from the file and joins with it.
    Join(PathBuf),
    /// Writes the room code of the open room to the file.
    WriteCode(PathBuf),
    WaitFrames(u32),
    WaitScreen(Screen),
    WaitPlayers(usize),
    /// Waits until the file exists.
    WaitFile(PathBuf),
    /// Creates an empty file, to signal the other game.
    Touch(PathBuf),
    /// Waits until an update is downloaded and checked.
    WaitUpdate,
    /// Presses the update button of the start menu.
    PressUpdate,
    StartGame,
    Pause,
    Resume,
    Leave,
    Quit,
    Shot(String),
}

/// Parses the plan. One command per line, blank lines and `#` comments are skipped.
fn parse(text: &str) -> Result<Vec<Command>, String> {
    let mut commands = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let rest = rest.trim();
        let command = match word {
            "log" => Command::Log(rest.to_string()),
            "nick" => Command::Nick(rest.to_string()),
            "host" => Command::Host,
            "join" => Command::Join(PathBuf::from(rest)),
            "write_code" => Command::WriteCode(PathBuf::from(rest)),
            "wait" => Command::WaitFrames(rest.parse().map_err(|_| line_error(number, line))?),
            "wait_players" => {
                Command::WaitPlayers(rest.parse().map_err(|_| line_error(number, line))?)
            }
            "wait_screen" => {
                Command::WaitScreen(screen_named(rest).ok_or_else(|| line_error(number, line))?)
            }
            "wait_file" => Command::WaitFile(PathBuf::from(rest)),
            "touch" => Command::Touch(PathBuf::from(rest)),
            "wait_update" => Command::WaitUpdate,
            "press_update" => Command::PressUpdate,
            "start" => Command::StartGame,
            "pause" => Command::Pause,
            "resume" => Command::Resume,
            "leave" => Command::Leave,
            "quit" => Command::Quit,
            "shot" => Command::Shot(rest.to_string()),
            _ => return Err(line_error(number, line)),
        };
        commands.push(command);
    }
    Ok(commands)
}

fn line_error(number: usize, line: &str) -> String {
    format!("plan line {} is not understood: {line}", number + 1)
}

fn screen_named(name: &str) -> Option<Screen> {
    match name {
        "start" => Some(Screen::Start),
        "join" => Some(Screen::Join),
        "room" => Some(Screen::Room),
        "playing" => Some(Screen::Playing),
        "paused" => Some(Screen::Paused),
        _ => None,
    }
}

#[derive(Resource)]
struct Autoplay {
    commands: VecDeque<Command>,
    waited: u32,
    shots: PathBuf,
}

/// Added only in debug builds, so the release game has no test driver.
pub struct AutoplayPlugin;

impl Plugin for AutoplayPlugin {
    fn build(&self, app: &mut App) {
        let Some(plan) = std::env::var_os("BEVY_GARAGE_TEST_PLAN") else {
            return;
        };
        let shots = std::env::var_os("BEVY_GARAGE_TEST_SHOTS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let commands = fs::read_to_string(&plan)
            .map_err(|error| error.to_string())
            .and_then(|text| parse(&text));
        match commands {
            Ok(commands) => {
                app.insert_resource(Autoplay {
                    commands: commands.into(),
                    waited: 0,
                    shots,
                })
                .add_systems(Update, drive.after(MenuSet::Drafts).before(MenuSet::Flow));
            }
            Err(error) => warn!("autoplay plan not used: {error}"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drive(
    mut commands: Commands,
    mut autoplay: ResMut<Autoplay>,
    menu: Res<Menu>,
    update: Res<UpdateStatus>,
    buttons: Query<(Entity, &MenuButton)>,
    mut drafts: ResMut<Drafts>,
    mut requests: MessageWriter<UiRequest>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(command) = autoplay.commands.front().cloned() else {
        return;
    };
    let done = match &command {
        Command::WaitFrames(frames) => {
            autoplay.waited += 1;
            autoplay.waited > *frames
        }
        Command::WaitScreen(screen) => menu.0.screen == *screen,
        Command::WaitPlayers(count) => menu.0.players == *count,
        Command::WaitFile(path) => path.exists(),
        Command::WaitUpdate => matches!(*update, UpdateStatus::Ready { .. }),
        Command::WriteCode(path) => match &menu.0.room_code {
            Some(code) => {
                if let Err(error) = fs::write(path, code.to_string()) {
                    warn!("room code file not written: {error}");
                    exit.write(AppExit::error());
                }
                true
            }
            None => false,
        },
        _ => true,
    };
    if !done {
        autoplay.waited += 1;
        if autoplay.waited > MAX_WAIT_FRAMES {
            warn!("autoplay stopped: waited too long on {command:?}");
            exit.write(AppExit::error());
        }
        return;
    }
    autoplay.commands.pop_front();
    autoplay.waited = 0;
    match command {
        Command::Log(text) => info!("autoplay: {text}"),
        Command::Nick(name) => {
            let code = drafts.code.clone();
            drafts.write_from_tool(&name, &code);
        }
        Command::Host => {
            requests.write(UiRequest(Event::PickHost {
                name: drafts.nickname.clone(),
            }));
        }
        Command::Join(path) => match read_code(&path) {
            Ok(code) => {
                requests.write(UiRequest(Event::PickJoin {
                    name: drafts.nickname.clone(),
                }));
                requests.write(UiRequest(Event::SubmitJoin { code }));
            }
            Err(error) => {
                warn!("room code file not read: {error}");
                exit.write(AppExit::error());
            }
        },
        Command::Shot(name) => {
            let path = autoplay.shots.join(format!("{name}.png"));
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
        Command::Touch(path) => {
            if let Err(error) = fs::write(&path, b"") {
                warn!("signal file not written: {error}");
            }
        }
        Command::PressUpdate => {
            for (entity, button) in &buttons {
                if *button == MenuButton::InstallUpdate {
                    commands.trigger(Activate { entity });
                }
            }
        }
        Command::StartGame => {
            requests.write(UiRequest(Event::StartGame));
        }
        Command::Pause => {
            requests.write(UiRequest(Event::Pause));
        }
        Command::Resume => {
            requests.write(UiRequest(Event::Resume));
        }
        Command::Leave => {
            requests.write(UiRequest(Event::LeaveGame));
        }
        Command::Quit => {
            exit.write(AppExit::Success);
        }
        Command::WaitFrames(_)
        | Command::WaitScreen(_)
        | Command::WaitPlayers(_)
        | Command::WaitFile(_)
        | Command::WaitUpdate
        | Command::WriteCode(_) => {}
    }
}

fn read_code(path: &Path) -> Result<String, std::io::Error> {
    Ok(fs::read_to_string(path)?.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_lines_become_commands_and_comments_are_skipped() {
        let plan = "# comment\n\nnick 차고지기\nhost\nwait 30\nwait_screen room\nshot room-a\n";
        assert_eq!(
            parse(plan).unwrap(),
            vec![
                Command::Nick("차고지기".to_string()),
                Command::Host,
                Command::WaitFrames(30),
                Command::WaitScreen(Screen::Room),
                Command::Shot("room-a".to_string()),
            ]
        );
    }

    #[test]
    fn unknown_command_is_an_error_with_its_line() {
        let error = parse("host\nfly away\n").unwrap_err();
        assert!(error.contains("line 2"), "{error}");
    }
}
