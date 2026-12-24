// 시작 메뉴, 연결 중, 방 화면, Esc 메뉴, 게임 중 HUD를 그리고 단추와 입력칸을 처리한다
use super::{
    flow::{Event, Flow, Role, Screen, Step},
    rules::{clean_nickname, room_code_text, NICKNAME_MAX_CHARS},
    Menu,
};
use crate::{
    files,
    update::{InstallUpdate, UpdateStatus},
};
use bevy::{
    clipboard::Clipboard,
    ecs::{hierarchy::ChildSpawnerCommands, system::SystemParam},
    input_focus::{tab_navigation::TabIndex, AutoFocus},
    log::{info, warn},
    prelude::*,
    text::{EditableText, FontSource, TextCursorStyle, TextEdit},
    ui::InteractionDisabled,
    ui_widgets::{Activate, Button, TextInput},
};
use std::{
    fs,
    path::{Path, PathBuf},
};

const TEXT: Color = Color::srgb(0.95, 0.96, 0.98);
const MUTED: Color = Color::srgb(0.68, 0.72, 0.78);
const ERROR: Color = Color::srgb(1.0, 0.56, 0.46);
const BUTTON: Color = Color::srgb(0.22, 0.33, 0.47);
const BUTTON_OFF: Color = Color::srgb(0.24, 0.25, 0.28);
const FIELD: Color = Color::srgb(0.05, 0.06, 0.08);
const BORDER: Color = Color::srgb(0.42, 0.52, 0.62);
const PANEL: Color = Color::srgba(0.09, 0.11, 0.14, 0.97);
const DIM: Color = Color::srgba(0.02, 0.03, 0.05, 0.72);
const DIM_PAUSED: Color = Color::srgba(0.0, 0.0, 0.0, 0.5);

const MALGUN: &str = r"C:\Windows\Fonts\malgun.ttf";
const MALGUN_BOLD: &str = r"C:\Windows\Fonts\malgunbd.ttf";
const UPDATE_CAPTION: &str = "게임이 닫히고 설치가 끝나면 다시 켜집니다.";

/// A request from a button or from the game's keys, handled by `menu_flow_system`.
#[derive(Message, Clone, Debug)]
pub struct UiRequest(pub Event);

/// Text the player typed. Kept across screen rebuilds.
#[derive(Resource, Default)]
pub struct Drafts {
    pub nickname: String,
    pub code: String,
    /// Bumped when a test tool writes the drafts, so the overlay is rebuilt with the new text.
    /// Typing does not bump it: the fields already show what was typed.
    pub revision: u32,
}

impl Drafts {
    /// Replaces the texts from a test tool. Only the screenshot and autoplay tools call this.
    #[cfg(debug_assertions)]
    pub fn write_from_tool(&mut self, nickname: &str, code: &str) {
        self.nickname = nickname.to_string();
        self.code = code.to_string();
        self.revision += 1;
    }
}

/// Where `nickname.txt` lives, or `None` when `%LOCALAPPDATA%` is missing.
#[derive(Resource)]
pub struct DataDir(pub Option<PathBuf>);

/// Malgun Gothic when Windows has it; `None` falls back to Bevy's default font.
#[derive(Resource, Default)]
pub struct KoreanFont {
    regular: Option<Handle<Font>>,
    bold: Option<Handle<Font>>,
}

#[derive(Component)]
pub struct MenuRoot;

#[derive(Component)]
pub struct NicknameField;

#[derive(Component)]
pub struct CodeField;

#[derive(Component)]
pub struct ReasonLabel;

/// One piece of the start screen's update block.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateSlot {
    Area,
    Progress,
    Install,
    Caption,
    Failure,
}

#[derive(Component)]
pub struct Hud;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuButton {
    Solo,
    Host,
    Join,
    Connect,
    Cancel,
    StartGame,
    CopyCode,
    Resume,
    LeaveGame,
    Quit,
    InstallUpdate,
}

pub fn load_korean_font(mut fonts: ResMut<Assets<Font>>, mut korean: ResMut<KoreanFont>) {
    korean.regular = load_font_file(&mut fonts, MALGUN);
    korean.bold = load_font_file(&mut fonts, MALGUN_BOLD);
}

fn load_font_file(fonts: &mut Assets<Font>, path: &str) -> Option<Handle<Font>> {
    match fs::read(Path::new(path)) {
        Ok(bytes) => Some(fonts.add(Font::from_bytes(bytes))),
        Err(error) => {
            warn!("Korean font {path} not loaded, using the default font: {error}");
            None
        }
    }
}

pub fn load_saved_nickname(data_dir: Res<DataDir>, mut drafts: ResMut<Drafts>) {
    if let Some(dir) = &data_dir.0 {
        drafts.nickname = files::load_nickname(dir);
    }
}

/// Text for a button or label. Bold falls back to the regular face when only that one loaded.
fn font_for(korean: &KoreanFont, bold: bool, size: f32) -> TextFont {
    let handle = if bold {
        korean.bold.clone().or_else(|| korean.regular.clone())
    } else {
        korean.regular.clone()
    };
    match handle {
        Some(handle) => TextFont {
            font: FontSource::Handle(handle),
            ..TextFont::from_font_size(size)
        },
        None => TextFont::from_font_size(size),
    }
}

pub fn spawn_hud(mut commands: Commands, korean: Res<KoreanFont>) {
    commands.spawn((
        Hud,
        Text::new(""),
        font_for(&korean, false, 16.0),
        TextColor(TEXT),
        Node {
            position_type: PositionType::Absolute,
            left: px(12.),
            top: px(12.),
            ..default()
        },
    ));
}

/// Copies the text fields into `Drafts`, and writes the room code back in `XXXX-XXXX-XXXX` form.
pub fn sync_drafts(
    mut drafts: ResMut<Drafts>,
    nicknames: Query<&EditableText, (With<NicknameField>, Without<CodeField>)>,
    mut codes: Query<&mut EditableText, (With<CodeField>, Without<NicknameField>)>,
) {
    for field in &nicknames {
        drafts.nickname = field.value().to_string();
    }
    for mut field in &mut codes {
        let typed = field.value().to_string();
        let shown = room_code_text(&typed);
        if typed != shown {
            field.queue_edit(TextEdit::SelectAll);
            field.queue_edit(TextEdit::Insert(shown.clone().into()));
        }
        drafts.code = shown;
    }
}

/// What the overlay draws. The overlay is rebuilt only when this changes. Status updates and
/// player counts do not change it, so a button keeps its entity between a press and its release.
#[derive(Clone, PartialEq, Eq)]
pub struct OverlayView {
    screen: Screen,
    role: Role,
    notice: Option<String>,
    room_code: Option<String>,
    drafts_revision: u32,
}

impl OverlayView {
    fn of(flow: &Flow, drafts_revision: u32) -> Self {
        Self {
            screen: flow.screen,
            role: flow.role,
            notice: flow.notice.clone(),
            room_code: flow.room_code.as_ref().map(|code| code.to_string()),
            drafts_revision,
        }
    }
}

/// Rebuilds the overlay when `OverlayView` changes. Typed text survives through `Drafts`.
pub fn rebuild_menu(
    mut commands: Commands,
    menu: Res<Menu>,
    drafts: Res<Drafts>,
    korean: Res<KoreanFont>,
    update: Res<UpdateStatus>,
    roots: Query<Entity, With<MenuRoot>>,
    mut shown: Local<Option<OverlayView>>,
) {
    let view = OverlayView::of(&menu.0, drafts.revision);
    if shown.as_ref() == Some(&view) {
        return;
    }
    *shown = Some(view);
    for root in &roots {
        commands.entity(root).despawn();
    }
    let flow = &menu.0;
    if flow.screen == Screen::Playing {
        return;
    }
    let dim = if flow.screen == Screen::Paused {
        DIM_PAUSED
    } else {
        DIM
    };
    commands
        .spawn((
            MenuRoot,
            Node {
                position_type: PositionType::Absolute,
                left: px(0.),
                top: px(0.),
                width: percent(100.),
                height: percent(100.),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(dim),
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: px(460.),
                    max_width: percent(92.),
                    flex_direction: FlexDirection::Column,
                    row_gap: px(12.),
                    padding: px(28.).all(),
                    ..default()
                },
                BackgroundColor(PANEL),
            ))
            .with_children(|panel| build_panel(panel, flow, &drafts, &korean, &update));
        });
}

fn build_panel(
    panel: &mut ChildSpawnerCommands,
    flow: &Flow,
    drafts: &Drafts,
    korean: &KoreanFont,
    update: &UpdateStatus,
) {
    match flow.screen {
        Screen::Start => start_panel(panel, flow, drafts, korean, update),
        Screen::Join => join_panel(panel, flow, drafts, korean),
        Screen::Connecting(step) => connecting_panel(panel, step, korean),
        Screen::Room => room_panel(panel, flow, korean),
        Screen::Paused => pause_panel(panel, flow, korean),
        Screen::Playing => {}
    }
}

fn start_panel(
    panel: &mut ChildSpawnerCommands,
    flow: &Flow,
    drafts: &Drafts,
    korean: &KoreanFont,
    update: &UpdateStatus,
) {
    title(panel, korean, "Bevy Garage");
    caption(panel, korean, "닉네임을 정하고 시작하세요.");
    caption(
        panel,
        korean,
        &format!("닉네임 (1~{NICKNAME_MAX_CHARS}글자)"),
    );
    field(panel, korean, &drafts.nickname, NicknameField, None, true);
    let reason = clean_nickname(&drafts.nickname)
        .err()
        .map(str::to_string)
        .or_else(|| flow.notice.clone())
        .unwrap_or_default();
    panel.spawn((
        ReasonLabel,
        Text::new(reason),
        font_for(korean, false, 16.0),
        TextColor(ERROR),
    ));
    button(panel, korean, "혼자 하기", MenuButton::Solo);
    button(panel, korean, "방 만들기", MenuButton::Host);
    button(panel, korean, "참가하기", MenuButton::Join);
    update_area(panel, korean, update);
}

/// The words and visibility the start screen uses for an update status.
#[derive(Default)]
struct UpdateCopy {
    progress: Option<String>,
    install: Option<String>,
    failure: Option<String>,
}

impl UpdateCopy {
    fn of(status: &UpdateStatus) -> Self {
        match status {
            UpdateStatus::None => Self::default(),
            UpdateStatus::Downloading { version, percent } => Self {
                progress: Some(format!("새 버전 {version}를 받는 중입니다. {percent}%")),
                ..default()
            },
            UpdateStatus::Ready { version } => Self {
                install: Some(format!("{version} 버전으로 업데이트")),
                ..default()
            },
            UpdateStatus::InstallFailed { .. } => Self {
                failure: Some("업데이트를 시작하지 못했습니다. 게임을 다시 켜 주세요.".to_string()),
                ..default()
            },
        }
    }

    fn shown(&self) -> bool {
        self.progress.is_some() || self.install.is_some() || self.failure.is_some()
    }
}

fn slot_display(shown: bool) -> Display {
    if shown {
        Display::Flex
    } else {
        Display::None
    }
}

fn update_area(panel: &mut ChildSpawnerCommands, korean: &KoreanFont, status: &UpdateStatus) {
    let copy = UpdateCopy::of(status);
    let show_install = copy.install.is_some();
    panel
        .spawn((
            UpdateSlot::Area,
            Node {
                display: slot_display(copy.shown()),
                width: percent(100.),
                flex_direction: FlexDirection::Column,
                row_gap: px(12.),
                ..default()
            },
        ))
        .with_children(|area| {
            area.spawn((
                UpdateSlot::Progress,
                Text::new(copy.progress.as_deref().unwrap_or_default()),
                font_for(korean, false, 17.0),
                TextColor(MUTED),
                Node {
                    display: slot_display(copy.progress.is_some()),
                    ..default()
                },
            ));
            area.spawn((
                Button,
                MenuButton::InstallUpdate,
                UpdateSlot::Install,
                Node {
                    display: slot_display(show_install),
                    width: percent(100.),
                    height: px(46.),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(BUTTON),
            ))
            .with_children(|button| {
                button.spawn((
                    UpdateSlot::Install,
                    Text::new(copy.install.as_deref().unwrap_or_default()),
                    font_for(korean, false, 20.0),
                    TextColor(TEXT),
                    Node {
                        display: slot_display(show_install),
                        ..default()
                    },
                ));
            });
            area.spawn((
                UpdateSlot::Caption,
                Text::new(UPDATE_CAPTION),
                font_for(korean, false, 17.0),
                TextColor(MUTED),
                Node {
                    display: slot_display(show_install),
                    ..default()
                },
            ));
            area.spawn((
                UpdateSlot::Failure,
                Text::new(copy.failure.as_deref().unwrap_or_default()),
                font_for(korean, false, 16.0),
                TextColor(ERROR),
                Node {
                    display: slot_display(copy.failure.is_some()),
                    ..default()
                },
            ));
        });
}

fn join_panel(panel: &mut ChildSpawnerCommands, flow: &Flow, drafts: &Drafts, korean: &KoreanFont) {
    title(panel, korean, "방 참가하기");
    caption(panel, korean, "방 코드 (XXXX-XXXX-XXXX)");
    field(panel, korean, &drafts.code, CodeField, None, true);
    notice_line(panel, korean, flow.notice.as_deref());
    button(panel, korean, "접속", MenuButton::Connect);
    button(panel, korean, "뒤로", MenuButton::Cancel);
}

fn connecting_panel(panel: &mut ChildSpawnerCommands, step: Step, korean: &KoreanFont) {
    title(panel, korean, "연결 중");
    let line = match step {
        Step::Hosting => "방을 여는 중입니다.",
        Step::Finding => "방을 찾는 중입니다.",
        Step::Joining => "방에 들어가는 중입니다.",
    };
    caption(panel, korean, line);
    button(panel, korean, "취소", MenuButton::Cancel);
}

fn room_panel(panel: &mut ChildSpawnerCommands, flow: &Flow, korean: &KoreanFont) {
    title(panel, korean, "방이 열렸습니다");
    caption(panel, korean, "방 코드");
    let code = flow
        .room_code
        .as_ref()
        .map(|code| code.to_string())
        .unwrap_or_default();
    panel.spawn((
        Text::new(code),
        font_for(korean, true, 40.0),
        TextColor(TEXT),
    ));
    caption(panel, korean, "친구에게 이 코드를 알려 주세요.");
    button(panel, korean, "코드 복사", MenuButton::CopyCode);
    button(panel, korean, "게임 시작", MenuButton::StartGame);
}

fn pause_panel(panel: &mut ChildSpawnerCommands, flow: &Flow, korean: &KoreanFont) {
    title(panel, korean, "메뉴");
    button(panel, korean, "계속하기", MenuButton::Resume);
    if flow.role == Role::Host {
        button(panel, korean, "코드 복사", MenuButton::CopyCode);
    }
    let leave = if flow.role == Role::Solo {
        "시작 화면으로"
    } else {
        "방 나가기"
    };
    button(panel, korean, leave, MenuButton::LeaveGame);
    button(panel, korean, "게임 끝내기", MenuButton::Quit);
}

fn title(panel: &mut ChildSpawnerCommands, korean: &KoreanFont, text: &str) {
    panel.spawn((
        Text::new(text),
        font_for(korean, true, 34.0),
        TextColor(TEXT),
    ));
}

fn caption(panel: &mut ChildSpawnerCommands, korean: &KoreanFont, text: &str) {
    panel.spawn((
        Text::new(text),
        font_for(korean, false, 17.0),
        TextColor(MUTED),
    ));
}

fn notice_line(panel: &mut ChildSpawnerCommands, korean: &KoreanFont, notice: Option<&str>) {
    panel.spawn((
        Text::new(notice.unwrap_or_default()),
        font_for(korean, false, 16.0),
        TextColor(ERROR),
    ));
}

fn field<M: Component>(
    panel: &mut ChildSpawnerCommands,
    korean: &KoreanFont,
    value: &str,
    marker: M,
    max_characters: Option<usize>,
    autofocus: bool,
) {
    let mut field = panel.spawn((
        Node {
            width: percent(100.),
            height: px(44.),
            padding: px(10.).all(),
            border: px(2.).all(),
            ..default()
        },
        BorderColor::all(BORDER),
        BackgroundColor(FIELD),
        TextInput,
        // Without this, a click on the field clears the keyboard focus instead of taking it.
        TabIndex(0),
        EditableText {
            max_characters,
            ..EditableText::new(value)
        },
        font_for(korean, false, 20.0),
        TextColor(TEXT),
        TextLayout::no_wrap(),
        TextCursorStyle::default(),
        marker,
    ));
    if autofocus {
        field.insert(AutoFocus);
    }
}

fn button(panel: &mut ChildSpawnerCommands, korean: &KoreanFont, label: &str, action: MenuButton) {
    panel
        .spawn((
            Button,
            action,
            Node {
                width: percent(100.),
                height: px(46.),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(BUTTON),
        ))
        .with_children(|button| {
            button.spawn((
                Text::new(label),
                font_for(korean, false, 20.0),
                TextColor(TEXT),
            ));
        });
}

/// The message writers used by the menu buttons.
#[derive(SystemParam)]
pub struct MenuButtonWriters<'w> {
    requests: MessageWriter<'w, UiRequest>,
    installs: MessageWriter<'w, InstallUpdate>,
}

/// Runs every button press. Host and join are blocked here too, not only shown as disabled.
pub fn on_menu_button(
    activate: On<Activate>,
    buttons: Query<&MenuButton>,
    drafts: Res<Drafts>,
    data_dir: Res<DataDir>,
    menu: Res<Menu>,
    mut writers: MenuButtonWriters,
    clipboard: Option<ResMut<Clipboard>>,
) {
    let Ok(button) = buttons.get(activate.entity) else {
        return;
    };
    let name = drafts.nickname.clone();
    let event = match button {
        MenuButton::Solo => Event::PickSolo,
        MenuButton::Host => Event::PickHost { name: name.clone() },
        MenuButton::Join => Event::PickJoin { name: name.clone() },
        MenuButton::Connect => Event::SubmitJoin {
            code: drafts.code.clone(),
        },
        MenuButton::Cancel => Event::Cancel,
        MenuButton::StartGame => Event::StartGame,
        MenuButton::Resume => Event::Resume,
        MenuButton::LeaveGame => Event::LeaveGame,
        MenuButton::Quit => Event::Quit,
        MenuButton::CopyCode => {
            copy_room_code(&menu, clipboard);
            return;
        }
        MenuButton::InstallUpdate => {
            writers.installs.write(InstallUpdate);
            return;
        }
    };
    if matches!(
        button,
        MenuButton::Solo | MenuButton::Host | MenuButton::Join
    ) {
        if let (Some(dir), Ok(clean)) = (&data_dir.0, clean_nickname(&name)) {
            if let Err(error) = files::save_nickname(dir, &clean) {
                warn!("nickname was not saved: {error}");
            }
        }
    }
    writers.requests.write(UiRequest(event));
}

fn copy_room_code(menu: &Menu, clipboard: Option<ResMut<Clipboard>>) {
    let (Some(code), Some(mut clipboard)) = (menu.0.room_code.as_ref(), clipboard) else {
        warn!("room code cannot be copied from this screen");
        return;
    };
    match clipboard.set_text(code.to_string()) {
        Ok(()) => info!("room code copied to the clipboard"),
        Err(error) => warn!("clipboard write failed: {error:?}"),
    }
}

/// Dims the two network buttons while the nickname is empty, and shows why.
pub fn update_start_controls(
    mut commands: Commands,
    menu: Res<Menu>,
    drafts: Res<Drafts>,
    mut buttons: Query<(
        Entity,
        &MenuButton,
        Has<InteractionDisabled>,
        &mut BackgroundColor,
    )>,
    mut reasons: Query<&mut Text, With<ReasonLabel>>,
) {
    let problem = clean_nickname(&drafts.nickname).err();
    for (entity, button, disabled, mut color) in &mut buttons {
        if !matches!(button, MenuButton::Host | MenuButton::Join) {
            continue;
        }
        let blocked = problem.is_some();
        if blocked && !disabled {
            commands.entity(entity).insert(InteractionDisabled);
        } else if !blocked && disabled {
            commands.entity(entity).remove::<InteractionDisabled>();
        }
        let wanted = if blocked { BUTTON_OFF } else { BUTTON };
        if color.0 != wanted {
            color.0 = wanted;
        }
    }
    let reason = problem
        .map(str::to_string)
        .or_else(|| menu.0.notice.clone())
        .unwrap_or_default();
    for mut text in &mut reasons {
        if text.0 != reason {
            text.0 = reason.clone();
        }
    }
}

/// Applies the update status to the start screen's existing nodes. Only text and display
/// change, so typing and button entities survive every status change.
pub fn update_start_status(
    status: Res<UpdateStatus>,
    mut slots: Query<(&UpdateSlot, &mut Node, Option<&mut Text>)>,
) {
    let copy = UpdateCopy::of(&status);
    for (slot, mut node, text) in &mut slots {
        let (shown, wanted) = match slot {
            UpdateSlot::Area => (copy.shown(), None),
            UpdateSlot::Progress => (
                copy.progress.is_some(),
                Some(copy.progress.as_deref().unwrap_or_default()),
            ),
            UpdateSlot::Install => (
                copy.install.is_some(),
                Some(copy.install.as_deref().unwrap_or_default()),
            ),
            UpdateSlot::Caption => (copy.install.is_some(), Some(UPDATE_CAPTION)),
            UpdateSlot::Failure => (
                copy.failure.is_some(),
                Some(copy.failure.as_deref().unwrap_or_default()),
            ),
        };
        let display = slot_display(shown);
        if node.display != display {
            node.display = display;
        }
        if let (Some(mut text), Some(wanted)) = (text, wanted) {
            if text.0.as_str() != wanted {
                text.0 = wanted.to_string();
            }
        }
    }
}

/// Shows the player count, and the room code for the host only, while in a game.
pub fn update_hud(menu: Res<Menu>, mut hud: Query<&mut Text, With<Hud>>) {
    let flow = &menu.0;
    let in_game = matches!(flow.screen, Screen::Playing | Screen::Paused);
    let shown = if in_game && flow.role != Role::Solo {
        let mut lines = format!("접속 {}명", flow.players);
        if flow.role == Role::Host {
            if let Some(code) = &flow.room_code {
                lines.push_str(&format!("\n방 코드 {code}"));
            }
        }
        lines
    } else {
        String::new()
    };
    for mut text in &mut hud {
        if text.0 != shown {
            text.0 = shown.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn korean_font_paths_point_at_windows_fonts() {
        assert!(MALGUN.ends_with("malgun.ttf"));
        assert!(MALGUN_BOLD.ends_with("malgunbd.ttf"));
    }

    #[test]
    fn missing_font_file_is_not_fatal() {
        let mut fonts = Assets::<Font>::default();
        assert!(load_font_file(&mut fonts, r"C:\no_such_dir_bevy_garage\none.ttf").is_none());
    }
}
