// 실제 게임 창에 마우스·키보드 입력 메시지를 주입해 우클릭 시야 회전·휠 확대/축소·초기화·커서 잠금 해제를 판정하는 예제
//! End-to-end camera input check: opens the open-world game, injects Bevy input
//! messages (MouseButtonInput, MouseMotion, MouseWheel, KeyboardInput) without
//! touching the OS mouse, and judges the camera from Transform/Projection, the
//! Player Transform and CursorOptions only.
//!
//! Run with:
//!
//!     cargo run --example camera_mouse_check
//!
//! Saves target/camera_mouse_{default,rotated,zoomed_in,zoomed_out}.png, prints
//! one PASS/FAIL line per item and exits non-zero when any item fails.

use std::time::Instant;

use bevy::{
    input::{
        keyboard::{Key, KeyboardInput},
        mouse::{MouseButton, MouseButtonInput, MouseMotion, MouseScrollUnit, MouseWheel},
        touch::TouchPhase,
        ButtonState, InputSystems,
    },
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{
        CursorGrabMode, CursorOptions, PrimaryWindow, Window, WindowPlugin, WindowResolution,
    },
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::Player;
use bevy_garage_world::ActiveChunks;

const DEG: f32 = std::f32::consts::PI / 180.0;

const SHOT_DEFAULT: &str = "target/camera_mouse_default.png";
const SHOT_ROTATED: &str = "target/camera_mouse_rotated.png";
const SHOT_ZOOM_IN: &str = "target/camera_mouse_zoomed_in.png";
const SHOT_ZOOM_OUT: &str = "target/camera_mouse_zoomed_out.png";

const VIRTUAL_TIMEOUT: f32 = 45.0;
const WALL_TIMEOUT: f32 = 55.0;
const LOAD_MIN_TIME: f32 = 2.0;
const STABLE_FRAMES: u32 = 20;
const SETTLE_MAX_TIME: f32 = 5.0;

const SILENT_FRAMES: u32 = 8;
const SILENT_DELTA: Vec2 = Vec2::new(35.0, -20.0);
const DRAG_FRAMES: u32 = 8;
const DRAG_DELTA: Vec2 = Vec2::new(40.0, -25.0);
const BIG_FRAMES: u32 = 12;
const BIG_STEP: f32 = 300.0;
const PRE_RESET_DRAG_FRAMES: u32 = 5;
const PRE_RESET_DELTA: Vec2 = Vec2::new(50.0, -30.0);
const WHEEL_PER_FRAME: u32 = 4;
const WHEEL_SMALL_FRAMES: u32 = 2;
const WHEEL_DOWN_SMALL_FRAMES: u32 = 3;
const WHEEL_OUT_LIMIT_FRAMES: u32 = 45;
const WHEEL_OUT_EXTRA_FRAMES: u32 = 10;
const WHEEL_IN_LIMIT_FRAMES: u32 = 70;
const WHEEL_IN_EXTRA_FRAMES: u32 = 10;
const FOV_UP_FRAMES: u32 = 2;
const FOV_DOWN_FRAMES: u32 = 4;

const PRESS_WAIT: f32 = 0.12;
const WAIT_SHORT: f32 = 0.25;
const WAIT_RELEASE: f32 = 0.45;
const WAIT_RESET: f32 = 0.50;
const WAIT_VIEW: f32 = 0.50;
const COOLDOWN: f32 = 0.60;

const SILENT_ANGLE_TOL: f32 = 0.6 * DEG;
const SILENT_POS_TOL: f32 = 0.25;
const SILENT_FOV_TOL: f32 = 0.001;
const MIN_ROT: f32 = 1.5 * DEG;
const KEEP_ANGLE_TOL: f32 = 1.0 * DEG;
const KEEP_DIST_TOL: f32 = 0.20;
const BIG_MIN_PITCH: f32 = 3.0 * DEG;
/// The car origin sits 0.47 m above the road (world y = 0), so this relative
/// floor keeps the camera above the ground plane.
const GROUND_REL_MIN: f32 = -0.48;
const MIN_ZOOM_STEP: f32 = 0.15;
const LIMIT_TOL: f32 = 0.06;
const ZOOM_BEFORE_TOL: f32 = 0.35;
const RESET_ANGLE_TOL: f32 = 1.0 * DEG;
const RESET_DIST_TOL: f32 = 0.35;
const RESET_POS_TOL: f32 = 0.40;
const RESET_FOV_TOL: f32 = 0.5 * DEG;
const MIN_FOV_STEP: f32 = 0.2 * DEG;

const ITEM_NAMES: [&str; 8] = [
    "우클릭 없이 회전 없음",
    "우클릭 드래그 오른쪽/위 회전",
    "놓은 뒤 각도 유지",
    "세로 큰 드래그에도 땅 위 유지",
    "휠 위/아래 거리 변화와 한계 정지",
    "숫자 키 6 초기화",
    "운전석(키 1) 휠 FOV 변화",
    "놓은 뒤 커서 잠금 해제",
];

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Camera Mouse Check".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    open_world_app(&mut app)
        .init_resource::<PendingInput>()
        .init_resource::<CheckState>()
        .add_systems(PreUpdate, inject_input.before(InputSystems))
        .add_systems(Last, run_check);
    app.run()
}

/// Input messages to emit in the next frame's PreUpdate, before InputSystems.
#[derive(Resource, Default)]
struct PendingInput {
    key: Option<(KeyCode, ButtonState)>,
    button: Option<(MouseButton, ButtonState)>,
    motion: Option<Vec2>,
    wheel_y: f32,
    wheel_count: u32,
}

fn inject_input(
    pending: Res<PendingInput>,
    windows: Query<Entity, With<PrimaryWindow>>,
    mut keys: MessageWriter<KeyboardInput>,
    mut buttons: MessageWriter<MouseButtonInput>,
    mut motions: MessageWriter<MouseMotion>,
    mut wheels: MessageWriter<MouseWheel>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    if let Some((key_code, state)) = pending.key {
        let logical_key = match key_code {
            KeyCode::Digit1 => Key::Character("1".into()),
            KeyCode::Digit6 => Key::Character("6".into()),
            _ => Key::Character(String::new().into()),
        };
        keys.write(KeyboardInput {
            key_code,
            logical_key,
            state,
            text: None,
            repeat: false,
            window,
        });
    }
    if let Some((button, state)) = pending.button {
        buttons.write(MouseButtonInput {
            button,
            state,
            window,
        });
    }
    if let Some(delta) = pending.motion {
        motions.write(MouseMotion { delta });
    }
    for _ in 0..pending.wheel_count {
        wheels.write(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: pending.wheel_y,
            window,
            phase: TouchPhase::Moved,
        });
    }
}

#[derive(Clone, Copy, Debug)]
struct CamSnap {
    /// Camera position relative to the car (car yaw/roll factored out).
    local_pos: Vec3,
    /// Camera look direction in car-local space.
    rel_fwd: Vec3,
    /// Car-relative look yaw, positive to the car's right.
    yaw_right: f32,
    /// Car-relative look pitch, positive looking up.
    pitch_up: f32,
    distance: f32,
    fov: f32,
}

impl CamSnap {
    fn angle_to(&self, other: &CamSnap) -> f32 {
        self.rel_fwd.angle_between(other.rel_fwd)
    }
}

fn snapshot(cam_tf: &Transform, proj: &Projection, player_tf: &Transform) -> Option<CamSnap> {
    let Projection::Perspective(persp) = proj else {
        return None;
    };
    let inv = player_tf.rotation.inverse();
    let local_pos = inv * (cam_tf.translation - player_tf.translation);
    let cam_fwd = cam_tf.rotation * -Vec3::Z;
    let rel_fwd = (inv * cam_fwd).normalize_or_zero();
    Some(CamSnap {
        local_pos,
        rel_fwd,
        yaw_right: (-rel_fwd.x).atan2(rel_fwd.z),
        pitch_up: rel_fwd.y.clamp(-1.0, 1.0).asin(),
        distance: cam_tf.translation.distance(player_tf.translation),
        fov: persp.fov,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct CursorSnap {
    visible: bool,
    grab: CursorGrabMode,
}

impl From<&CursorOptions> for CursorSnap {
    fn from(options: &CursorOptions) -> Self {
        Self {
            visible: options.visible,
            grab: options.grab_mode,
        }
    }
}

#[derive(Clone)]
struct Item {
    pass: bool,
    detail: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    WaitLoad,
    Settle,
    SilentMotion,
    SilentWait,
    RightPressWait,
    RightDrag,
    RightDragSettle,
    RightReleaseWait,
    BigPressWait,
    BigUp,
    BigDown,
    BigReleaseWait,
    BigResetWait,
    WheelUp,
    WheelUpWait,
    WheelDown,
    WheelDownWait,
    WheelOutLimit,
    WheelOutLimitWait,
    WheelOutExtra,
    WheelOutExtraWait,
    WheelInLimit,
    WheelInLimitWait,
    WheelInExtra,
    WheelInExtraWait,
    PreResetPressWait,
    PreResetDrag,
    PreResetReleaseWait,
    Digit6Wait,
    DriverWait,
    FovUp,
    FovUpWait,
    FovDown,
    FovDownWait,
    Cooldown,
    Done,
}

#[derive(Resource)]
struct CheckState {
    started: Option<Instant>,
    phase: Phase,
    phase_start: f32,
    phase_frames: u32,
    pending_release_key: Option<KeyCode>,
    results: [Option<Item>; 8],
    baseline: Option<CamSnap>,
    base_cursor: Option<CursorSnap>,
    settle_last: Option<CamSnap>,
    drag_snap: Option<CamSnap>,
    cursor_hold_ok: bool,
    cursor_hold_seen: bool,
    cursor_restore_ok: bool,
    cursor_restore_seen: bool,
    cursor_press_detail: String,
    cursor_release_detail: String,
    big_min_rel: f32,
    big_min_world: f32,
    big_pitch_change: f32,
    big_finite: bool,
    zoom_base_dist: f32,
    zoom_in_dist: f32,
    zoom_out_dist: f32,
    zoom_down_ok: bool,
    limit_out_a: f32,
    limit_out_b: f32,
    limit_in_a: f32,
    limit_in_b: f32,
    pre_reset: Option<CamSnap>,
    driver_base: Option<CamSnap>,
    driver_up: Option<CamSnap>,
}

impl Default for CheckState {
    fn default() -> Self {
        Self {
            started: None,
            phase: Phase::WaitLoad,
            phase_start: 0.0,
            phase_frames: 0,
            pending_release_key: None,
            results: std::array::from_fn(|_| None),
            baseline: None,
            base_cursor: None,
            settle_last: None,
            drag_snap: None,
            cursor_hold_ok: true,
            cursor_hold_seen: false,
            cursor_restore_ok: true,
            cursor_restore_seen: false,
            cursor_press_detail: String::new(),
            cursor_release_detail: String::new(),
            big_min_rel: f32::INFINITY,
            big_min_world: f32::INFINITY,
            big_pitch_change: 0.0,
            big_finite: true,
            zoom_base_dist: 0.0,
            zoom_in_dist: 0.0,
            zoom_out_dist: 0.0,
            zoom_down_ok: false,
            limit_out_a: 0.0,
            limit_out_b: 0.0,
            limit_in_a: 0.0,
            limit_in_b: 0.0,
            pre_reset: None,
            driver_base: None,
            driver_up: None,
        }
    }
}

impl CheckState {
    fn goto(&mut self, phase: Phase, t: f32) {
        self.phase = phase;
        self.phase_start = t;
        self.phase_frames = 0;
    }
}

fn record(st: &mut CheckState, idx: usize, pass: bool, detail: String) {
    st.results[idx] = Some(Item { pass, detail });
}

fn spawn_shot(commands: &mut Commands, path: &'static str) {
    println!("SCREENSHOT {path}");
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
}

fn record_cursor_hold(st: &mut CheckState, cursor: Option<CursorSnap>) {
    st.cursor_hold_seen = true;
    let Some(cur) = cursor else {
        st.cursor_hold_ok = false;
        st.cursor_press_detail = "누른 동안 CursorOptions 없음".to_string();
        return;
    };
    let ok = cur.grab == CursorGrabMode::Locked && !cur.visible;
    st.cursor_hold_ok &= ok;
    st.cursor_press_detail = format!("누른 동안 visible={} grab={:?}", cur.visible, cur.grab);
}

fn record_cursor_release(st: &mut CheckState, cursor: Option<CursorSnap>) {
    st.cursor_restore_seen = true;
    match (cursor, st.base_cursor) {
        (Some(cur), Some(base)) => {
            st.cursor_restore_ok &= cur == base;
            st.cursor_release_detail = format!(
                "놓은 뒤 visible={} grab={:?} (기준 visible={} grab={:?})",
                cur.visible, cur.grab, base.visible, base.grab
            );
        }
        _ => {
            st.cursor_restore_ok = false;
            st.cursor_release_detail = "놓은 뒤 CursorOptions 없음".to_string();
        }
    }
}

fn track_big(st: &mut CheckState, snap: CamSnap, cam_y: f32, player_y: f32, base: CamSnap) {
    let rel = cam_y - player_y;
    st.big_min_rel = st.big_min_rel.min(rel);
    st.big_min_world = st.big_min_world.min(cam_y);
    st.big_pitch_change = st.big_pitch_change.max((snap.pitch_up - base.pitch_up).abs());
    st.big_finite &=
        cam_y.is_finite() && snap.local_pos.is_finite() && snap.rel_fwd.is_finite();
}

fn finish(state: &mut CheckState, exit: &mut MessageWriter<AppExit>, reason: Option<&str>) {
    let mut failed = 0usize;
    for (i, name) in ITEM_NAMES.iter().enumerate() {
        match &state.results[i] {
            Some(item) => {
                if !item.pass {
                    failed += 1;
                }
                println!(
                    "{}) {} {} - {}",
                    i + 1,
                    if item.pass { "PASS" } else { "FAIL" },
                    name,
                    item.detail
                );
            }
            None => {
                failed += 1;
                println!(
                    "{}) FAIL {} - 판정 전 종료 ({})",
                    i + 1,
                    name,
                    reason.unwrap_or("미완료")
                );
            }
        }
    }
    let passed = ITEM_NAMES.len() - failed;
    println!(
        "CAMERA_MOUSE_CHECK passed={passed} failed={failed} result={}",
        if failed == 0 { "PASS" } else { "FAIL" }
    );
    state.phase = Phase::Done;
    if failed == 0 {
        exit.write(AppExit::Success);
    } else {
        exit.write(AppExit::error());
    }
}

#[allow(clippy::too_many_arguments)]
fn run_check(
    mut commands: Commands,
    time: Res<Time>,
    mut state: ResMut<CheckState>,
    mut pending: ResMut<PendingInput>,
    cameras: Query<(&Transform, &Projection), With<Camera>>,
    players: Query<&Transform, With<Player>>,
    cursors: Query<&CursorOptions, With<PrimaryWindow>>,
    active: Option<Res<ActiveChunks>>,
    mut exit: MessageWriter<AppExit>,
) {
    if state.phase == Phase::Done {
        return;
    }
    let t = time.elapsed_secs();
    let now = *state.started.get_or_insert_with(Instant::now);
    *pending = PendingInput::default();
    if let Some(key) = state.pending_release_key.take() {
        pending.key = Some((key, ButtonState::Released));
    }
    if t >= VIRTUAL_TIMEOUT || now.elapsed().as_secs_f32() >= WALL_TIMEOUT {
        finish(&mut state, &mut exit, Some("제한 시간 초과"));
        return;
    }
    let Ok((cam_tf, proj)) = cameras.single() else {
        return;
    };
    let Ok(player_tf) = players.single() else {
        return;
    };
    let Some(snap) = snapshot(cam_tf, proj, player_tf) else {
        return;
    };
    let cursor = cursors.single().ok().map(CursorSnap::from);
    let base = state.baseline.unwrap_or(snap);

    match state.phase {
        Phase::WaitLoad => {
            let loaded =
                t >= LOAD_MIN_TIME && active.as_ref().is_some_and(|a| !a.0.is_empty());
            let Some(cursor) = cursor else {
                return;
            };
            if !loaded {
                return;
            }
            state.base_cursor = Some(cursor);
            state.goto(Phase::Settle, t);
        }
        Phase::Settle => {
            let stable = state.settle_last.is_some_and(|last| {
                last.angle_to(&snap) < 0.0005
                    && last.local_pos.distance(snap.local_pos) < 0.001
                    && (last.distance - snap.distance).abs() < 0.001
                    && (last.fov - snap.fov).abs() < 0.0001
            });
            state.settle_last = Some(snap);
            if stable {
                state.phase_frames += 1;
            } else {
                state.phase_frames = 0;
            }
            if state.phase_frames >= STABLE_FRAMES || t - state.phase_start >= SETTLE_MAX_TIME {
                state.baseline = Some(snap);
                println!(
                    "BASELINE yaw={:.2}deg pitch={:.2}deg dist={:.2}m fov={:.2}deg cursor={:?}",
                    snap.yaw_right / DEG,
                    snap.pitch_up / DEG,
                    snap.distance,
                    snap.fov / DEG,
                    state.base_cursor
                );
                spawn_shot(&mut commands, SHOT_DEFAULT);
                state.goto(Phase::SilentMotion, t);
            }
        }
        Phase::SilentMotion => {
            pending.motion = Some(SILENT_DELTA);
            state.phase_frames += 1;
            if state.phase_frames >= SILENT_FRAMES {
                state.goto(Phase::SilentWait, t);
            }
        }
        Phase::SilentWait => {
            if t - state.phase_start >= WAIT_SHORT {
                let angle = base.angle_to(&snap);
                let pos = base.local_pos.distance(snap.local_pos);
                let fov = (snap.fov - base.fov).abs();
                let pass =
                    angle < SILENT_ANGLE_TOL && pos < SILENT_POS_TOL && fov < SILENT_FOV_TOL;
                record(
                    &mut state,
                    0,
                    pass,
                    format!(
                        "회전변화={:.3}deg 위치변화={:.3}m fov변화={:.4}deg",
                        angle / DEG,
                        pos,
                        fov / DEG
                    ),
                );
                pending.button = Some((MouseButton::Right, ButtonState::Pressed));
                state.goto(Phase::RightPressWait, t);
            }
        }
        Phase::RightPressWait => {
            if t - state.phase_start >= PRESS_WAIT {
                record_cursor_hold(&mut state, cursor);
                state.goto(Phase::RightDrag, t);
            }
        }
        Phase::RightDrag => {
            pending.motion = Some(DRAG_DELTA);
            state.phase_frames += 1;
            if state.phase_frames >= DRAG_FRAMES {
                state.goto(Phase::RightDragSettle, t);
            }
        }
        Phase::RightDragSettle => {
            if t - state.phase_start >= WAIT_SHORT {
                let yaw = snap.yaw_right - base.yaw_right;
                let pitch = snap.pitch_up - base.pitch_up;
                let pass = yaw > MIN_ROT && pitch > MIN_ROT;
                record(
                    &mut state,
                    1,
                    pass,
                    format!(
                        "오른쪽 yaw변화={:.2}deg 위쪽 pitch변화={:.2}deg",
                        yaw / DEG,
                        pitch / DEG
                    ),
                );
                state.drag_snap = Some(snap);
                pending.button = Some((MouseButton::Right, ButtonState::Released));
                state.goto(Phase::RightReleaseWait, t);
            }
        }
        Phase::RightReleaseWait => {
            if t - state.phase_start >= WAIT_RELEASE {
                record_cursor_release(&mut state, cursor);
                let drag = state.drag_snap.unwrap_or(snap);
                let rotated = drag.yaw_right - base.yaw_right > MIN_ROT
                    && drag.pitch_up - base.pitch_up > MIN_ROT;
                let angle_keep = snap.angle_to(&drag);
                let dist_diff = (snap.distance - drag.distance).abs();
                let pass = rotated && angle_keep < KEEP_ANGLE_TOL && dist_diff < KEEP_DIST_TOL;
                let reason = if rotated {
                    ""
                } else {
                    " (드래그 회전 없음)"
                };
                record(
                    &mut state,
                    2,
                    pass,
                    format!(
                        "놓은 뒤 각도차={:.3}deg 거리차={:.3}m{reason}",
                        angle_keep / DEG,
                        dist_diff
                    ),
                );
                spawn_shot(&mut commands, SHOT_ROTATED);
                state.big_min_rel = f32::INFINITY;
                state.big_min_world = f32::INFINITY;
                state.big_pitch_change = 0.0;
                state.big_finite = true;
                pending.button = Some((MouseButton::Right, ButtonState::Pressed));
                state.goto(Phase::BigPressWait, t);
            }
        }
        Phase::BigPressWait => {
            track_big(
                &mut state,
                snap,
                cam_tf.translation.y,
                player_tf.translation.y,
                base,
            );
            if t - state.phase_start >= PRESS_WAIT {
                record_cursor_hold(&mut state, cursor);
                state.goto(Phase::BigUp, t);
            }
        }
        Phase::BigUp => {
            track_big(
                &mut state,
                snap,
                cam_tf.translation.y,
                player_tf.translation.y,
                base,
            );
            pending.motion = Some(Vec2::new(0.0, -BIG_STEP));
            state.phase_frames += 1;
            if state.phase_frames >= BIG_FRAMES {
                state.goto(Phase::BigDown, t);
            }
        }
        Phase::BigDown => {
            track_big(
                &mut state,
                snap,
                cam_tf.translation.y,
                player_tf.translation.y,
                base,
            );
            pending.motion = Some(Vec2::new(0.0, BIG_STEP));
            state.phase_frames += 1;
            if state.phase_frames >= BIG_FRAMES {
                pending.button = Some((MouseButton::Right, ButtonState::Released));
                state.goto(Phase::BigReleaseWait, t);
            }
        }
        Phase::BigReleaseWait => {
            track_big(
                &mut state,
                snap,
                cam_tf.translation.y,
                player_tf.translation.y,
                base,
            );
            if t - state.phase_start >= WAIT_RELEASE {
                record_cursor_release(&mut state, cursor);
                let rotated = state.big_pitch_change > BIG_MIN_PITCH;
                let pass = state.big_finite
                    && rotated
                    && state.big_min_rel > GROUND_REL_MIN
                    && state.big_min_world >= 0.0;
                let rotated_note = if rotated {
                    ""
                } else {
                    " (드래그에 시야 회전 없음)"
                };
                let detail = format!(
                    "최저 카메라 y={:.2}m (차 기준 {:.2}m) 최대 pitch변화={:.2}deg{rotated_note}",
                    state.big_min_world,
                    state.big_min_rel,
                    state.big_pitch_change / DEG
                );
                record(&mut state, 3, pass, detail);
                pending.key = Some((KeyCode::Digit6, ButtonState::Pressed));
                state.pending_release_key = Some(KeyCode::Digit6);
                state.goto(Phase::BigResetWait, t);
            }
        }
        Phase::BigResetWait => {
            if t - state.phase_start >= WAIT_RESET {
                state.zoom_base_dist = snap.distance;
                state.goto(Phase::WheelUp, t);
            }
        }
        Phase::WheelUp => {
            pending.wheel_y = 1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_SMALL_FRAMES {
                state.goto(Phase::WheelUpWait, t);
            }
        }
        Phase::WheelUpWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.zoom_in_dist = snap.distance;
                spawn_shot(&mut commands, SHOT_ZOOM_IN);
                state.goto(Phase::WheelDown, t);
            }
        }
        Phase::WheelDown => {
            pending.wheel_y = -1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_DOWN_SMALL_FRAMES {
                state.goto(Phase::WheelDownWait, t);
            }
        }
        Phase::WheelDownWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.zoom_out_dist = snap.distance;
                state.zoom_down_ok = snap.distance > state.zoom_in_dist + MIN_ZOOM_STEP;
                spawn_shot(&mut commands, SHOT_ZOOM_OUT);
                state.goto(Phase::WheelOutLimit, t);
            }
        }
        Phase::WheelOutLimit => {
            pending.wheel_y = -1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_OUT_LIMIT_FRAMES {
                state.goto(Phase::WheelOutLimitWait, t);
            }
        }
        Phase::WheelOutLimitWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.limit_out_a = snap.distance;
                state.goto(Phase::WheelOutExtra, t);
            }
        }
        Phase::WheelOutExtra => {
            pending.wheel_y = -1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_OUT_EXTRA_FRAMES {
                state.goto(Phase::WheelOutExtraWait, t);
            }
        }
        Phase::WheelOutExtraWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.limit_out_b = snap.distance;
                state.goto(Phase::WheelInLimit, t);
            }
        }
        Phase::WheelInLimit => {
            pending.wheel_y = 1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_IN_LIMIT_FRAMES {
                state.goto(Phase::WheelInLimitWait, t);
            }
        }
        Phase::WheelInLimitWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.limit_in_a = snap.distance;
                state.goto(Phase::WheelInExtra, t);
            }
        }
        Phase::WheelInExtra => {
            pending.wheel_y = 1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= WHEEL_IN_EXTRA_FRAMES {
                state.goto(Phase::WheelInExtraWait, t);
            }
        }
        Phase::WheelInExtraWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.limit_in_b = snap.distance;
                let zoom_in_ok = state.zoom_base_dist - state.zoom_in_dist > MIN_ZOOM_STEP;
                let zoom_out_ok = state.zoom_down_ok;
                let out_clamped = (state.limit_out_a - state.limit_out_b).abs() <= LIMIT_TOL;
                let in_clamped = (state.limit_in_a - state.limit_in_b).abs() <= LIMIT_TOL;
                let limits_ordered = state.limit_in_a < state.limit_out_a;
                let pass = zoom_in_ok && zoom_out_ok && out_clamped && in_clamped && limits_ordered;
                let detail = format!(
                    "거리 기본={:.2} 확대={:.2} 축소={:.2}m | 축소한계 {:.2}->{:.2}m 확대한계 {:.2}->{:.2}m",
                    state.zoom_base_dist,
                    state.zoom_in_dist,
                    state.zoom_out_dist,
                    state.limit_out_a,
                    state.limit_out_b,
                    state.limit_in_a,
                    state.limit_in_b
                );
                record(&mut state, 4, pass, detail);
                pending.button = Some((MouseButton::Right, ButtonState::Pressed));
                state.goto(Phase::PreResetPressWait, t);
            }
        }
        Phase::PreResetPressWait => {
            if t - state.phase_start >= PRESS_WAIT {
                record_cursor_hold(&mut state, cursor);
                state.goto(Phase::PreResetDrag, t);
            }
        }
        Phase::PreResetDrag => {
            pending.motion = Some(PRE_RESET_DELTA);
            state.phase_frames += 1;
            if state.phase_frames >= PRE_RESET_DRAG_FRAMES {
                pending.button = Some((MouseButton::Right, ButtonState::Released));
                state.goto(Phase::PreResetReleaseWait, t);
            }
        }
        Phase::PreResetReleaseWait => {
            if t - state.phase_start >= WAIT_RELEASE {
                record_cursor_release(&mut state, cursor);
                state.pre_reset = Some(snap);
                pending.key = Some((KeyCode::Digit6, ButtonState::Pressed));
                state.pending_release_key = Some(KeyCode::Digit6);
                state.goto(Phase::Digit6Wait, t);
            }
        }
        Phase::Digit6Wait => {
            if t - state.phase_start >= WAIT_RESET {
                let pre = state.pre_reset.unwrap_or(snap);
                let rotated_before = pre.angle_to(&base) > MIN_ROT;
                let zoomed_before = (pre.distance - base.distance).abs() > ZOOM_BEFORE_TOL;
                let angle_left = snap.angle_to(&base);
                let dist_left = (snap.distance - base.distance).abs();
                let pos_left = snap.local_pos.distance(base.local_pos);
                let fov_left = (snap.fov - base.fov).abs();
                let reset_ok = angle_left < RESET_ANGLE_TOL
                    && dist_left < RESET_DIST_TOL
                    && pos_left < RESET_POS_TOL
                    && fov_left < RESET_FOV_TOL;
                let pass = rotated_before && zoomed_before && reset_ok;
                let before_note = if rotated_before && zoomed_before {
                    ""
                } else {
                    " (초기화 전 회전·확대가 적용되지 않음)"
                };
                record(
                    &mut state,
                    5,
                    pass,
                    format!(
                        "초기화 전 회전={:.2}deg 확대차={:.2}m | 후 각도차={:.2}deg 거리차={:.2}m 위치차={:.2}m fov차={:.4}deg{before_note}",
                        pre.angle_to(&base) / DEG,
                        (pre.distance - base.distance).abs(),
                        angle_left / DEG,
                        dist_left,
                        pos_left,
                        fov_left / DEG
                    ),
                );
                pending.key = Some((KeyCode::Digit1, ButtonState::Pressed));
                state.pending_release_key = Some(KeyCode::Digit1);
                state.goto(Phase::DriverWait, t);
            }
        }
        Phase::DriverWait => {
            if t - state.phase_start >= WAIT_VIEW {
                state.driver_base = Some(snap);
                state.goto(Phase::FovUp, t);
            }
        }
        Phase::FovUp => {
            pending.wheel_y = 1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= FOV_UP_FRAMES {
                state.goto(Phase::FovUpWait, t);
            }
        }
        Phase::FovUpWait => {
            if t - state.phase_start >= WAIT_SHORT {
                state.driver_up = Some(snap);
                state.goto(Phase::FovDown, t);
            }
        }
        Phase::FovDown => {
            pending.wheel_y = -1.0;
            pending.wheel_count = WHEEL_PER_FRAME;
            state.phase_frames += 1;
            if state.phase_frames >= FOV_DOWN_FRAMES {
                state.goto(Phase::FovDownWait, t);
            }
        }
        Phase::FovDownWait => {
            if t - state.phase_start >= WAIT_SHORT {
                let base_fov = state.driver_base.unwrap_or(snap).fov;
                let up_fov = state.driver_up.unwrap_or(snap).fov;
                let down_fov = snap.fov;
                let pass = up_fov < base_fov - MIN_FOV_STEP && down_fov > up_fov + MIN_FOV_STEP;
                record(
                    &mut state,
                    6,
                    pass,
                    format!(
                        "운전석 fov 기본={:.2}deg 휠위={:.2}deg 휠아래={:.2}deg",
                        base_fov / DEG,
                        up_fov / DEG,
                        down_fov / DEG
                    ),
                );
                let cursor_pass = state.cursor_hold_seen
                    && state.cursor_restore_seen
                    && state.cursor_hold_ok
                    && state.cursor_restore_ok;
                let cursor_detail = format!(
                    "{} / {}",
                    state.cursor_press_detail, state.cursor_release_detail
                );
                record(&mut state, 7, cursor_pass, cursor_detail);
                state.goto(Phase::Cooldown, t);
            }
        }
        Phase::Cooldown => {
            if t - state.phase_start >= COOLDOWN {
                finish(&mut state, &mut exit, None);
            }
        }
        Phase::Done => {}
    }
}
