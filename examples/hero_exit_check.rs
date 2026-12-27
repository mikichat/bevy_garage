// 차에서 내린 직후 프레임마다 옛 도형과 주인공 GLB가 함께 보이는 겹침을 세어 판정하는 예제
//! Runs the open-world game, gets out of the car (F), re-enters 2.5 s later, and
//! gets out again 1 s after that. On every frame after each exit (in `Last`,
//! after visibility propagation) it reads the shape root (`FootRig::visual_root`,
//! found as the character's direct `FootPart` child), the `hero-scene`
//! `InheritedVisibility` and `HeroRig::is_ready()`, then counts frames where
//! both, only the shape, only the hero, or neither are visible.
//!
//! Run with:
//!
//!     cargo run --example hero_exit_check
//!
//! At each exit it also spawns a remote-player-like on-foot visual about 2 m
//! front-left of the local character, using `spawn_foot_character_visual` under a
//! `remote-player` root exactly as `net_client` does for a remote foot body,
//! and despawns it when re-entering. Its shape and hero visibility are counted
//! separately into `HERO_EXIT remote exit=...` lines and checked with the same
//! criteria as the local character.
//!
//! Saves frames 1, 2, 4, 8, 15, 30, 60 and 90 after each exit to
//! `target/hero_exit_<exit>_<frame>.png` (showing both characters), prints four
//! `HERO_EXIT` lines and `result=PASS|FAIL`, and exits with status 0 on PASS,
//! 1 on FAIL. When the exe is run directly, set `BEVY_ASSET_ROOT` to the
//! repository root.

use std::time::Instant;

use bevy::{
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowFocused, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_world::{
    enter_exit_car_system, hero::HeroRig, spawn_foot_character_visual, FootCharacter, FootPart,
    FootRig,
};

/// Virtual time when F is pressed to leave the car for the first time.
const EXIT1_AT: f32 = 4.0;
/// Virtual time when F is pressed to re-enter the parked car.
const REENTER_AT: f32 = EXIT1_AT + 2.5;
/// Virtual time when F is pressed to leave the car the second time.
const EXIT2_AT: f32 = REENTER_AT + 1.0;
/// Virtual time to end the second observation: frame 90 needs 1.5 s, and the
/// last screenshot request needs time to be written before exiting.
const EXIT2_END: f32 = EXIT2_AT + 2.2;
/// Wall-clock limit so a stalled run still ends within 30 s.
const WALL_LIMIT_SECS: f32 = 25.0;
/// Frames after each exit whose screenshots are saved.
const SHOT_FRAMES: [u32; 8] = [1, 2, 4, 8, 15, 30, 60, 90];
/// Largest allowed count of frames where neither model is visible.
const MAX_NONE_FRAMES: u32 = 3;
/// Sideways (screen-left) and forward offsets (m) of the stand-in remote visual;
/// together 2.1 m from the local character, clear of the parked car and in view.
const REMOTE_SIDE_OFFSET: f32 = 1.5;
const REMOTE_FORWARD_OFFSET: f32 = 1.5;

/// Frame counts for one exit, split by which of the shape and the hero show.
#[derive(Clone, Copy, Default)]
struct Counts {
    both: u32,
    shape_only: u32,
    hero_only: u32,
    none: u32,
}

#[derive(Resource)]
struct Run {
    started: Instant,
    release_f: bool,
    exit_pressed: [bool; 2],
    reenter_pressed: bool,
    /// Index of the exit currently being observed while the player is on foot.
    active_exit: Option<usize>,
    frames: [u32; 2],
    counts: [Counts; 2],
    /// Root of the remote-player-like stand-in while the local player is on foot.
    remote_root: Option<Entity>,
    remote_frames: [u32; 2],
    remote_counts: [Counts; 2],
    done: bool,
}

impl Default for Run {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            release_f: false,
            exit_pressed: [false; 2],
            reenter_pressed: false,
            active_exit: None,
            frames: [0; 2],
            counts: [Counts::default(); 2],
            remote_root: None,
            remote_frames: [0; 2],
            remote_counts: [Counts::default(); 2],
            done: false,
        }
    }
}

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Hero Exit Check".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    open_world_app(&mut app)
        .init_resource::<Run>()
        .add_systems(PreUpdate, (ignore_focus, script_input.after(InputSystems)))
        .add_systems(Update, spawn_remote_on_exit.after(enter_exit_car_system))
        .add_systems(Last, observe_exit);
    app.run()
}

/// The game zeroes the pedals when the window loses focus; this check drives
/// itself, so another window in front must not interfere.
fn ignore_focus(mut events: ResMut<Messages<WindowFocused>>) {
    events.clear();
}

/// Presses F to exit at 4 s, re-enter at 6.5 s, and exit again at 7.5 s.
fn script_input(time: Res<Time>, mut keys: ResMut<ButtonInput<KeyCode>>, mut run: ResMut<Run>) {
    if run.release_f {
        keys.release(KeyCode::KeyF);
        run.release_f = false;
    }
    let t = time.elapsed_secs();
    if !run.exit_pressed[0] && t >= EXIT1_AT {
        press_f(&mut keys, &mut run, 0, t);
    } else if !run.reenter_pressed && t >= REENTER_AT {
        keys.press(KeyCode::KeyF);
        run.release_f = true;
        run.reenter_pressed = true;
        run.active_exit = None;
        println!("PRESS enter t={t:.2}");
    } else if !run.exit_pressed[1] && t >= EXIT2_AT {
        press_f(&mut keys, &mut run, 1, t);
    }
}

/// Presses F for one frame and starts observing the given exit.
fn press_f(keys: &mut ButtonInput<KeyCode>, run: &mut Run, exit: usize, t: f32) {
    keys.press(KeyCode::KeyF);
    run.release_f = true;
    run.exit_pressed[exit] = true;
    run.active_exit = Some(exit);
    println!("PRESS exit={} t={t:.2}", exit + 1);
}

/// Spawns the remote-player-like stand-in when the local character exits, and
/// despawns it when the script starts re-entering the car.
fn spawn_remote_on_exit(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut run: ResMut<Run>,
    characters: Query<&Transform, With<FootCharacter>>,
    cameras: Query<&GlobalTransform, With<Camera>>,
) {
    if run.active_exit.is_none() {
        if let Some(root) = run.remote_root.take() {
            if let Ok(mut entity) = commands.get_entity(root) {
                entity.try_despawn();
            }
        }
        return;
    }
    if run.remote_root.is_some() {
        return;
    }
    let Ok(local) = characters.single() else {
        return;
    };
    // Put the stand-in about 2 m front-left of the local character: screen-left
    // is the open road, and the forward offset keeps it in view even when lane
    // traffic passes beside the parked car.
    let screen_right = cameras
        .single()
        .ok()
        .map(|camera| {
            let right = *camera.right();
            Vec3::new(right.x, 0.0, right.z).normalize_or_zero()
        })
        .filter(|right| *right != Vec3::ZERO)
        .unwrap_or_else(|| {
            let right = *local.right();
            Vec3::new(right.x, 0.0, right.z).normalize_or_zero()
        });
    // The character model faces local +Z (Bevy's `forward()` is camera -Z).
    let forward = {
        let forward = local.rotation * Vec3::Z;
        Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero()
    };
    let translation = local.translation - screen_right * REMOTE_SIDE_OFFSET
        + forward * REMOTE_FORWARD_OFFSET;
    let root = spawn_remote_like(
        &mut commands,
        &mut meshes,
        &mut materials,
        Transform::from_translation(translation).with_rotation(local.rotation),
    );
    run.remote_root = Some(root);
}

/// Mirrors `net_client`'s remote foot body: a `remote-player` root holding the
/// pose, and a `spawn_foot_character_visual` child attached with `ChildOf` at
/// identity. The remote gait component is crate-private and only animates the
/// limbs, so a standing stand-in does not need it.
fn spawn_remote_like(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    pose: Transform,
) -> Entity {
    let root = commands
        .spawn((
            Name::new("remote-player-check"),
            pose,
            Visibility::Inherited,
        ))
        .id();
    let visual = spawn_foot_character_visual(
        commands,
        meshes,
        materials,
        Transform::IDENTITY,
        None,
    );
    commands.entity(visual).insert(ChildOf(root));
    root
}

/// Visibility state of one foot character: its primitive shape root and its
/// ready hero scene.
fn visible_state(
    character: Entity,
    rig: Option<&HeroRig>,
    children: &Query<&Children>,
    parts: &Query<(), With<FootPart>>,
    scenes: &Query<(&Name, &InheritedVisibility, &ChildOf)>,
    visibilities: &Query<&InheritedVisibility>,
) -> (bool, bool) {
    // `FootRig::visual_root` is private; it is the character's direct child
    // that carries `FootPart` (the hero scene is the other child).
    let mut shape_visible = false;
    if let Ok(kids) = children.get(character) {
        for kid in kids.iter() {
            if parts.contains(kid) {
                shape_visible = visibilities.get(kid).is_ok_and(|v| v.get());
                break;
            }
        }
    }
    let hero_scene_visible = scenes.iter().any(|(name, visibility, parent)| {
        name.as_str() == "hero-scene"
            && parent.parent() == character
            && visibility.get()
    });
    let hero_ready = rig.is_some_and(|rig| rig.is_ready());
    (shape_visible, hero_scene_visible && hero_ready)
}

fn add_frame(counts: &mut Counts, shape_visible: bool, hero_visible: bool) {
    match (shape_visible, hero_visible) {
        (true, true) => counts.both += 1,
        (true, false) => counts.shape_only += 1,
        (false, true) => counts.hero_only += 1,
        (false, false) => counts.none += 1,
    }
}

/// Counts visibility after each exit, requests screenshots, and finishes the run.
#[allow(clippy::too_many_arguments)]
fn observe_exit(
    mut commands: Commands,
    time: Res<Time>,
    mut run: ResMut<Run>,
    characters: Query<(Entity, Option<&HeroRig>), With<FootCharacter>>,
    remote_visuals: Query<(Entity, &ChildOf, Option<&HeroRig>), With<FootRig>>,
    children: Query<&Children>,
    parts: Query<(), With<FootPart>>,
    scenes: Query<(&Name, &InheritedVisibility, &ChildOf)>,
    visibilities: Query<&InheritedVisibility>,
    mut exit: MessageWriter<AppExit>,
) {
    let t = time.elapsed_secs();
    if run.done {
        return;
    }

    if let Some(exit_index) = run.active_exit {
        if let Ok((character, rig)) = characters.single() {
            let (shape_visible, hero_visible) = visible_state(
                character,
                rig,
                &children,
                &parts,
                &scenes,
                &visibilities,
            );

            run.frames[exit_index] += 1;
            let frame = run.frames[exit_index];
            add_frame(&mut run.counts[exit_index], shape_visible, hero_visible);
            if SHOT_FRAMES.contains(&frame) {
                let path = format!("target/hero_exit_{}_{}.png", exit_index + 1, frame);
                println!("SCREENSHOT {path} t={t:.2}");
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk(path));
            }
        }
        if let Some(root) = run.remote_root {
            for (visual, parent, rig) in &remote_visuals {
                if parent.parent() != root {
                    continue;
                }
                let (shape_visible, hero_visible) = visible_state(
                    visual,
                    rig,
                    &children,
                    &parts,
                    &scenes,
                    &visibilities,
                );
                run.remote_frames[exit_index] += 1;
                add_frame(
                    &mut run.remote_counts[exit_index],
                    shape_visible,
                    hero_visible,
                );
            }
        }
    }

    let time_up = run.exit_pressed[1] && t >= EXIT2_END;
    let wall_timeout = run.started.elapsed().as_secs_f32() >= WALL_LIMIT_SECS;
    if !(time_up || wall_timeout) {
        return;
    }
    run.done = true;

    let both_exited = run.exit_pressed.iter().all(|&pressed| pressed);
    let observed = run.frames.iter().all(|&frames| frames > 0);
    let clean = run.counts.iter().all(|c| {
        c.both == 0 && c.shape_only == 0 && c.none <= MAX_NONE_FRAMES
    });
    let remote_observed = run.remote_frames.iter().all(|&frames| frames > 0);
    let remote_clean = run.remote_counts.iter().all(|c| {
        c.both == 0 && c.shape_only == 0 && c.none <= MAX_NONE_FRAMES
    });
    let pass = both_exited && observed && clean && remote_observed && remote_clean && !wall_timeout;
    for (index, c) in run.counts.iter().enumerate() {
        println!(
            "HERO_EXIT exit={} both={} shape_only={} hero_only={} none={}",
            index + 1,
            c.both,
            c.shape_only,
            c.hero_only,
            c.none
        );
    }
    for (index, c) in run.remote_counts.iter().enumerate() {
        println!(
            "HERO_EXIT remote exit={} both={} shape_only={} hero_only={} none={}",
            index + 1,
            c.both,
            c.shape_only,
            c.hero_only,
            c.none
        );
    }
    println!("result={}", if pass { "PASS" } else { "FAIL" });
    if pass {
        exit.write(AppExit::Success);
    } else {
        exit.write(AppExit::error());
    }
}
