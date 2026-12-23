// 실사 NPC 사람·차를 게임과 같은 조명·카메라로 보여 주고, `--bench`로 캡슐 NPC와 프레임당 작업 시간을 비교하는 예제
//! NPC model showcase and benchmark.
//!
//! Without arguments it lines up the eight real people (walking in place) and the six
//! car kinds in three paints, then saves still frames under `target/`: the people, the
//! cars, and per car kind a front view, the brake, the left and right signals, the near and
//! far models side by side, and a white front and rear view (not the bus). With
//! `BEVY_GARAGE_CAR_LOD=0` the near and far pairs are skipped. It exits with status 1 when
//! the models do not load within `LOAD_TIMEOUT_SECS`.
//!
//! With `--bench` it measures the frame work time for capsule NPCs and for real-model
//! NPCs. Work time runs from `First` to `Last`, just before the limiter, so the
//! limiter's sleep is never counted. Each scenario has 300 people and 60 cars, all in
//! view. Real people run with three LOD settings. The result is mean, p95 and p99 per
//! scenario, plus the raw frame and sleep means for reference.
//!
//!     cargo run --example npc_showcase
//!     cargo run --example npc_showcase -- --bench

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{PresentMode, Window, WindowPlugin, WindowResolution},
};
use bevy_garage::fps_limit::{limit_fps_system, FpsLimit, FpsLimitPlugin, TEST_FPS};
use bevy_garage_car::Car;
use bevy_garage_light::light_start_system;
use bevy_garage_world::{
    attach_car_far, signal_blink_on, spawn_car_model, spawn_person_model, spawn_vehicle_visual,
    vehicle_models_start_system, CarLightsPlugin, CarLodSettings, NpcModelAssets, NpcModelsPlugin,
    PersonGait, PersonLodSettings, VehicleKind, VehicleModels,
};
use std::{f32::consts::TAU, time::Instant};

/// Walk cycles per second for every walker (real and capsule).
const WALK_HZ: f32 = 1.2;
/// Capsule leg swing amplitude in radians (`LEG_SWING` in `pedestrian.rs`).
const CAPSULE_SWING: f32 = 0.45;
/// Capsule proportions, copied from `pedestrian.rs` (its constants are private).
const TORSO_RADIUS: f32 = 0.22;
const TORSO_LENGTH: f32 = 0.44;
const TORSO_CENTER_Y: f32 = 1.18;
const HEAD_RADIUS: f32 = 0.135;
const HEAD_CENTER_Y: f32 = 1.61;
const LEG_RADIUS: f32 = 0.10;
const LEG_LENGTH: f32 = 0.56;
const LEG_CENTER_OFFSET: f32 = LEG_LENGTH * 0.5 + LEG_RADIUS;
const HIP_Y: f32 = 0.80;
const HIP_X: f32 = 0.12;

/// Showcase lineup: eight people in a row at z = 0, facing +Z (toward the camera).
const SHOWCASE_PEOPLE: usize = 8;
const PERSON_SPACING: f32 = 1.8;
/// Showcase car rows, z positions, and body paint index per row (bus ignores paint).
const CAR_ROW_Z: [f32; 3] = [-28., -40., -52.];
const CAR_ROW_PAINT: [usize; 3] = [0, 4, 5];
const CAR_LINEUP_YAW: f32 = 0.32;
const CAR_LINEUP_GAP: f32 = 1.5;
/// Compare row: each kind as a near and a far model side by side, `PAIR_GAP` apart.
const COMPARE_ROW_Z: f32 = -66.;
const PAIR_GAP: f32 = 1.0;
const COMPARE_GAP: f32 = 2.0;
/// White row, behind the compare row. `WHITE_PAINT` is the `ecf0f1` index in `BODY_COLORS`.
/// The bus always takes its own paint, so it has no white view.
const WHITE_ROW_Z: f32 = -80.;
const WHITE_PAINT: usize = 2;

const SHOT_PEOPLE: &str = "target/npc_showcase_people.png";
const SHOT_PEOPLE_CLOSE: &str = "target/npc_showcase_people_close.png";
const SHOT_CARS: &str = "target/npc_showcase_cars.png";
const SETTLE_SECS: f32 = 2.0;
/// Pause after each camera or light change, and after each screenshot, so the next frame
/// shows the new state. Two pauses per shot keep 33 shots well under a minute.
const SHOT_GAP_SECS: f32 = 0.4;
/// Longest wait for the models before the run gives up with exit status 1.
const LOAD_TIMEOUT_SECS: f32 = 60.;

/// Bench layout: 300 walkers on a grid in front of the camera, 60 cars further away.
const BENCH_PEOPLE: usize = 300;
const BENCH_CARS: usize = 60;
const BENCH_WARMUP_SECS: f32 = 3.0;
const BENCH_MEASURE_SECS: f32 = 4.0;

/// Entities created for one bench scenario. Despawned before the next one starts.
#[derive(Component)]
struct BenchEntity;

/// Capsule walker legs, animated like `pedestrian_walk_system`.
#[derive(Component)]
struct CapsuleLegs {
    left: Entity,
    right: Entity,
    seed: f32,
}

#[derive(Resource)]
struct CapsuleAssets {
    torso: Handle<Mesh>,
    head: Handle<Mesh>,
    leg: Handle<Mesh>,
    shirt: Handle<StandardMaterial>,
    pants: Handle<StandardMaterial>,
    skin: Handle<StandardMaterial>,
}

#[derive(Clone, Copy)]
enum Crowd {
    /// Existing capsule NPCs and `spawn_vehicle_visual` cars.
    Capsule,
    /// Real person and car models, with the given LOD settings.
    Real(PersonLodSettings),
}

const SCENARIOS: [(&str, Crowd); 4] = [
    ("capsule", Crowd::Capsule),
    (
        "real_lod",
        Crowd::Real(PersonLodSettings {
            near_range: 30.,
            anim_range: 90.,
        }),
    ),
    (
        "real_all_near",
        Crowd::Real(PersonLodSettings {
            near_range: f32::MAX,
            anim_range: f32::MAX,
        }),
    ),
    (
        "real_all_far",
        Crowd::Real(PersonLodSettings {
            near_range: 0.,
            anim_range: f32::MAX,
        }),
    ),
];

#[derive(Resource, Default)]
struct BenchRun {
    index: usize,
    started: Option<f32>,
    work_ms: Vec<f32>,
    frame_ms: Vec<f32>,
    slept_ms: Vec<f32>,
    done: bool,
}

/// Start of the current frame, set in `First` (after the previous frame's limiter sleep).
#[derive(Resource)]
struct FrameStart(Instant);

impl Default for FrameStart {
    fn default() -> Self {
        Self(Instant::now())
    }
}

fn mark_frame_start(mut start: ResMut<FrameStart>) {
    start.0 = Instant::now();
}

#[derive(Default)]
struct ShowStage {
    spawned: bool,
    /// Elapsed time when the current wait started.
    wait_from: f32,
    shots: Vec<ShotSpec>,
    shot: usize,
    camera_set: bool,
    next_at: f32,
}

/// Marks the cars of the first lineup row. Their `Car` input drives the lights of each kind.
#[derive(Component)]
struct ShowcaseCar;

fn main() -> AppExit {
    let bench = std::env::args().any(|arg| arg == "--bench");
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — NPC Showcase".to_string(),
                resolution: WindowResolution::new(1600, 900),
                // Waiting for vsync would count as work; FpsLimitPlugin caps the frame rate.
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            ..default()
        }),
        FpsLimitPlugin(TEST_FPS),
        NpcModelsPlugin,
        CarLightsPlugin,
    ))
    .init_resource::<BenchRun>()
    .init_resource::<FrameStart>()
    .add_systems(First, mark_frame_start)
    .add_systems(
        Startup,
        (light_start_system, vehicle_models_start_system, setup_scene),
    )
    .add_systems(Update, walk_people);
    if bench {
        app.add_systems(Last, bench_system.before(limit_fps_system));
    } else {
        app.add_systems(Update, showcase_system);
    }
    app.run()
}

/// Game-like sky, floor and camera. Lights come from `light_start_system`.
fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.53, 0.81, 0.92)));
    commands.spawn((
        Name::new("npc-showcase-floor"),
        Mesh3d(meshes.add(Cuboid::new(400., 0.2, 400.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("6d747c").unwrap().into(),
            perceptual_roughness: 0.93,
            ..default()
        })),
        Transform::from_xyz(0., -0.1, -60.),
    ));
    commands.spawn((
        Name::new("npc-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 0.8,
            near: 0.01,
            far: 5000.,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        Transform::from_xyz(0., 1.5, 10.).looking_at(Vec3::new(0., 1., 0.), Vec3::Y),
    ));
    commands.insert_resource(CapsuleAssets {
        torso: meshes.add(Capsule3d::new(TORSO_RADIUS, TORSO_LENGTH)),
        head: meshes.add(Sphere::new(HEAD_RADIUS)),
        leg: meshes.add(Capsule3d::new(LEG_RADIUS, LEG_LENGTH)),
        shirt: materials.add(StandardMaterial {
            base_color: Srgba::hex("f39c12").unwrap().into(),
            perceptual_roughness: 0.8,
            ..default()
        }),
        pants: materials.add(StandardMaterial {
            base_color: Srgba::hex("2c3e50").unwrap().into(),
            perceptual_roughness: 0.85,
            ..default()
        }),
        skin: materials.add(StandardMaterial {
            base_color: Srgba::hex("e8b98a").unwrap().into(),
            perceptual_roughness: 0.75,
            ..default()
        }),
    });
}

/// Advances `PersonGait` on real people and sets leg angles on capsule walkers, from one clock.
fn walk_people(
    time: Res<Time>,
    mut real: Query<(Entity, &mut PersonGait)>,
    capsules: Query<&CapsuleLegs>,
    mut legs: Query<&mut Transform>,
) {
    let t = time.elapsed_secs();
    let dt = time.delta_secs();
    for (entity, mut gait) in &mut real {
        gait.advance(walk_value(t, entity.to_bits() as f32), dt);
    }
    for walker in &capsules {
        let swing = walk_value(t, walker.seed) * CAPSULE_SWING;
        set_capsule_leg(&mut legs, walker.left, HIP_X, swing);
        set_capsule_leg(&mut legs, walker.right, -HIP_X, -swing);
    }
}

/// Walk value in -1..1 for a walker with `seed`.
fn walk_value(t: f32, seed: f32) -> f32 {
    (t * TAU * WALK_HZ + seed * 0.61).sin()
}

fn set_capsule_leg(legs: &mut Query<&mut Transform>, leg: Entity, x: f32, swing: f32) {
    if let Ok(mut tf) = legs.get_mut(leg) {
        let rot = Quat::from_rotation_x(swing);
        tf.rotation = rot;
        tf.translation = Vec3::new(x, HIP_Y, 0.) + rot * Vec3::new(0., -LEG_CENTER_OFFSET, 0.);
    }
}

fn spawn_capsule_person(commands: &mut Commands, assets: &CapsuleAssets, pos: Vec3, seed: f32) {
    let root = commands
        .spawn((
            Name::new("capsule-npc"),
            BenchEntity,
            Transform::from_translation(pos),
            Visibility::Inherited,
        ))
        .id();
    commands.spawn((
        Mesh3d(assets.torso.clone()),
        MeshMaterial3d(assets.shirt.clone()),
        Transform::from_xyz(0., TORSO_CENTER_Y, 0.),
        ChildOf(root),
    ));
    commands.spawn((
        Mesh3d(assets.head.clone()),
        MeshMaterial3d(assets.skin.clone()),
        Transform::from_xyz(0., HEAD_CENTER_Y, 0.),
        ChildOf(root),
    ));
    let mut leg = || {
        commands
            .spawn((
                Mesh3d(assets.leg.clone()),
                MeshMaterial3d(assets.pants.clone()),
                Transform::default(),
                ChildOf(root),
            ))
            .id()
    };
    let left = leg();
    let right = leg();
    commands
        .entity(root)
        .insert(CapsuleLegs { left, right, seed });
}

/// Bench grid for person `i`: 30 columns, 1 m apart, rows 3 m apart, in front of the camera.
fn bench_person_pos(i: usize) -> Vec3 {
    let col = (i % 30) as f32;
    let row = (i / 30) as f32;
    Vec3::new((col - 14.5) * 1.0, 0., -3. - row * 3.)
}

/// Bench grid for car `j`: six kinds per row (one per column), rows 9 m apart.
fn bench_car(j: usize) -> (VehicleKind, Vec3, usize) {
    let kind = VehicleKind::ALL[j % VehicleKind::ALL.len()];
    let row = (j / VehicleKind::ALL.len()) as f32;
    let col = (j % VehicleKind::ALL.len()) as f32;
    let pos = Vec3::new((col - 2.5) * 12., kind.dims().height * 0.5, -45. - row * 9.);
    (kind, pos, j % 8)
}

fn spawn_bench_scenario(
    commands: &mut Commands,
    crowd: Crowd,
    capsule: &CapsuleAssets,
    npc: &NpcModelAssets,
    vehicles: &VehicleModels,
) {
    for i in 0..BENCH_PEOPLE {
        let pos = bench_person_pos(i);
        match crowd {
            Crowd::Capsule => {
                spawn_capsule_person(commands, capsule, pos, i as f32);
            }
            Crowd::Real(_) => {
                let parent = commands
                    .spawn((
                        Name::new("bench-person"),
                        BenchEntity,
                        Transform::from_translation(pos),
                        Visibility::Inherited,
                    ))
                    .id();
                spawn_person_model(commands, parent, npc, i as u8);
            }
        }
    }
    // Attached real scenes would turn `spawn_vehicle_visual` into real cars.
    let capsule_vehicles = vehicles.capsule_only();
    for j in 0..BENCH_CARS {
        let (kind, pos, paint) = bench_car(j);
        let parent = commands
            .spawn((
                Name::new("bench-car"),
                BenchEntity,
                Transform::from_translation(pos),
                Visibility::Inherited,
            ))
            .id();
        // Car centre height, as `spawn_vehicle_visual` expects in `ground_offset`.
        let center_y = kind.dims().height * 0.5;
        match crowd {
            Crowd::Capsule => {
                spawn_vehicle_visual(
                    commands,
                    parent,
                    &capsule_vehicles,
                    kind,
                    paint,
                    center_y,
                    true,
                );
            }
            Crowd::Real(_) => {
                spawn_car_model(commands, parent, npc, kind, paint, center_y, true);
            }
        }
    }
}

/// Runs the scenarios in order in `Last`, before the limiter, and records work time
/// (`FrameStart` to now) and the raw frame and sleep times for reference.
#[allow(clippy::too_many_arguments)]
fn bench_system(
    mut commands: Commands,
    time: Res<Time>,
    limit: Res<FpsLimit>,
    frame_start: Res<FrameStart>,
    server: Res<AssetServer>,
    npc: Option<Res<NpcModelAssets>>,
    vehicles: Option<Res<VehicleModels>>,
    capsule: Option<Res<CapsuleAssets>>,
    mut lod: ResMut<PersonLodSettings>,
    mut run: ResMut<BenchRun>,
    old: Query<Entity, With<BenchEntity>>,
    mut exit: MessageWriter<AppExit>,
) {
    if run.done {
        return;
    }
    let now = time.elapsed_secs();
    let ready = match (&npc, &vehicles, &capsule) {
        (Some(npc), Some(_), Some(_)) => npc.people_ready(&server) && npc.cars_ready(&server),
        _ => false,
    };
    match load_wait(now, ready) {
        LoadWait::Waiting => return,
        LoadWait::TimedOut => {
            eprintln!("NPC_BENCH models did not load within {LOAD_TIMEOUT_SECS} s");
            exit.write(AppExit::error());
            return;
        }
        LoadWait::Ready => {}
    }
    let (Some(npc), Some(vehicles), Some(capsule)) = (npc, vehicles, capsule) else {
        return;
    };
    let Some(&(name, crowd)) = SCENARIOS.get(run.index) else {
        run.done = true;
        exit.write(AppExit::Success);
        return;
    };
    let Some(started) = run.started else {
        for entity in &old {
            commands.entity(entity).despawn();
        }
        if let Crowd::Real(settings) = crowd {
            *lod = settings;
        }
        spawn_bench_scenario(&mut commands, crowd, &capsule, &npc, &vehicles);
        run.started = Some(now);
        run.work_ms.clear();
        run.frame_ms.clear();
        run.slept_ms.clear();
        return;
    };
    let elapsed = now - started;
    if elapsed < BENCH_WARMUP_SECS {
        return;
    }
    if elapsed < BENCH_WARMUP_SECS + BENCH_MEASURE_SECS {
        run.work_ms
            .push(frame_start.0.elapsed().as_secs_f32() * 1000.);
        run.frame_ms.push(time.delta_secs() * 1000.);
        run.slept_ms.push(limit.slept.as_secs_f32() * 1000.);
        return;
    }
    let mut sorted = run.work_ms.clone();
    sorted.sort_by(f32::total_cmp);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    println!(
        "NPC_BENCH scenario={name} frames={} work_mean_ms={:.2} work_p95_ms={:.2} work_p99_ms={:.2} frame_mean_ms={:.2} slept_mean_ms={:.2}",
        sorted.len(),
        mean(&sorted),
        percentile(&sorted, 0.95),
        percentile(&sorted, 0.99),
        mean(&run.frame_ms),
        mean(&run.slept_ms),
    );
    run.index += 1;
    run.started = None;
}

/// Nearest-rank percentile of an ascending slice (0 when empty).
fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.;
    }
    let idx = ((sorted.len() as f32 * q).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

/// Light state of the showcase cars during one still frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ShowLight {
    Idle,
    Brake,
    /// Steering left (negative input, as for the player): the left signal blinks.
    TurnLeft,
    /// Steering right (positive input): the right signal blinks.
    TurnRight,
}

/// One still frame: the camera, the lineup's light state, the blink phase to wait for
/// (`Some(true)` = lit half) and the file to save.
#[derive(Clone, Debug)]
struct ShotSpec {
    camera: Transform,
    light: ShowLight,
    blink_lit: Option<bool>,
    path: String,
}

fn still(camera: Transform, path: &str) -> ShotSpec {
    ShotSpec {
        camera,
        light: ShowLight::Idle,
        blink_lit: None,
        path: path.to_string(),
    }
}

/// Shots in order: the wide views, then per car kind a front 3/4 view, the brake from the
/// rear right, the left and right signals from the rear left and rear right, and, when the
/// far models are on, the near and far models side by side from the rear. Every kind but the
/// bus also gets a front and a rear 3/4 view of its plain white car.
fn showcase_shots(far_pairs: bool) -> Vec<ShotSpec> {
    let mut shots = vec![
        still(people_wide_camera(), SHOT_PEOPLE),
        still(people_close_camera(), SHOT_PEOPLE_CLOSE),
        still(cars_camera(), SHOT_CARS),
    ];
    for (index, kind) in VehicleKind::ALL.iter().enumerate() {
        let name = format!("{kind:?}").to_lowercase();
        let path = |view: &str| format!("target/npc_showcase_{name}_{view}.png");
        let lineup = |rear, from_left| kind_close_camera(CAR_ROW_Z[0], index, rear, from_left);
        shots.push(still(lineup(false, false), &path("front")));
        shots.push(ShotSpec {
            camera: lineup(true, false),
            light: ShowLight::Brake,
            blink_lit: None,
            path: path("brake"),
        });
        shots.push(ShotSpec {
            camera: lineup(true, true),
            light: ShowLight::TurnLeft,
            blink_lit: Some(true),
            path: path("left"),
        });
        shots.push(ShotSpec {
            camera: lineup(true, false),
            light: ShowLight::TurnRight,
            blink_lit: Some(true),
            path: path("right"),
        });
        if far_pairs {
            shots.push(still(compare_camera(index), &path("near_far")));
        }
        if *kind != VehicleKind::Bus {
            let white = |rear| kind_close_camera(WHITE_ROW_Z, index, rear, false);
            shots.push(still(white(false), &path("white_front")));
            shots.push(still(white(true), &path("white_rear")));
        }
    }
    shots
}

/// Sets the input of every car of the first lineup row, which drives its lights.
fn set_row_lights(cars: &mut Query<&mut Car, With<ShowcaseCar>>, light: ShowLight) {
    let (brake, steering) = match light {
        ShowLight::Idle => (0., 0.),
        ShowLight::Brake => (1., 0.),
        ShowLight::TurnLeft => (0., -0.5),
        ShowLight::TurnRight => (0., 0.5),
    };
    for mut car in cars.iter_mut() {
        car.brake = brake;
        car.steering = steering;
    }
}

/// Name Bevy gives the far visual of a car (`attach_car_far`).
const FAR_VISUAL_NAME: &str = "vehicle-visual-far";

/// Outcome of one wait for models.
#[derive(Debug, PartialEq, Eq)]
enum LoadWait {
    Waiting,
    Ready,
    TimedOut,
}

/// Keeps waiting until the models are ready, and gives up once `LOAD_TIMEOUT_SECS` pass.
fn load_wait(waited_secs: f32, ready: bool) -> LoadWait {
    if ready {
        LoadWait::Ready
    } else if waited_secs >= LOAD_TIMEOUT_SECS {
        LoadWait::TimedOut
    } else {
        LoadWait::Waiting
    }
}

/// True when every far visual of the compare row has its scene instanced (it has children).
fn far_models_ready(far_visuals: &Query<(&Name, Has<Children>)>) -> bool {
    let instanced: Vec<bool> = far_visuals
        .iter()
        .filter(|(name, _)| name.as_str() == FAR_VISUAL_NAME)
        .map(|(_, has_scene)| has_scene)
        .collect();
    instanced.len() == VehicleKind::ALL.len() && instanced.iter().all(|&has| has)
}

/// Lineup for the screenshots. Spawns once the near models are ready, waits for the far
/// models of the compare row, then for each shot sets the camera and the lights, waits, and
/// saves the frame. Exits with status 1 when a model set does not load in time.
#[allow(clippy::too_many_arguments)]
fn showcase_system(
    mut commands: Commands,
    time: Res<Time>,
    server: Res<AssetServer>,
    npc: Option<Res<NpcModelAssets>>,
    mut lod: ResMut<CarLodSettings>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
    mut cars: Query<&mut Car, With<ShowcaseCar>>,
    far_visuals: Query<(&Name, Has<Children>)>,
    mut show: Local<ShowStage>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    let waited = now - show.wait_from;
    if !show.spawned {
        let people_ready = npc.as_ref().is_some_and(|npc| npc.people_ready(&server));
        let cars_ready = npc.as_ref().is_some_and(|npc| npc.cars_ready(&server));
        match load_wait(waited, people_ready && cars_ready) {
            LoadWait::Waiting => {}
            LoadWait::TimedOut => {
                eprintln!(
                    "NPC_SHOWCASE models did not load within {LOAD_TIMEOUT_SECS} s: people_ready={people_ready} cars_ready={cars_ready}"
                );
                exit.write(AppExit::error());
            }
            LoadWait::Ready => {
                if let Some(npc) = npc.as_deref() {
                    spawn_showcase(&mut commands, npc, &mut lod);
                }
                show.spawned = true;
                show.wait_from = now;
            }
        }
        return;
    }
    if show.shots.is_empty() {
        let far_ready = !lod.enabled || far_models_ready(&far_visuals);
        match load_wait(waited, far_ready) {
            LoadWait::Waiting => {}
            LoadWait::TimedOut => {
                eprintln!(
                    "NPC_SHOWCASE far car models did not load within {LOAD_TIMEOUT_SECS} s"
                );
                exit.write(AppExit::error());
            }
            LoadWait::Ready => {
                show.shots = showcase_shots(lod.enabled);
                show.next_at = now + SETTLE_SECS;
            }
        }
        return;
    }
    if now < show.next_at {
        return;
    }
    let Some(shot) = show.shots.get(show.shot).cloned() else {
        exit.write(AppExit::Success);
        return;
    };
    if !show.camera_set {
        if let Ok(mut tf) = camera.single_mut() {
            *tf = shot.camera;
        }
        set_row_lights(&mut cars, shot.light);
        show.camera_set = true;
        show.next_at = now + SHOT_GAP_SECS;
        return;
    }
    if let Some(lit) = shot.blink_lit {
        if signal_blink_on(now) != lit {
            return;
        }
    }
    println!("SCREENSHOT {}", shot.path);
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(shot.path));
    show.shot += 1;
    show.camera_set = false;
    show.next_at = now + SHOT_GAP_SECS;
}

fn people_wide_camera() -> Transform {
    Transform::from_xyz(0., 1.45, 10.).looking_at(Vec3::new(0., 0.95, 0.), Vec3::Y)
}

/// Side-front view of the first person, so the stride and foot contact show.
fn people_close_camera() -> Transform {
    let x0 = person_x(0);
    Transform::from_xyz(x0 + 1.4, 1.1, 2.2).looking_at(Vec3::new(x0, 0.95, 0.), Vec3::Y)
}

fn cars_camera() -> Transform {
    Transform::from_xyz(4.2, 13.5, -4.).looking_at(Vec3::new(0.5, 1.8, -40.), Vec3::Y)
}

/// Eye-height 3/4 view of one kind in its lineup slot, from the car's left (`from_left`) or
/// right side, at the front (`rear == false`) or the rear, at a distance from the body size.
fn kind_close_camera(row_z: f32, index: usize, rear: bool, from_left: bool) -> Transform {
    let dims = VehicleKind::ALL[index].dims();
    let center = Vec3::new(lineup_x()[index], 0., row_z);
    let z = dims.length * 0.5 + 1.8;
    let side = if from_left { 1. } else { -1. };
    let local_eye = Vec3::new(side * (dims.width * 0.5 + 1.8), 1.6, if rear { -z } else { z });
    let yaw = Quat::from_rotation_y(CAR_LINEUP_YAW);
    let eye = center + yaw * local_eye;
    Transform::from_translation(eye).looking_at(center + Vec3::Y * dims.height * 0.45, Vec3::Y)
}

/// Straight rear view of one compare pair, at the lineup yaw. The rear face of the pair sits
/// 5 m from the camera, so both bodies fit the frame without the near corners distorting.
fn compare_camera(index: usize) -> Transform {
    let dims = VehicleKind::ALL[index].dims();
    let center = Vec3::new(compare_x()[index], 0., COMPARE_ROW_Z);
    let local_eye = Vec3::new(0., 1.6, -(dims.length * 0.5 + 5.));
    let eye = center + Quat::from_rotation_y(CAR_LINEUP_YAW) * local_eye;
    Transform::from_translation(eye).looking_at(center + Vec3::Y * dims.height * 0.45, Vec3::Y)
}

fn person_x(i: usize) -> f32 {
    (i as f32 - (SHOWCASE_PEOPLE as f32 - 1.) * 0.5) * PERSON_SPACING
}

/// Centre x of each slot in a row of slots with these widths, left to right.
fn row_centres(widths: [f32; 6], gap: f32) -> [f32; 6] {
    let total = widths.iter().sum::<f32>() + gap * (widths.len() - 1) as f32;
    let mut cursor = -total * 0.5;
    widths.map(|width| {
        let x = cursor + width * 0.5;
        cursor += width + gap;
        x
    })
}

/// Half-width of one car's footprint along the world x axis, with the lineup yaw.
fn footprint_half_x(kind: VehicleKind) -> f32 {
    let d = kind.dims();
    d.width * 0.5 * CAR_LINEUP_YAW.cos().abs() + d.length * 0.5 * CAR_LINEUP_YAW.sin().abs()
}

/// Centre x of each kind in one car row (the same for every row), left to right.
fn lineup_x() -> [f32; 6] {
    row_centres(
        VehicleKind::ALL.map(|kind| 2. * footprint_half_x(kind)),
        CAR_LINEUP_GAP,
    )
}

/// Offset of each car of a compare pair from the pair centre, along the car's own x axis.
fn pair_offset(width: f32) -> f32 {
    (width + PAIR_GAP) * 0.5
}

/// Centre x of each compare pair in the compare row, left to right.
fn compare_x() -> [f32; 6] {
    row_centres(
        VehicleKind::ALL.map(|kind| {
            let offset = pair_offset(kind.dims().width) * CAR_LINEUP_YAW.cos().abs();
            2. * (footprint_half_x(kind) + offset)
        }),
        COMPARE_GAP,
    )
}

/// Spawns the people, the lineup rows and the compare row. The first lineup row carries
/// `ShowcaseCar`. The compare row has a near model (no LOD) and a far model (`attach_car_far`)
/// per kind, with the same yaw and paint. The far range is zero, so the far model shows at
/// every distance.
fn spawn_showcase(commands: &mut Commands, npc: &NpcModelAssets, lod: &mut CarLodSettings) {
    for i in 0..SHOWCASE_PEOPLE {
        let parent = commands
            .spawn((
                Name::new("showcase-person"),
                Transform::from_xyz(person_x(i), 0., 0.),
                Visibility::Inherited,
            ))
            .id();
        spawn_person_model(commands, parent, npc, i as u8);
    }
    let yaw = Quat::from_rotation_y(CAR_LINEUP_YAW);
    let xs = lineup_x();
    for (row, &z) in CAR_ROW_Z.iter().enumerate() {
        let paint = CAR_ROW_PAINT[row];
        for (kind, &x) in VehicleKind::ALL.iter().zip(&xs) {
            let dims = kind.dims();
            let mut spawned = commands.spawn((
                Name::new(format!("showcase-{kind:?}")),
                Transform::from_xyz(x, dims.height * 0.5, z).with_rotation(yaw),
                Visibility::Inherited,
            ));
            if row == 0 {
                spawned.insert((ShowcaseCar, Car::default()));
            }
            let parent = spawned.id();
            spawn_car_model(commands, parent, npc, *kind, paint, dims.height * 0.5, true);
        }
    }
    // Plain white cars. The bus always takes its own paint, so it is left out.
    for (kind, &x) in VehicleKind::ALL.iter().zip(&xs) {
        if *kind == VehicleKind::Bus {
            continue;
        }
        let dims = kind.dims();
        let parent = commands
            .spawn((
                Name::new(format!("showcase-white-{kind:?}")),
                Transform::from_xyz(x, dims.height * 0.5, WHITE_ROW_Z).with_rotation(yaw),
                Visibility::Inherited,
            ))
            .id();
        spawn_car_model(commands, parent, npc, *kind, WHITE_PAINT, dims.height * 0.5, true);
    }
    // The compare row needs the far models. Without them there is no far view to compare.
    if !lod.enabled {
        return;
    }
    lod.far_range = 0.;
    let xs = compare_x();
    for (kind, &x) in VehicleKind::ALL.iter().zip(&xs) {
        let dims = kind.dims();
        let half_h = dims.height * 0.5;
        let centre = Vec3::new(x, half_h, COMPARE_ROW_Z);
        let offset = pair_offset(dims.width);
        let paint = CAR_ROW_PAINT[0];
        for far in [false, true] {
            let sign = if far { 1. } else { -1. };
            let label = if far { "far" } else { "near" };
            let parent = commands
                .spawn((
                    Name::new(format!("compare-{kind:?}-{label}")),
                    Transform::from_translation(centre + yaw * Vec3::new(sign * offset, 0., 0.))
                        .with_rotation(yaw),
                    Visibility::Inherited,
                ))
                .id();
            let near = spawn_car_model(commands, parent, npc, *kind, paint, half_h, true);
            if far {
                attach_car_far(commands, parent, near, npc, *kind, paint, half_h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_garage_world::BODY_COLORS;
    use std::collections::HashSet;

    /// Half period of the turn signal blink (`car_lights`), used to estimate the run time.
    const BLINK_WAIT_SECS: f32 = 0.35;

    #[test]
    fn every_kind_has_front_brake_left_right_and_pair_shots() {
        let shots = showcase_shots(true);
        for (index, kind) in VehicleKind::ALL.iter().enumerate() {
            let name = format!("{kind:?}").to_lowercase();
            let find = |view: &str| {
                let path = format!("target/npc_showcase_{name}_{view}.png");
                shots
                    .iter()
                    .find(|shot| shot.path == path)
                    .unwrap_or_else(|| panic!("missing shot {path}"))
            };
            let brake = find("brake");
            assert_eq!((brake.light, brake.blink_lit), (ShowLight::Brake, None));
            let left = find("left");
            assert_eq!((left.light, left.blink_lit), (ShowLight::TurnLeft, Some(true)));
            let right = find("right");
            assert_eq!((right.light, right.blink_lit), (ShowLight::TurnRight, Some(true)));
            find("front");
            find("near_far");
            if *kind != VehicleKind::Bus {
                find("white_front");
                find("white_rear");
            }

            // Left is the car's +X side and right its -X side, in the lineup yaw frame.
            let centre = Vec3::new(lineup_x()[index], 0., CAR_ROW_Z[0]);
            let local = |shot: &ShotSpec| {
                Quat::from_rotation_y(CAR_LINEUP_YAW).inverse() * (shot.camera.translation - centre)
            };
            assert!(local(left).x > 0., "{kind:?} left camera {:?}", local(left));
            assert!(local(right).x < 0., "{kind:?} right camera {:?}", local(right));
            assert!(local(brake).x < 0., "{kind:?} brake camera {:?}", local(brake));
            assert!(local(left).z < 0. && local(right).z < 0.);
        }
    }

    #[test]
    fn white_views_cover_every_kind_but_the_bus() {
        assert_eq!(BODY_COLORS[WHITE_PAINT], "ecf0f1");
        let shots = showcase_shots(false);
        for kind in VehicleKind::ALL {
            let name = format!("{kind:?}").to_lowercase();
            for view in ["white_front", "white_rear"] {
                let path = format!("target/npc_showcase_{name}_{view}.png");
                let shot = shots.iter().any(|shot| shot.path == path);
                assert_eq!(shot, kind != VehicleKind::Bus, "{path}");
            }
        }
    }

    #[test]
    fn near_far_pairs_are_shot_only_when_the_far_models_are_on() {
        let pairs = |shots: &[ShotSpec]| {
            shots.iter().filter(|shot| shot.path.ends_with("_near_far.png")).count()
        };
        assert_eq!(pairs(&showcase_shots(true)), VehicleKind::ALL.len());
        assert_eq!(pairs(&showcase_shots(false)), 0);
    }

    #[test]
    fn shot_paths_are_unique_and_the_run_fits_a_minute() {
        let shots = showcase_shots(true);
        let unique: HashSet<&str> = shots.iter().map(|shot| shot.path.as_str()).collect();
        assert_eq!(unique.len(), shots.len());
        let estimate = SETTLE_SECS + shots.len() as f32 * (2. * SHOT_GAP_SECS + BLINK_WAIT_SECS);
        assert!(estimate < 60., "estimated {estimate} s");
    }

    #[test]
    fn load_wait_gives_up_only_after_the_limit_and_ready_always_wins() {
        assert_eq!(load_wait(LOAD_TIMEOUT_SECS - 0.1, false), LoadWait::Waiting);
        assert_eq!(load_wait(LOAD_TIMEOUT_SECS, false), LoadWait::TimedOut);
        assert_eq!(load_wait(LOAD_TIMEOUT_SECS + 5., true), LoadWait::Ready);
    }
}
