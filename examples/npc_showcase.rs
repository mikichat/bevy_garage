// 실사 NPC 사람·차를 게임과 같은 조명·카메라로 보여 주고, `--bench`로 캡슐 NPC와 프레임당 작업 시간을 비교하는 예제
//! NPC model showcase and benchmark.
//!
//! Without arguments it lines up the eight real people (walking in place) and the six
//! car kinds in three paints, saves `target/npc_showcase_{people,people_close,cars}.png`
//! and exits.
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
    signal_blink_on, spawn_car_model, spawn_person_model, spawn_vehicle_visual,
    vehicle_models_start_system, CarLightsPlugin, NpcModelAssets, NpcModelsPlugin, PersonGait,
    PersonLodSettings, VehicleKind, VehicleModels,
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

const SHOT_PEOPLE: &str = "target/npc_showcase_people.png";
const SHOT_PEOPLE_CLOSE: &str = "target/npc_showcase_people_close.png";
const SHOT_CARS: &str = "target/npc_showcase_cars.png";
const SETTLE_SECS: f32 = 2.0;
const SHOT_GAP_SECS: f32 = 1.0;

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
    shots: Vec<ShotSpec>,
    shot: usize,
    camera_set: bool,
    next_at: f32,
}

/// Marks the showcase sedan in the first row; its `Car` input drives the sedan's lights.
#[derive(Component)]
struct ShowcaseSedan;

fn main() {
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
    app.run();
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

/// Sets `PersonGait` on real people and leg angles on capsule walkers, from one clock.
fn walk_people(
    time: Res<Time>,
    mut real: Query<(Entity, &mut PersonGait)>,
    capsules: Query<&CapsuleLegs>,
    mut legs: Query<&mut Transform>,
) {
    let t = time.elapsed_secs();
    for (entity, mut gait) in &mut real {
        gait.swing = walk_value(t, entity.to_bits() as f32);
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
    let (Some(npc), Some(vehicles), Some(capsule)) = (npc, vehicles, capsule) else {
        return;
    };
    if !(npc.people_ready(&server) && npc.cars_ready(&server)) {
        return;
    }
    let now = time.elapsed_secs();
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

/// Light state of the showcase sedan during one still frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SedanLight {
    Idle,
    Brake,
    /// Steering left: the left signal blinks.
    TurnLeft,
}

/// One still frame: the camera, the sedan's light state, the blink phase to wait for
/// (`Some(true)` = lit half) and the file to save.
#[derive(Clone, Debug)]
struct ShotSpec {
    camera: Transform,
    light: SedanLight,
    blink_lit: Option<bool>,
    path: String,
}

fn still(camera: Transform, path: &str) -> ShotSpec {
    ShotSpec {
        camera,
        light: SedanLight::Idle,
        blink_lit: None,
        path: path.to_string(),
    }
}

/// Shots in order: the wide views, then each kind at eye height from the front-left and
/// the rear-left (3/4 views), then the sedan's brake and turn signal off and on from the
/// same rear 3/4 view as the sedan's rear close-up.
fn showcase_shots() -> Vec<ShotSpec> {
    let mut shots = vec![
        still(people_wide_camera(), SHOT_PEOPLE),
        still(people_close_camera(), SHOT_PEOPLE_CLOSE),
        still(cars_camera(), SHOT_CARS),
    ];
    for (index, kind) in VehicleKind::ALL.iter().enumerate() {
        let name = format!("{kind:?}").to_lowercase();
        shots.push(still(
            kind_close_camera(index, false),
            &format!("target/npc_showcase_{name}_front_close.png"),
        ));
        shots.push(still(
            kind_close_camera(index, true),
            &format!("target/npc_showcase_{name}_rear_close.png"),
        ));
    }
    let rear = kind_close_camera(0, true);
    let sedan_shot = |light, blink_lit, name: &str| ShotSpec {
        camera: rear,
        light,
        blink_lit,
        path: format!("target/npc_showcase_sedan_{name}.png"),
    };
    shots.push(sedan_shot(SedanLight::Idle, None, "brake_off"));
    shots.push(sedan_shot(SedanLight::Brake, None, "brake_on"));
    shots.push(sedan_shot(SedanLight::TurnLeft, Some(false), "signal_off"));
    shots.push(sedan_shot(SedanLight::TurnLeft, Some(true), "signal_on"));
    shots
}

/// Sets the showcase sedan's pedal and steering input, which drives its lights.
fn set_sedan_light(car: &mut Car, light: SedanLight) {
    (car.brake, car.steering) = match light {
        SedanLight::Idle => (0., 0.),
        SedanLight::Brake => (1., 0.),
        SedanLight::TurnLeft => (0., -0.5),
    };
}

/// Lineup for the screenshots. Spawns once the models are ready, then for each shot
/// sets the camera and the sedan's light, waits, and saves the frame.
#[allow(clippy::too_many_arguments)]
fn showcase_system(
    mut commands: Commands,
    time: Res<Time>,
    server: Res<AssetServer>,
    npc: Option<Res<NpcModelAssets>>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
    mut sedan: Query<&mut Car, With<ShowcaseSedan>>,
    mut show: Local<ShowStage>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    if !show.spawned {
        let Some(npc) = npc else {
            return;
        };
        if !(npc.people_ready(&server) && npc.cars_ready(&server)) {
            return;
        }
        spawn_showcase(&mut commands, &npc);
        show.shots = showcase_shots();
        show.spawned = true;
        show.next_at = now + SETTLE_SECS;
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
        if let Ok(mut car) = sedan.single_mut() {
            set_sedan_light(&mut car, shot.light);
        }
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

/// Eye-height 3/4 view of one kind in its lineup slot. The camera stands on the
/// front-left (`rear == false`) or rear-left side, at a distance from the body size.
fn kind_close_camera(index: usize, rear: bool) -> Transform {
    let dims = VehicleKind::ALL[index].dims();
    let center = Vec3::new(lineup_x()[index], 0., CAR_ROW_Z[0]);
    let z = dims.length * 0.5 + 1.8;
    let local_eye = Vec3::new(-(dims.width * 0.5 + 1.8), 1.6, if rear { -z } else { z });
    let yaw = Quat::from_rotation_y(CAR_LINEUP_YAW);
    let eye = center + yaw * local_eye;
    Transform::from_translation(eye).looking_at(center + Vec3::Y * dims.height * 0.45, Vec3::Y)
}

fn person_x(i: usize) -> f32 {
    (i as f32 - (SHOWCASE_PEOPLE as f32 - 1.) * 0.5) * PERSON_SPACING
}

/// Centre x of each kind in one car row (the same for every row), left to right.
fn lineup_x() -> [f32; 6] {
    let extents = VehicleKind::ALL.map(|kind| {
        let d = kind.dims();
        d.width * 0.5 * CAR_LINEUP_YAW.cos().abs() + d.length * 0.5 * CAR_LINEUP_YAW.sin().abs()
    });
    let total = extents.iter().sum::<f32>() * 2. + CAR_LINEUP_GAP * (extents.len() - 1) as f32;
    let mut cursor = -total * 0.5;
    extents.map(|extent| {
        let x = cursor + extent;
        cursor += extent * 2. + CAR_LINEUP_GAP;
        x
    })
}

fn spawn_showcase(commands: &mut Commands, npc: &NpcModelAssets) {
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
            if *kind == VehicleKind::Sedan && row == 0 {
                spawned.insert((ShowcaseSedan, Car::default()));
            }
            let parent = spawned.id();
            spawn_car_model(commands, parent, npc, *kind, paint, dims.height * 0.5, true);
        }
    }
}
