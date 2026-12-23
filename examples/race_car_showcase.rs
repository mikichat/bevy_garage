// 새로 만든 레이스카 본체·바퀴 GLB를 실제 Bevy 렌더로 다섯 시점에서 찍어 저장하고 종료하는 예제
//! Race car showcase: drops the new `race_car.glb` body and four `race_wheel.glb`
//! wheels at the physical mounts, saves five screenshots into `target/`, and exits.
//!
//! Views: front 3/4, rear 3/4, side, top, and front 3/4 with the front wheels
//! steered 45 degrees. Frame rate is capped at 60 fps by `FpsLimitPlugin`.
//!
//!     cargo run --example race_car_showcase

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{PresentMode, Window, WindowPlugin, WindowResolution},
};
use bevy_garage::fps_limit::{FpsLimitPlugin, TEST_FPS};
use bevy_garage_light::light_start_system;
use std::f32::consts::FRAC_PI_2;

const CAR_SCENE: &str = "race_car.glb#Scene0";
const WHEEL_SCENE: &str = "race_wheel.glb#Scene0";

/// Physics defaults copied from `CarSpec::default()` (car/src/spec.rs).
const GROUND_OFFSET: f32 = 0.41;
const MOUNT_X: f32 = 0.73;
const MOUNT_Y: f32 = -0.06;
const MOUNT_Z: f32 = 1.35;
const WHEEL_RADIUS: f32 = 0.35;
const WHEEL_WIDTH: f32 = 0.34;

const SETTLE_SECS: f32 = 2.0;
const SHOT_GAP_SECS: f32 = 0.8;

const CAR_Y: f32 = GROUND_OFFSET;
const CAMERA_FOV: f32 = 0.6;

/// Wheel placement matching the game's joint axes: the model axle is local Y,
/// the outer face +Y, so the left wheel uses +90 deg and the right -90 deg roll.
#[derive(Component)]
struct ShowWheel {
    front: bool,
    left: bool,
}

#[derive(Resource)]
struct ShowAssets {
    car: Handle<WorldAsset>,
    wheel: Handle<WorldAsset>,
}

/// One screenshot: camera transform, front steering angle in degrees, output path.
type Shot = (fn() -> Transform, f32, &'static str);

const SHOTS: [Shot; 5] = [
    (front_camera, 0.0, "target/race_car_showcase_front.png"),
    (rear_camera, 0.0, "target/race_car_showcase_rear.png"),
    (side_camera, 0.0, "target/race_car_showcase_side.png"),
    (top_camera, 0.0, "target/race_car_showcase_top.png"),
    (
        steer_camera,
        45.0,
        "target/race_car_showcase_steer45.png",
    ),
];

#[derive(Default)]
struct ShowStage {
    spawned: bool,
    shot: usize,
    camera_set: bool,
    next_at: f32,
}

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Race Car Showcase".to_string(),
                resolution: WindowResolution::new(1600, 900),
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            ..default()
        }),
        FpsLimitPlugin(TEST_FPS),
    ))
    .add_systems(Startup, (light_start_system, setup_scene))
    .add_systems(Update, showcase_system);
    app.run();
}

fn setup_scene(mut commands: Commands, server: Res<AssetServer>, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    commands.insert_resource(ClearColor(Color::srgb(0.53, 0.81, 0.92)));
    commands.insert_resource(ShowAssets {
        car: server.load(CAR_SCENE),
        wheel: server.load(WHEEL_SCENE),
    });
    commands.spawn((
        Name::new("race-car-showcase-floor"),
        Mesh3d(meshes.add(Cuboid::new(400., 0.2, 400.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("6d747c").unwrap().into(),
            perceptual_roughness: 0.93,
            ..default()
        })),
        Transform::from_xyz(0., -0.1, 0.),
    ));
    commands.spawn((
        Name::new("race-car-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: CAMERA_FOV,
            near: 0.01,
            far: 5000.,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        Transform::from_xyz(4.01, 2.31, 6.42).looking_at(Vec3::new(0., 0.42, 0.), Vec3::Y),
    ));
}

fn wheel_rotation(left: bool, steer: f32) -> Quat {
    let side = if left { 1.0 } else { -1.0 };
    Quat::from_rotation_y(steer) * Quat::from_rotation_z(side * FRAC_PI_2)
}

fn spawn_showcase(commands: &mut Commands, assets: &ShowAssets) {
    let root = commands
        .spawn((
            Name::new("showcase-race-car"),
            WorldAssetRoot(assets.car.clone()),
            Transform::from_xyz(0., CAR_Y, 0.),
            Visibility::Inherited,
        ))
        .id();
    let diameter = WHEEL_RADIUS * 2.;
    for front in [true, false] {
        for left in [true, false] {
            let x = if left { -MOUNT_X } else { MOUNT_X };
            let z = if front { MOUNT_Z } else { -MOUNT_Z };
            commands.spawn((
                Name::new("showcase-race-wheel"),
                ShowWheel { front, left },
                WorldAssetRoot(assets.wheel.clone()),
                Transform::from_translation(Vec3::new(x, MOUNT_Y, z))
                    .with_rotation(wheel_rotation(left, 0.))
                    .with_scale(Vec3::new(diameter, WHEEL_WIDTH, diameter)),
                Visibility::Inherited,
                ChildOf(root),
            ));
        }
    }
}

fn showcase_system(
    mut commands: Commands,
    time: Res<Time>,
    assets: Res<ShowAssets>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
    mut wheels: Query<(&ShowWheel, &mut Transform), Without<Camera3d>>,
    mut show: Local<ShowStage>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    if !show.spawned {
        spawn_showcase(&mut commands, &assets);
        show.spawned = true;
        show.next_at = now + SETTLE_SECS;
        return;
    }
    if now < show.next_at {
        return;
    }
    let Some(&(view, steer_deg, path)) = SHOTS.get(show.shot) else {
        exit.write(AppExit::Success);
        return;
    };
    if !show.camera_set {
        if let Ok(mut tf) = camera.single_mut() {
            *tf = view();
        }
        let steer = steer_deg.to_radians();
        for (wheel, mut tf) in &mut wheels {
            let angle = if wheel.front { steer } else { 0. };
            tf.rotation = wheel_rotation(wheel.left, angle);
        }
        show.camera_set = true;
        show.next_at = now + SHOT_GAP_SECS;
        return;
    }
    println!("SCREENSHOT {path}");
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
    show.shot += 1;
    show.camera_set = false;
    show.next_at = now + SHOT_GAP_SECS;
}

fn front_camera() -> Transform {
    Transform::from_xyz(4.01, 2.31, 6.42).looking_at(Vec3::new(0., 0.42, 0.), Vec3::Y)
}

fn rear_camera() -> Transform {
    Transform::from_xyz(-4.26, 2.83, -6.08).looking_at(Vec3::new(0., 0.42, 0.), Vec3::Y)
}

fn side_camera() -> Transform {
    Transform::from_xyz(7.78, 0.96, 0.).looking_at(Vec3::new(0., 0.42, 0.), Vec3::Y)
}

fn top_camera() -> Transform {
    Transform::from_xyz(0., 9.4, 0.001).looking_at(Vec3::new(0., CAR_Y, 0.), Vec3::Z)
}

fn steer_camera() -> Transform {
    Transform::from_xyz(3.92, 2.06, 5.22).looking_at(Vec3::new(0., 0.35, 0.2), Vec3::Y)
}
