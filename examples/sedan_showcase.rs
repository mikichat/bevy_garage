// 새 세단 본체·바퀴 GLB를 열 시점에서 찍어 target 폴더에 저장하고 스스로 끝내는 예제
//! Sedan showcase: drops `sedan.glb` and four `sedan_wheel.glb` wheels at the
//! mounts read from `CarSpec::default()`, saves ten screenshots into `target/`,
//! and exits.
//!
//!     cargo run --example sedan_showcase

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{PresentMode, Window, WindowPlugin, WindowResolution},
};
use bevy_garage::fps_limit::{FpsLimitPlugin, TEST_FPS};
use bevy_garage_car::CarSpec;
use bevy_garage_light::{add_environment_lighting_to_cameras, light_start_system};
use std::f32::consts::FRAC_PI_2;

const CAR_SCENE: &str = "sedan.glb#Scene0";
const WHEEL_SCENE: &str = "sedan_wheel.glb#Scene0";

/// Long enough for the render pipelines of every material to compile.
const SETTLE_SECS: f32 = 6.0;
const SHOT_GAP_SECS: f32 = 0.8;
const CAMERA_FOV: f32 = 0.6;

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

const SHOTS: [Shot; 10] = [
    (front_three_quarter_camera, 0.0, "target/sedan_front_3q.png"),
    (rear_three_quarter_camera, 0.0, "target/sedan_rear_3q.png"),
    (side_camera, 0.0, "target/sedan_side.png"),
    (front_close_camera, 0.0, "target/sedan_front_close.png"),
    (wheel_close_camera, 0.0, "target/sedan_wheel_close.png"),
    (driver_camera, 0.0, "target/sedan_driver.png"),
    (headlight_camera, 0.0, "target/sedan_headlight.png"),
    (belt_line_camera, 0.0, "target/sedan_belt_line.png"),
    (cabin_camera, 0.0, "target/sedan_cabin.png"),
    (
        steered_front_camera,
        39.0,
        "target/sedan_front_wheels_steer.png",
    ),
];

#[derive(Default)]
struct ShowStage {
    spawned: bool,
    shot: usize,
    camera_set: bool,
    next_at: f32,
}

fn spec() -> CarSpec {
    CarSpec::default()
}

fn wheel_rotation(left: bool, steer: f32) -> Quat {
    let side = if left { 1.0 } else { -1.0 };
    Quat::from_rotation_y(steer) * Quat::from_rotation_z(side * FRAC_PI_2)
}

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Sedan Showcase".to_string(),
                resolution: WindowResolution::new(1600, 900),
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            ..default()
        }),
        FpsLimitPlugin(TEST_FPS),
    ))
    .add_systems(Startup, (light_start_system, setup_scene))
    .add_systems(
        Update,
        (add_environment_lighting_to_cameras, showcase_system),
    );
    app.run();
}

fn setup_scene(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.53, 0.81, 0.92)));
    commands.insert_resource(ShowAssets {
        car: server.load(CAR_SCENE),
        wheel: server.load(WHEEL_SCENE),
    });
    commands.spawn((
        Name::new("sedan-showcase-floor"),
        Mesh3d(meshes.add(Cuboid::new(400., 0.2, 400.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("6d747c").unwrap().into(),
            perceptual_roughness: 0.93,
            ..default()
        })),
        Transform::from_xyz(0., -0.1, 0.),
    ));
    commands.spawn((
        Name::new("sedan-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: CAMERA_FOV,
            near: 0.01,
            far: 5000.,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        front_three_quarter_camera(),
    ));
}

fn spawn_showcase(commands: &mut Commands, assets: &ShowAssets) {
    let spec = spec();
    let car_y = spec.ground_offset();
    let root = commands
        .spawn((
            Name::new("showcase-sedan"),
            WorldAssetRoot(assets.car.clone()),
            Transform::from_xyz(0., car_y, 0.),
            Visibility::Inherited,
        ))
        .id();
    let diameter = spec.wheel_radius * 2.;
    for mount in &spec.wheel_mount {
        commands.spawn((
            Name::new("showcase-sedan-wheel"),
            ShowWheel {
                front: mount.front,
                left: mount.left,
            },
            WorldAssetRoot(assets.wheel.clone()),
            Transform::from_translation(mount.anchor)
                .with_rotation(wheel_rotation(mount.left, 0.))
                .with_scale(Vec3::new(diameter, spec.wheel_width, diameter)),
            Visibility::Inherited,
            ChildOf(root),
        ));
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

fn front_three_quarter_camera() -> Transform {
    Transform::from_xyz(4.7, 2.2, 5.4).looking_at(Vec3::new(0., 0.42, 0.2), Vec3::Y)
}

fn rear_three_quarter_camera() -> Transform {
    Transform::from_xyz(4.4, 2.4, -5.8).looking_at(Vec3::new(0., 0.42, -0.2), Vec3::Y)
}

fn side_camera() -> Transform {
    Transform::from_xyz(8.2, 1.1, 0.).looking_at(Vec3::new(0., 0.42, 0.), Vec3::Y)
}

fn front_close_camera() -> Transform {
    Transform::from_xyz(1.2, 0.95, 5.0)
        .looking_at(Vec3::new(-0.1, 0.45, 2.28), Vec3::Y)
}

fn wheel_close_camera() -> Transform {
    let mount = spec().wheel_mount[1].anchor;
    Transform::from_xyz(mount.x - 2.0, 0.30, mount.z + 1.35)
        .looking_at(Vec3::new(mount.x, 0.35, mount.z), Vec3::Y)
}

fn driver_camera() -> Transform {
    let car_y = spec().ground_offset();
    Transform::from_xyz(0.38, car_y + 0.68, -0.30)
        .looking_at(Vec3::new(0.38, car_y + 0.65, 1.00), Vec3::Y)
}

fn steered_front_camera() -> Transform {
    Transform::from_xyz(4.0, 2.0, 5.1).looking_at(Vec3::new(-0.1, 0.40, 0.6), Vec3::Y)
}

fn headlight_camera() -> Transform {
    Transform::from_xyz(1.5, 0.95, 3.6).looking_at(Vec3::new(0.72, 0.68, 2.1), Vec3::Y)
}

fn belt_line_camera() -> Transform {
    Transform::from_xyz(2.4, 1.5, -0.6).looking_at(Vec3::new(0.85, 0.95, 0.1), Vec3::Y)
}

fn cabin_camera() -> Transform {
    Transform::from_xyz(-0.55, 1.28, -0.75).looking_at(Vec3::new(0.35, 0.75, 0.55), Vec3::Y)
}
