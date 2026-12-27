// 크롬·메탈릭 클리어코트·세단을 환경 조명 전후로 캡처해 반사와 밝기를 확인한다.
//! Automated reflection proof: renders chrome and blue clearcoat spheres plus
//! the sedan GLB under the same game lighting, captures before/after frames,
//! reports screen-average brightness, and exits.
//!
//!     cargo run --example reflection_check

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    light::GlobalAmbientLight,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    window::{PresentMode, Window, WindowPlugin, WindowResolution},
};
use bevy_garage::fps_limit::{FpsLimitPlugin, TEST_FPS};
use bevy_garage_light::light_start_system;

const SEDAN_SCENE: &str = "sedan.glb#Scene0";
const WHEEL_SCENE: &str = "sedan_wheel.glb#Scene0";
const CAR_Y: f32 = 0.41;
const SETTLE_SECS: f32 = 2.0;
const SHOT_GAP_SECS: f32 = 0.8;
const AFTER_SETTLE_SECS: f32 = 3.0;

#[derive(Default)]
struct ReflectionStage {
    scene_spawned: bool,
    baseline_prepared: bool,
    before_shot: bool,
    after_prepared: bool,
    after_shot: bool,
    exit_written: bool,
    next_at: f32,
}

fn main() {
    std::fs::create_dir_all("target").expect("create target directory");
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Reflection Check".to_string(),
                resolution: WindowResolution::new(1280, 720),
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            ..default()
        }),
        FpsLimitPlugin(TEST_FPS),
    ))
    .add_systems(Startup, (light_start_system, setup_reflection_scene))
    .add_systems(Update, reflection_check_system);
    app.run();
}

fn setup_reflection_scene(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.53, 0.81, 0.92)));
    commands.spawn((
        Name::new("reflection-check-floor"),
        Mesh3d(meshes.add(Cuboid::new(160., 0.2, 160.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("5d646d").unwrap().into(),
            perceptual_roughness: 0.88,
            ..default()
        })),
        Transform::from_xyz(0., -0.1, 0.),
    ));
    let sedan_root = commands
        .spawn((
            Name::new("reflection-check-sedan"),
            WorldAssetRoot(server.load(SEDAN_SCENE)),
            Transform::from_xyz(0., CAR_Y, 0.),
            Visibility::Inherited,
        ))
        .id();
    let wheel = server.load(WHEEL_SCENE);
    for (x, z) in [(-0.8, 1.49), (0.8, 1.49), (-0.8, -1.49), (0.8, -1.49)] {
        let left = x < 0.;
        let side = if left { 1. } else { -1. };
        commands.spawn((
            Name::new("reflection-check-wheel"),
            WorldAssetRoot(wheel.clone()),
            Transform::from_xyz(x, -0.065, z)
                .with_rotation(Quat::from_rotation_z(side * std::f32::consts::FRAC_PI_2))
                .with_scale(Vec3::new(0.69, 0.26, 0.69)),
            Visibility::Inherited,
            ChildOf(sedan_root),
        ));
    }
    for (name, x, base_color, metallic, roughness) in [
        (
            "reflection-check-chrome",
            -3.35,
            Srgba::hex("f4f7ff").unwrap().into(),
            1.0,
            0.10,
        ),
        (
            "reflection-check-clearcoat",
            3.20,
            Srgba::hex("1a4fc4").unwrap().into(),
            0.85,
            0.22,
        ),
    ] {
        commands.spawn((
            Name::new(name),
            Mesh3d(meshes.add(Sphere { radius: 0.36 })),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color,
                metallic,
                perceptual_roughness: roughness,
                clearcoat: 1.0,
                clearcoat_perceptual_roughness: 0.08,
                ..default()
            })),
            Transform::from_xyz(x, 0.36, if x < 0. { 2.8 } else { 2.0 }),
        ));
    }
    commands.spawn((
        Name::new("reflection-check-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 0.58,
            near: 0.01,
            far: 2000.,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        Transform::from_xyz(5.75, 2.30, 6.65).looking_at(Vec3::new(0., 0.48, 0.), Vec3::Y),
    ));
}

fn reflection_check_system(
    mut commands: Commands,
    time: Res<Time>,
    mut ambient: ResMut<GlobalAmbientLight>,
    camera: Query<Entity, With<Camera3d>>,
    cubemap: Option<Res<bevy_garage_light::EnvironmentLightingCubemap>>,
    mut state: Local<ReflectionStage>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    if !state.scene_spawned {
        if now < SETTLE_SECS {
            return;
        }
        state.scene_spawned = true;
        state.next_at = now;
        return;
    }

    if !state.baseline_prepared {
        // The before frame reproduces the original lighting: old ambient only.
        for camera in &camera {
            commands.entity(camera).remove::<EnvironmentMapLight>();
        }
        ambient.brightness = 80.;
        state.baseline_prepared = true;
        state.next_at = now + SHOT_GAP_SECS;
        return;
    }
    if !state.before_shot && now >= state.next_at {
        take_shot(&mut commands, "target/reflection_before.png");
        state.before_shot = true;
        state.next_at = now + SHOT_GAP_SECS;
        return;
    }
    if !state.after_prepared && now >= state.next_at {
        let Some(cubemap) = cubemap else {
            println!("ENVIRONMENT_RESOURCE_MISSING");
            exit.write(AppExit::error());
            return;
        };
        for camera in &camera {
            commands.entity(camera).insert(EnvironmentMapLight {
                diffuse_map: cubemap.diffuse.clone(),
                specular_map: cubemap.specular.clone(),
                intensity: bevy_garage_light::ENVIRONMENT_LIGHT_INTENSITY,
                ..default()
            });
        }
        ambient.brightness = bevy_garage_light::AMBIENT_WITH_ENVIRONMENT;
        state.after_prepared = true;
        state.next_at = now + AFTER_SETTLE_SECS;
        return;
    }
    if !state.after_shot && now >= state.next_at {
        take_shot(&mut commands, "target/reflection_after.png");
        state.after_shot = true;
        state.next_at = now + SHOT_GAP_SECS;
        return;
    }
    if state.after_shot && !state.exit_written && now >= state.next_at {
        state.exit_written = true;
        exit.write(AppExit::Success);
    }
}

fn take_shot(commands: &mut Commands, path: &'static str) {
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path))
        .observe(record_brightness(path));
}

fn record_brightness(path: &'static str) -> impl FnMut(On<ScreenshotCaptured>) {
    move |captured: On<ScreenshotCaptured>| {
        let Ok(dynamic) = captured.image.clone().try_into_dynamic() else {
            println!("REFLECTION_SHOT {path} brightness=NaN reason=image_conversion");
            return;
        };
        let rgb = dynamic.to_rgb8();
        let mut sum = 0_f64;
        for channel in rgb.pixels().flat_map(|pixel| pixel.0) {
            let linear = (channel as f64 / 255.).powf(2.2);
            sum += linear;
        }
        let pixels = rgb.width() as f64 * rgb.height() as f64;
        let brightness = if pixels > 0. { sum / pixels } else { 0. };
        println!("REFLECTION_SHOT {path} mean_linear_brightness={brightness:.5}");
    }
}
