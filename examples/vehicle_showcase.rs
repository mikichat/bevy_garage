// 평평한 바닥 위에 여섯 차종과 도보 플레이어·NPC 보행자를 세워 3/4 전체 샷과 캐릭터 근접 샷을 PNG로 저장하는 예제
//! Vehicle showcase screenshot example: places every `VehicleKind` on a flat
//! floor beside the on-foot player character and one NPC pedestrian, then saves a
//! wide 3/4 view (`vehicle_showcase_1.png`) and a close-up character view
//! (`vehicle_showcase_2.png`) before exiting.
//!
//! Run with:
//!
//!     cargo run --example vehicle_showcase

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    light::{CascadeShadowConfigBuilder, GlobalAmbientLight},
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage_world::{
    spawn_foot_character_visual, spawn_vehicle_visual, Pedestrian, VehicleKind, VehicleModels,
};

/// Lineup angle around +Y, so the camera sees both the front and one side.
const LINEUP_YAW: f32 = 0.32;
/// Gap between neighbouring vehicle footprints along X, metres.
const LINEUP_GAP: f32 = 1.5;
/// Vehicle kinds left-to-right with the body paint index each one uses.
/// (Bus ignores its index and uses its own fixed paint.)
const LINEUP: [(VehicleKind, usize); 6] = [
    (VehicleKind::Sedan, 0),
    (VehicleKind::Hatchback, 5),
    (VehicleKind::Suv, 2),
    (VehicleKind::Van, 7),
    (VehicleKind::Bus, 0),
    (VehicleKind::Truck, 4),
];
/// Character root height above the ground: the capsule centre is 0.9 m up.
const PLAYER_ROOT_HEIGHT: f32 = 0.9;

const SHOT_ONE: &str = "vehicle_showcase_1.png";
const SHOT_TWO: &str = "vehicle_showcase_2.png";
const SETTLE_TIME: f32 = 1.5;
const SHOT_WAIT: f32 = 1.0;
const FINAL_WAIT: f32 = 1.3;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Vehicle Showcase".to_string(),
                resolution: WindowResolution::new(1600, 900),
                ..default()
            }),
            ..default()
        }))
        .add_systems(Startup, setup_showcase)
        .add_systems(Update, capture_showcase)
        .run();
}

fn wide_camera_transform() -> Transform {
    Transform::from_xyz(4.2, 11.5, 27.0).looking_at(Vec3::new(0.5, 2.0, 0.0), Vec3::Y)
}

fn close_camera_transform() -> Transform {
    Transform::from_xyz(-1.30, 1.75, 7.95).looking_at(Vec3::new(-2.35, 0.98, 4.85), Vec3::Y)
}

fn setup_showcase(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.56, 0.66, 0.78)));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb_u8(214, 224, 240),
        brightness: 140.,
        affects_lightmapped_meshes: false,
    });

    // Flat floor with its top surface at y = 0.
    let floor_size = Vec3::new(160., 0.2, 120.);
    commands.spawn((
        Name::new("showcase-floor"),
        Mesh3d(meshes.add(Cuboid::new(floor_size.x, floor_size.y, floor_size.z))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("6d747c").unwrap().into(),
            perceptual_roughness: 0.93,
            ..default()
        })),
        Transform::from_xyz(0., -floor_size.y * 0.5, -20.),
    ));

    // Key sun with shadows from the front-left, plus two shadowless fill lights.
    let sun_dir = Vec3::new(0.38, -0.82, -0.42).normalize();
    commands.spawn((
        Name::new("showcase-sun"),
        DirectionalLight {
            illuminance: 13_000.,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_rotation_arc(Vec3::NEG_Z, sun_dir)),
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            minimum_distance: 0.1,
            maximum_distance: 70.0,
            first_cascade_far_bound: 14.0,
            overlap_proportion: 0.2,
        }
        .build(),
    ));
    for (dir, illuminance) in [
        (Vec3::new(-0.8, -0.45, 0.35), 3_500.),
        (Vec3::new(0.8, -0.45, 0.35), 3_000.),
    ] {
        commands.spawn((
            Name::new("showcase-fill-light"),
            DirectionalLight {
                illuminance,
                shadow_maps_enabled: false,
                color: Color::srgb(0.9, 0.94, 1.0),
                ..default()
            },
            Transform::from_rotation(Quat::from_rotation_arc(Vec3::NEG_Z, dir.normalize())),
        ));
    }

    let models = VehicleModels::build(&mut meshes, &mut materials);

    // Side-by-side angled row; each kind's X footprint includes the yaw rotation.
    let yaw = Quat::from_rotation_y(LINEUP_YAW);
    let extents: Vec<f32> = LINEUP
        .iter()
        .map(|&(kind, _)| {
            let d = kind.dims();
            d.width * 0.5 * LINEUP_YAW.cos().abs() + d.length * 0.5 * LINEUP_YAW.sin().abs()
        })
        .collect();
    let total = extents.iter().sum::<f32>() * 2. + LINEUP_GAP * (LINEUP.len() - 1) as f32;
    let mut cursor = -total * 0.5;
    let mut centers = Vec::with_capacity(LINEUP.len());
    for extent in &extents {
        centers.push(cursor + extent);
        cursor += extent * 2. + LINEUP_GAP;
    }
    for (i, &(kind, color_index)) in LINEUP.iter().enumerate() {
        let dims = kind.dims();
        let parent = commands
            .spawn((
                Name::new(format!("showcase-{kind:?}")),
                Transform::from_xyz(centers[i], dims.height * 0.5, 0.0).with_rotation(yaw),
                Visibility::Inherited,
            ))
            .id();
        spawn_vehicle_visual(
            &mut commands,
            parent,
            &models,
            kind,
            color_index,
            dims.height * 0.5,
            true,
        );
    }

    // On-foot player character (same humanoid as gameplay), posed mid-stride.
    spawn_foot_character_visual(
        &mut commands,
        &mut meshes,
        &mut materials,
        Transform::from_xyz(-2.95, PLAYER_ROOT_HEIGHT, 4.75)
            .with_rotation(Quat::from_rotation_y(1.05)),
        Some(1.55),
    );
    spawn_npc_pedestrian(
        &mut commands,
        &mut meshes,
        &mut materials,
        Transform::from_xyz(-1.65, 0.0, 5.05).with_rotation(Quat::from_rotation_y(-1.15)),
    );

    commands.spawn((
        Name::new("showcase-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 0.8,
            near: 0.1,
            far: 1000.0,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        wide_camera_transform(),
    ));

    commands.insert_resource(models);
}

/// Spawns one NPC pedestrian using the same proportions and colors as
/// `world/src/pedestrian.rs`, with a mid-stride leg pose.
fn spawn_npc_pedestrian(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    transform: Transform,
) -> Entity {
    const TORSO_RADIUS: f32 = 0.22;
    const TORSO_LENGTH: f32 = 0.44;
    const TORSO_CENTER_Y: f32 = 1.18;
    const HEAD_RADIUS: f32 = 0.135;
    const HEAD_CENTER_Y: f32 = 1.61;
    const LEG_RADIUS: f32 = 0.10;
    const LEG_LENGTH: f32 = 0.56;
    const HIP_Y: f32 = 0.80;
    const HIP_X: f32 = 0.12;
    const LEG_CENTER_OFFSET: f32 = LEG_LENGTH * 0.5 + LEG_RADIUS;
    const SHIRT_COLOR: &str = "f39c12";
    const PANTS_COLOR: &str = "2c3e50";
    const SKIN_COLOR: &str = "e8b98a";

    let torso_mesh = meshes.add(Capsule3d::new(TORSO_RADIUS, TORSO_LENGTH));
    let head_mesh = meshes.add(Sphere::new(HEAD_RADIUS));
    let leg_mesh = meshes.add(Capsule3d::new(LEG_RADIUS, LEG_LENGTH));
    let shirt_material = materials.add(StandardMaterial {
        base_color: Srgba::hex(SHIRT_COLOR).unwrap().into(),
        perceptual_roughness: 0.8,
        ..default()
    });
    let pants_material = materials.add(StandardMaterial {
        base_color: Srgba::hex(PANTS_COLOR).unwrap().into(),
        perceptual_roughness: 0.85,
        ..default()
    });
    let skin_material = materials.add(StandardMaterial {
        base_color: Srgba::hex(SKIN_COLOR).unwrap().into(),
        perceptual_roughness: 0.75,
        ..default()
    });

    let root = commands
        .spawn((
            Name::new("showcase-npc-pedestrian"),
            Pedestrian,
            transform,
            Visibility::Inherited,
        ))
        .id();
    commands.spawn((
        Mesh3d(torso_mesh),
        MeshMaterial3d(shirt_material),
        Transform::from_xyz(0.0, TORSO_CENTER_Y, 0.0),
        Visibility::Inherited,
        ChildOf(root),
    ));
    commands.spawn((
        Mesh3d(head_mesh.clone()),
        MeshMaterial3d(skin_material.clone()),
        Transform::from_xyz(0.0, HEAD_CENTER_Y, 0.0),
        Visibility::Inherited,
        ChildOf(root),
    ));
    // Small nose on +Z so the walking direction reads from the front.
    commands.spawn((
        Mesh3d(head_mesh),
        MeshMaterial3d(skin_material),
        Transform::from_xyz(0.0, HEAD_CENTER_Y - 0.01, HEAD_RADIUS * 0.95)
            .with_scale(Vec3::splat(0.28)),
        Visibility::Inherited,
        ChildOf(root),
    ));
    let leg_swing = 0.35_f32;
    for (x, swing) in [(HIP_X, leg_swing), (-HIP_X, -leg_swing)] {
        let rotation = Quat::from_rotation_x(swing);
        let translation =
            Vec3::new(x, HIP_Y, 0.0) + rotation * Vec3::new(0.0, -LEG_CENTER_OFFSET, 0.0);
        commands.spawn((
            Mesh3d(leg_mesh.clone()),
            MeshMaterial3d(pants_material.clone()),
            Transform::from_translation(translation).with_rotation(rotation),
            Visibility::Inherited,
            ChildOf(root),
        ));
    }
    root
}

fn capture_showcase(
    mut commands: Commands,
    time: Res<Time>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
    mut stage: Local<u8>,
    mut next_at: Local<f32>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    match *stage {
        0 if now >= SETTLE_TIME => {
            *stage = 1;
            *next_at = now + SHOT_WAIT;
            println!("SCREENSHOT {SHOT_ONE}");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(SHOT_ONE));
        }
        1 if now >= *next_at => {
            if let Ok(mut tf) = camera.single_mut() {
                *tf = close_camera_transform();
            }
            *stage = 2;
            *next_at = now + SHOT_WAIT;
        }
        2 if now >= *next_at => {
            *stage = 3;
            *next_at = now + FINAL_WAIT;
            println!("SCREENSHOT {SHOT_TWO}");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(SHOT_TWO));
        }
        3 if now >= *next_at => {
            *stage = 4;
            println!("wrote {SHOT_ONE} and {SHOT_TWO}");
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
