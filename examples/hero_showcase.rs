// 주캐릭터 GLB를 게임과 같은 조명에서 정면·옆·뒤·얼굴·손·걷기·뛰기·점프 장면으로 찍어 PNG로 저장하는 예제
//! Hero showcase: shoots the real on-foot character and saves the frames under `target/hero/shots/`.
//!
//! The run goes through the same `HeroPlugin` and lighting as the game. It takes 15 shots: full body from
//! the front, three-quarter, side, and back; a face and a hand close-up; four walk steps; four run steps;
//! and the jump pose. It exits by itself and fits well under a minute at 60 fps.
//!
//!     cargo run --example hero_showcase
//!     cargo run --example hero_showcase -- C:/path/to/hero.glb
//!
//! Without an argument it reads `assets/hero/hero.glb`. With a path it reads that file, using its folder
//! as the asset folder. It exits with status 1 when the model does not become ready within `LOAD_TIMEOUT_SECS`.

use bevy::{
    asset::AssetPlugin,
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{PresentMode, Window, WindowPlugin, WindowResolution},
};
use bevy_garage::fps_limit::{FpsLimitPlugin, TEST_FPS};
use bevy_garage_light::light_start_system;
use bevy_garage_world::{
    hero::{HeroAssets, HeroGait, HeroPlugin, HeroRig, HERO_SCENE},
    spawn_foot_character_visual,
};
use std::{f32::consts::FRAC_PI_2, path::Path};

/// Folder the PNG files go to. Created at start.
const OUT_DIR: &str = "target/hero/shots";
/// Capsule center height. The feet sit 0.9 m below it.
const HERO_CENTER: Vec3 = Vec3::new(0., 0.9, 0.);
/// Pause after the model becomes ready, before the first shot.
const SETTLE_SECS: f32 = 0.5;
/// Pause after a pose and camera change, so the next frame shows the new state.
const SHOT_GAP_SECS: f32 = 0.3;
/// Pause after the last shot, so its file is written before the app exits.
const FINAL_GAP_SECS: f32 = 1.0;
/// Longest wait for the model before the run gives up with exit status 1.
const LOAD_TIMEOUT_SECS: f32 = 30.;

/// One frame: a camera and the gait values that hold the pose still.
struct Shot {
    name: String,
    camera: Transform,
    phase: f32,
    blend: f32,
    run_blend: f32,
    air_blend: f32,
}

fn look(eye: Vec3, target: Vec3) -> Transform {
    Transform::from_translation(eye).looking_at(target, Vec3::Y)
}

/// The 15 shots in order. Walk and run steps are a quarter cycle apart.
fn shots() -> Vec<Shot> {
    let front = look(Vec3::new(0., 0.95, 3.0), Vec3::new(0., 0.9, 0.));
    let three_quarter = look(Vec3::new(2.1, 1.0, 2.5), Vec3::new(0., 0.9, 0.));
    let side = look(Vec3::new(3.0, 0.95, 0.), Vec3::new(0., 0.9, 0.));
    let back = look(Vec3::new(0., 0.95, -3.0), Vec3::new(0., 0.9, 0.));
    let face = look(Vec3::new(0., 1.6, 1.1), Vec3::new(0., 1.6, 0.));
    let hand = look(Vec3::new(1.0, 0.85, 0.8), Vec3::new(0.35, 0.8, 0.));
    let still = |name: &str, camera| Shot {
        name: name.to_string(),
        camera,
        phase: 0.,
        blend: 0.,
        run_blend: 0.,
        air_blend: 0.,
    };
    let mut out = vec![
        still("front_full", front),
        still("three_quarter", three_quarter),
        still("side", side),
        still("back", back),
        still("face_close", face),
        still("hand_close", hand),
    ];
    for i in 0..4 {
        out.push(Shot {
            name: format!("walk_{i}"),
            camera: side,
            phase: i as f32 * FRAC_PI_2,
            blend: 1.,
            run_blend: 0.,
            air_blend: 0.,
        });
    }
    for i in 0..4 {
        out.push(Shot {
            name: format!("run_{i}"),
            camera: side,
            phase: i as f32 * FRAC_PI_2,
            blend: 1.,
            run_blend: 1.,
            air_blend: 0.,
        });
    }
    out.push(Shot {
        name: "jump".to_string(),
        camera: look(Vec3::new(2.6, 1.3, 1.2), Vec3::new(0., 1.0, 0.)),
        phase: 0.,
        blend: 0.,
        run_blend: 0.,
        air_blend: 1.,
    });
    out
}

/// Shot run state. `staged` means the pose and camera for `shots[next]` are already applied.
#[derive(Resource)]
struct ShowRun {
    shots: Vec<Shot>,
    next: usize,
    staged: bool,
    wait: f32,
    model_wait: f32,
    ready: bool,
}

/// Asset path of the scene to show, `file#Scene0` form.
#[derive(Resource)]
struct ScenePath(String);

/// Splits the optional GLB argument into the asset folder and the scene path.
fn scene_source(arg: Option<&str>) -> (String, String) {
    let Some(arg) = arg else {
        return ("assets".to_string(), HERO_SCENE.to_string());
    };
    let path = Path::new(arg);
    let dir = match path.parent().map(|p| p.display().to_string()) {
        Some(dir) if !dir.is_empty() => dir,
        _ => ".".to_string(),
    };
    let file = path
        .file_name()
        .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    (dir, format!("{file}#Scene0"))
}

fn main() -> AppExit {
    let arg = std::env::args().nth(1);
    let (asset_dir, scene) = scene_source(arg.as_deref());
    std::fs::create_dir_all(OUT_DIR).expect("create the shot folder");
    // Tests set this to cap the frame rate; normal play follows vsync.
    let fps = std::env::var("BEVY_GARAGE_FPS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|fps| *fps >= 1.0)
        .unwrap_or(TEST_FPS);
    App::new()
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Bevy Garage — Hero Showcase".to_string(),
                        resolution: WindowResolution::new(1600, 900),
                        present_mode: PresentMode::AutoNoVsync,
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    file_path: asset_dir,
                    ..default()
                }),
            FpsLimitPlugin(fps),
            HeroPlugin,
        ))
        .insert_resource(ShowRun {
            shots: shots(),
            next: 0,
            staged: false,
            wait: 0.,
            model_wait: 0.,
            ready: false,
        })
        .insert_resource(ScenePath(scene))
        .add_systems(PreStartup, insert_hero_assets)
        .add_systems(Startup, (light_start_system, setup_scene))
        .add_systems(Update, showcase_system)
        .run()
}

/// Lets the plugin read the chosen scene instead of the default one. Runs before `HeroPlugin`'s Startup load.
fn insert_hero_assets(mut commands: Commands, server: Res<AssetServer>, path: Res<ScenePath>) {
    commands.insert_resource(HeroAssets::from_path(&server, &path.0));
}

/// Game-like floor, sky, camera, and the on-foot character. Lights come from `light_start_system`.
fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.53, 0.81, 0.92)));
    commands.spawn((
        Name::new("hero-showcase-floor"),
        Mesh3d(meshes.add(Cuboid::new(40., 0.2, 40.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Srgba::hex("6d747c").unwrap().into(),
            perceptual_roughness: 0.93,
            ..default()
        })),
        Transform::from_xyz(0., -0.1, 0.),
    ));
    commands.spawn((
        Name::new("hero-camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 0.8,
            near: 0.01,
            far: 500.,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        Transform::from_xyz(0., 1.5, 10.).looking_at(Vec3::new(0., 1., 0.), Vec3::Y),
    ));
    spawn_foot_character_visual(
        &mut commands,
        &mut meshes,
        &mut materials,
        Transform::from_translation(HERO_CENTER),
        None,
    );
}

fn showcase_system(
    mut commands: Commands,
    time: Res<Time>,
    mut run: ResMut<ShowRun>,
    rigs: Query<&HeroRig>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
    mut gaits: Query<&mut HeroGait>,
    mut exit: MessageWriter<AppExit>,
) {
    let dt = time.delta_secs();
    if !run.ready {
        if rigs.iter().any(|rig| rig.is_ready()) {
            run.ready = true;
            run.wait = SETTLE_SECS;
        } else {
            run.model_wait += dt;
            if run.model_wait > LOAD_TIMEOUT_SECS {
                eprintln!("HERO_SHOWCASE model did not become ready within {LOAD_TIMEOUT_SECS} s");
                exit.write(AppExit::error());
            }
        }
        return;
    }
    if run.wait > 0. {
        run.wait -= dt;
        return;
    }
    if run.next >= run.shots.len() {
        exit.write(AppExit::Success);
        return;
    }
    let shot = &run.shots[run.next];
    let (camera_tf, gait_values, path) = (
        shot.camera,
        [shot.phase, shot.blend, shot.run_blend, shot.air_blend],
        format!("{OUT_DIR}/{}.png", shot.name),
    );
    if !run.staged {
        if let Ok(mut tf) = camera.single_mut() {
            *tf = camera_tf;
        }
        let [phase, blend, run_blend, air_blend] = gait_values;
        for mut gait in &mut gaits {
            gait.set_gait(phase, blend, run_blend, air_blend);
        }
        run.staged = true;
        run.wait = SHOT_GAP_SECS;
        return;
    }
    println!("SCREENSHOT {path}");
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
    run.next += 1;
    run.staged = false;
    run.wait = if run.next == run.shots.len() {
        FINAL_GAP_SECS
    } else {
        SHOT_GAP_SECS
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shot_names_are_unique_and_the_run_fits_a_minute() {
        let list = shots();
        assert_eq!(list.len(), 15);
        let mut names: Vec<&str> = list.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 15);
        let shot_time = (list.len() - 1) as f32 * SHOT_GAP_SECS;
        let total = SETTLE_SECS + shot_time + FINAL_GAP_SECS;
        assert!(total < 60., "run takes {total} s");
    }

    #[test]
    fn scene_source_uses_the_default_or_the_given_file() {
        assert_eq!(
            scene_source(None),
            ("assets".to_string(), HERO_SCENE.to_string())
        );
        assert_eq!(
            scene_source(Some("C:/work/hero/hero_wip.glb")),
            (
                "C:/work/hero".to_string(),
                "hero_wip.glb#Scene0".to_string()
            )
        );
    }
}
