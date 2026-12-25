// 오픈월드 시작 지점에서 도보 주캐릭터의 GLB 전환 순간과 뒷모습을 게임 추적 카메라로 찍어 저장하는 예제
//! City shots of the on-foot character: puts the player on foot at the open-world start, then saves
//! a frame just after the GLB replaces the shape (`city_swap_after_hold.png`), and two back views from
//! the game's chase camera. `city_back_facing_sun.png` faces the sun, so its back is in shade.
//! `city_back_sun_behind.png` faces away from the sun, so its back is lit. Files go to `target/hero/`.
//!
//!     cargo run --example hero_city_shot
//!
//! The GLB is read from `assets/hero/hero.glb`, the same file the game reads.

use bevy::{
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::{CarWheels, Player};
use bevy_garage_world::{build_foot_assets, hero::HeroRig, spawn_foot_player, FootCharacter};
use std::f32::consts::PI;

/// Folder the PNG files go to.
const OUT_DIR: &str = "target/hero";
/// Capsule center height. The feet sit 0.9 m below it.
const CENTER_Y: f32 = 0.9;
/// Longest wait for the GLB to become ready before the run gives up.
const READY_TIMEOUT_SECS: f32 = 30.;

/// Run state: when the on-foot player appeared, when the GLB became ready, and the next action.
#[derive(Resource, Default)]
struct Run {
    staged_at: Option<f32>,
    ready_at: Option<f32>,
    phase: usize,
}

/// The player car at the open-world start, and its wheels (separate physics bodies).
type StartCar<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static Transform, Option<&'static CarWheels>),
    (With<Player>, Without<FootCharacter>),
>;

/// Replaces the start car with the on-foot player at the same spot.
fn stage_on_foot(
    mut commands: Commands,
    time: Res<Time>,
    cars: StartCar,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut run: ResMut<Run>,
) {
    if run.staged_at.is_some() {
        return;
    }
    let Some((car, tf, wheels)) = cars.iter().next() else {
        return;
    };
    // 바퀴는 차체와 따로 있는 물리 물체라 함께 치운다.
    for wheel in wheels.iter().flat_map(|w| w.entities) {
        commands.entity(wheel).despawn();
    }
    commands.entity(car).despawn();
    let assets = build_foot_assets(&mut meshes, &mut materials);
    let at = Transform::from_xyz(tf.translation.x, CENTER_Y, tf.translation.z);
    spawn_foot_player(&mut commands, &assets, at);
    run.staged_at = Some(time.elapsed_secs());
}

/// Waits for the GLB, then saves the shots in order.
fn shoot_and_exit(
    mut commands: Commands,
    time: Res<Time>,
    mut feet: Query<(&mut Transform, &HeroRig), With<FootCharacter>>,
    mut run: ResMut<Run>,
    mut exit: MessageWriter<AppExit>,
) {
    let t = time.elapsed_secs();
    let Some(start) = run.staged_at else {
        return;
    };
    let Ok((mut foot, rig)) = feet.single_mut() else {
        return;
    };
    if run.ready_at.is_none() {
        if rig.is_ready() {
            run.ready_at = Some(t);
        } else if t - start > READY_TIMEOUT_SECS {
            eprintln!("HERO_CITY model did not become ready within {READY_TIMEOUT_SECS} s");
            exit.write(AppExit::error());
        }
        return;
    }
    let since = t - run.ready_at.unwrap_or(t);
    match run.phase {
        // GLB가 도형을 대신한 직후(도형이 숨은 뒤)의 등 모습이다. 머리카락이 보여야 한다.
        0 if since >= 1.2 => {
            save(&mut commands, "city_swap_after_hold");
            run.phase += 1;
        }
        // 해를 마주 보는 방향(+Z)에서 찍으면 등은 그늘이다.
        1 if since >= 3.0 => {
            foot.rotation = Quat::IDENTITY;
            save(&mut commands, "city_back_facing_sun");
            run.phase += 1;
        }
        // 해를 등진 방향(-Z)에서 찍으면 등은 햇빛을 받는다.
        2 if since >= 4.0 => {
            foot.rotation = Quat::from_rotation_y(PI);
            run.phase += 1;
        }
        3 if since >= 5.5 => {
            save(&mut commands, "city_back_sun_behind");
            run.phase += 1;
        }
        4 if since >= 6.5 => {
            exit.write(AppExit::Success);
            run.phase += 1;
        }
        _ => {}
    }
}

fn save(commands: &mut Commands, name: &str) {
    let path = format!("{OUT_DIR}/{name}.png");
    println!("SCREENSHOT {path}");
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
}

fn main() {
    std::fs::create_dir_all(OUT_DIR).expect("create the shot folder");
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — City Hero Shot".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
        FpsLimitPlugin(TEST_FPS),
    ));
    open_world_app(&mut app)
        .init_resource::<Run>()
        .add_systems(Update, (stage_on_foot, shoot_and_exit).chain());
    app.run();
}
