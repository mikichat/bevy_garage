// 오픈월드에서 도로·가까운 보행자·탈취한 차·넘어진 보행자 장면을 target/npc_game_*.png로 저장하는 예제
//! In-game NPC screenshots: drives forward, then saves four frames. The road view is
//! the chase camera. The others place the camera close to a pedestrian, to a hijacked
//! car, and to a pedestrian knocked down by that car. Run with:
//!
//!     cargo run --example npc_game_shots

use bevy::{
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    transform::TransformSystems,
    window::{Window, WindowPlugin, WindowResolution},
};
use bevy_garage::{
    fps_limit::{FpsLimitPlugin, TEST_FPS},
    open_world_app,
};
use bevy_garage_camera::{camera_controller_system, CarCameraPlugin};
use bevy_garage_car::{Car, Player};
use bevy_garage_world::{HijackRequest, NpcCar, PedKnockdown, Pedestrian, VehicleKind};
use bevy_rapier3d::prelude::Velocity;

/// Seconds of gas before the first (road) shot.
const DRIVE_TIME: f32 = 4.0;
/// Pause between steps so the state settles and the frame is written.
const STEP: f32 = 1.0;
/// Speed of the hijacked car that knocks the pedestrian down, m/s.
const HIT_SPEED: f32 = 10.0;

fn main() {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — NPC Game Shots".to_string(),
                resolution: WindowResolution::new(1280, 720),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
        FpsLimitPlugin(TEST_FPS),
    ));
    open_world_app(&mut app)
        .init_resource::<ShotCamera>()
        .add_systems(PreUpdate, drive_forward.after(InputSystems))
        .add_systems(Update, script)
        .add_systems(
            PostUpdate,
            apply_shot_camera
                .after(camera_controller_system)
                .before(TransformSystems::Propagate),
        );
    app.run();
}

/// Camera transform forced for the current shot, if any.
#[derive(Resource, Default)]
struct ShotCamera(Option<Transform>);

fn drive_forward(mut keys: ResMut<ButtonInput<KeyCode>>, time: Res<Time>) {
    if time.elapsed_secs() < DRIVE_TIME {
        keys.press(KeyCode::ArrowUp);
    } else {
        keys.release(KeyCode::ArrowUp);
    }
}

fn apply_shot_camera(shot: Res<ShotCamera>, mut camera: Query<&mut Transform, With<Camera3d>>) {
    if let (Some(view), Ok(mut tf)) = (shot.0, camera.single_mut()) {
        *tf = view;
    }
}

/// Camera looking at `target` from `offset` (metres) relative to it.
fn view_at(target: Vec3, offset: Vec3) -> Transform {
    Transform::from_translation(target + offset).looking_at(target + Vec3::Y * 0.8, Vec3::Y)
}

#[derive(Default)]
struct Script {
    stage: u8,
    next_at: f32,
    ped: Option<Entity>,
    /// Time the hijacked car started the hit run.
    hit_start: f32,
    /// Time the hit run ends.
    hold_until: f32,
}

// `cars` holds the player car (read) and the hijacked car (write); ParamSet keeps them apart.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn script(
    mut commands: Commands,
    time: Res<Time>,
    mut shot: ResMut<ShotCamera>,
    mut script: Local<Script>,
    mut cars: ParamSet<(
        Query<&Transform, With<Player>>,
        Query<(&mut Transform, &mut Velocity), (With<Car>, With<VehicleKind>, Without<NpcCar>)>,
    )>,
    peds: Query<(Entity, &GlobalTransform), With<Pedestrian>>,
    npcs: Query<(Entity, &Transform, &VehicleKind), With<NpcCar>>,
    knocked: Query<(), With<PedKnockdown>>,
    mut requests: MessageWriter<HijackRequest>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    let player_pos = cars
        .p0()
        .single()
        .map(|tf| tf.translation)
        .unwrap_or(Vec3::ZERO);
    let nearest_ped = |from: Vec3| {
        peds.iter()
            .min_by(|a, b| {
                let da = a.1.translation().distance_squared(from);
                let db = b.1.translation().distance_squared(from);
                da.total_cmp(&db)
            })
            .map(|(e, g)| (e, g.translation()))
    };
    // Hit run: the car follows the pedestrian's lateral position and drives at
    // HIT_SPEED from 6 m behind. Physics alone left the car at rest, so the
    // pose is held each frame; the knockdown still comes from the game's rules.
    if now < script.hold_until {
        if let Some(ped) = script.ped {
            if let (Ok((_, g)), Ok((mut tf, mut velocity))) =
                (peds.get(ped), cars.p1().single_mut())
            {
                let lead = 6.0 - HIT_SPEED * (now - script.hit_start);
                let ped_pos = g.translation();
                tf.translation = Vec3::new(ped_pos.x, tf.translation.y, ped_pos.z - lead);
                tf.rotation = Quat::IDENTITY;
                velocity.linear = Vec3::Z * HIT_SPEED;
            }
        }
    }
    match script.stage {
        0 if now >= DRIVE_TIME => {
            println!("SHOT npc_game_road.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk("target/npc_game_road.png"));
            script.stage = 1;
            script.next_at = now + STEP;
        }
        1 if now >= script.next_at => {
            if let Some((ped, pos)) = nearest_ped(player_pos) {
                script.ped = Some(ped);
                shot.0 = Some(view_at(pos, Vec3::new(1.6, 1.3, 2.4)));
            }
            script.stage = 2;
            script.next_at = now + STEP;
        }
        2 if now >= script.next_at => {
            println!("SHOT npc_game_ped_close.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk("target/npc_game_ped_close.png"));
            script.stage = 3;
            script.next_at = now + STEP;
        }
        3 if now >= script.next_at => {
            shot.0 = None;
            if let Some((npc, tf, kind)) = npcs.iter().min_by(|a, b| {
                let da = a.1.translation.distance_squared(player_pos);
                let db = b.1.translation.distance_squared(player_pos);
                da.total_cmp(&db)
            }) {
                requests.write(HijackRequest {
                    npc,
                    transform: *tf,
                    speed: 0.0,
                    kind: *kind,
                    color_index: 0,
                });
            }
            script.stage = 4;
            script.next_at = now + STEP;
        }
        4 if now >= script.next_at => {
            if let Ok((tf, _)) = cars.p1().single() {
                shot.0 = Some(view_at(tf.translation, Vec3::new(3.5, 1.6, 4.5)));
            }
            script.stage = 5;
            script.next_at = now + STEP;
        }
        5 if now >= script.next_at => {
            println!("SHOT npc_game_hijacked.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk("target/npc_game_hijacked.png"));
            script.stage = 6;
            script.next_at = now + STEP;
        }
        6 if now >= script.next_at => {
            shot.0 = None;
            // Drive the hijacked car into the pedestrian from behind.
            let car_pos = cars
                .p1()
                .single()
                .map(|(tf, _)| tf.translation)
                .unwrap_or(player_pos);
            if let Some((ped, _)) = nearest_ped(car_pos) {
                script.ped = Some(ped);
                script.hit_start = now;
                script.hold_until = now + 0.8;
            }
            script.stage = 7;
            script.next_at = now + 2.0 * STEP;
        }
        7 if now >= script.next_at => {
            if let Some(ped) = script.ped {
                if let Ok((_, g)) = peds.get(ped) {
                    let lying = knocked.get(ped).is_ok();
                    println!("FALLEN knocked_down={lying}");
                    shot.0 = Some(view_at(g.translation(), Vec3::new(1.6, 1.0, 1.6)));
                }
            }
            script.stage = 8;
            script.next_at = now + STEP;
        }
        8 if now >= script.next_at => {
            println!("SHOT npc_game_fallen.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk("target/npc_game_fallen.png"));
            script.stage = 9;
            script.next_at = now + STEP;
        }
        9 if now >= script.next_at => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
