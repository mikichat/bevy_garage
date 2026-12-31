// 도로 소품(공사 구역 콘·시선유도봉·방호벽·쓰레기통)을 실제로 몰아쳐 확인하는 예제
//! Street props check: drives the player car through the cones of a
//! construction zone and reports what the street props do.
//!
//! Run with:
//!
//!     cargo run --example street_props_check
//!
//! Saves target/street_props_approach_1.png .. 3.png while the car drives
//! towards the construction zone and target/street_props_impact.png right
//! after the car has ploughed through the cones. Prints a
//! STREET_PROPS_CHECK summary line with the car speed change, the number of
//! toppled props, the total number of props and the number of awake props.
//! Exits with AppExit::Success on PASS and AppExit::error() on FAIL.
//!
//! Time base: matches the traffic systems, which use Res<Time> (virtual time,
//! elapsed_secs()).

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::window::{Window, WindowFocused, WindowPlugin, WindowResolution};
use bevy_garage::fps_limit::{FpsLimitPlugin, TEST_FPS};
use bevy_garage::open_world_app;
use bevy_garage_camera::CarCameraPlugin;
use bevy_garage_car::{CarWheels, Player};
use bevy_garage_world::{
    construction_zones, plan_edge_props, prop_tilt_deg, PropKind, RoadGraph, StreetProp,
};
use bevy_rapier3d::prelude::{Sleeping, Velocity};

/// Distance from the first cone the car starts on, in metres.
const APPROACH_DISTANCE: f32 = 30.0;
/// Tilt of a prop that counts as toppled (degrees).
const TOPPLED_TILT_DEG: f32 = 30.0;
/// Steering gain on the lateral error of the cone line.
const STEER_K_LATERAL: f32 = 0.10;
/// Steering gain on the heading error of the cone line.
const STEER_K_HEADING: f32 = 1.5;
/// Largest steering command.
const STEER_MAX_CMD: f32 = 0.35;
/// Frames per steering PWM period.
const STEER_PWM_PERIOD: u32 = 10;
/// Seconds between two overview screenshots.
const SHOT_INTERVAL: f32 = 2.0;
/// First overview screenshot.
const FIRST_SHOT: f32 = 3.0;
/// Delay of the impact screenshot after the first toppled prop.
const IMPACT_SHOT_DELAY: f32 = 0.5;
/// Seconds after the impact in which the car is only among the cones. Later it
/// reaches the barrier walls and the railing, which are meant to stop it.
const CONE_TIME: f32 = 0.5;
/// Seconds the run continues after the impact screenshot.
const TAIL_TIME: f32 = 3.0;
/// Hard stop of the example.
const TIMEOUT: f32 = 30.0;
/// Largest car tilt that still counts as a pass (degrees).
const MAX_CAR_TILT_DEG: f32 = 30.0;
/// Highest car body position that still counts as a pass (m).
const MAX_CAR_Y: f32 = 2.0;
/// Largest speed loss of the car that still counts as a pass (fraction).
const MAX_SPEED_LOSS: f32 = 0.4;

fn main() -> AppExit {
    // The example is also started as a plain exe, so the assets have to be
    // found relative to the working folder.
    if std::env::var_os("BEVY_ASSET_ROOT").is_none() {
        if let Ok(dir) = std::env::current_dir() {
            std::env::set_var("BEVY_ASSET_ROOT", dir);
        }
    }

    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bevy Garage — Street Props Check".to_string(),
                resolution: WindowResolution::default(),
                ..default()
            }),
            ..default()
        }),
        CarCameraPlugin,
    ));
    app.add_plugins(FpsLimitPlugin(TEST_FPS));
    open_world_app(&mut app)
        .add_systems(PreUpdate, ignore_focus)
        .add_systems(Update, drive_into_the_cones)
        .add_systems(Last, observe_props);
    app.run()
}

/// The game releases the pedals when its window loses focus. This check drives
/// by itself, so another window in front must not stop the car.
fn ignore_focus(mut events: ResMut<Messages<WindowFocused>>) {
    events.clear();
}

/// The line of cones the car has to drive on.
#[derive(Clone, Copy, Debug)]
struct ConeLine {
    /// A point on the line of cones.
    origin: Vec3,
    /// Direction of the road along the line.
    dir: Vec3,
}

/// Picks the construction zone closest to the player and the cone line the
/// car has to drive on to hit its cones.
fn pick_cone_line(graph: &RoadGraph) -> Option<ConeLine> {
    let spawn = graph.player_spawn_transform().translation;
    let mut best: Option<(f32, ConeLine)> = None;
    for zone in construction_zones(graph) {
        let dir = (zone.end - zone.start).normalize_or_zero();
        if dir == Vec3::ZERO {
            continue;
        }
        // The first cone of the zone stands in its taper, right at the start.
        let plans = plan_edge_props(graph, zone.edge);
        let Some(cone) = plans
            .iter()
            .filter(|plan| plan.kind == PropKind::TrafficConeLarge)
            .filter(|plan| plan.position.distance(zone.start) <= zone.length)
            .min_by(|a, b| {
                a.position
                    .distance_squared(zone.start)
                    .partial_cmp(&b.position.distance_squared(zone.start))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        else {
            continue;
        };
        let distance = cone.position.distance_squared(spawn);
        let line = ConeLine {
            origin: cone.position,
            dir,
        };
        if best.as_ref().is_none_or(|(best, _)| distance < *best) {
            best = Some((distance, line));
        }
    }
    best.map(|(_, line)| line)
}

/// Places the player car on the cone line once, then drives it along the line.
fn drive_into_the_cones(
    graph: Res<RoadGraph>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut players: Query<(Entity, &mut Transform), With<Player>>,
    wheels: Query<&CarWheels>,
    mut wheel_transforms: Query<&mut Transform, Without<Player>>,
    mut state: Local<CheckState>,
) {
    if state.line.is_none() {
        state.line = pick_cone_line(&graph);
    }
    let Some(line) = state.line else {
        release_keys(&mut keys);
        return;
    };
    let Ok((car, mut transform)) = players.single_mut() else {
        release_keys(&mut keys);
        return;
    };

    if !state.placed {
        // Put the car on the cone line, 30 m before the first cone. The wheels
        // move with the body so the joints stay intact.
        let yaw = line.dir.x.atan2(line.dir.z);
        let rotation = Quat::from_rotation_y(yaw);
        let target = line.origin - line.dir * APPROACH_DISTANCE;
        // Keep the height the car spawned at, so it does not start in the road.
        let target = target.with_y(transform.translation.y);
        let old = transform.translation;
        let yaw_delta = rotation * transform.rotation.inverse();
        if let Ok(wheel_set) = wheels.get(car) {
            for wheel in wheel_set.entities {
                if let Ok(mut wheel_transform) = wheel_transforms.get_mut(wheel) {
                    wheel_transform.translation =
                        target + yaw_delta * (wheel_transform.translation - old);
                    wheel_transform.rotation = yaw_delta * wheel_transform.rotation;
                }
            }
        }
        transform.translation = target;
        transform.rotation = rotation;
        state.placed = true;
        println!("PLACED car at {:?} towards {:?}", target, line.dir);
    }

    // Steer along the cone line and keep the throttle down.
    let position = transform.translation;
    let right = line.dir.cross(Vec3::Y);
    let lateral = (position - line.origin).dot(right);
    let forward = transform.rotation.mul_vec3(Vec3::Z);
    let forward = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
    let heading_right = forward.dot(right).atan2(forward.dot(line.dir));
    let cmd = (-(STEER_K_LATERAL * lateral + STEER_K_HEADING * heading_right))
        .clamp(-STEER_MAX_CMD, STEER_MAX_CMD);
    let tick = state.pwm_tick;
    state.pwm_tick = (tick + 1) % STEER_PWM_PERIOD;
    let steering = tick < (cmd.abs() * STEER_PWM_PERIOD as f32).round() as u32;
    set_key(&mut keys, KeyCode::ArrowRight, steering && cmd > 0.0);
    set_key(&mut keys, KeyCode::ArrowLeft, steering && cmd < 0.0);
    set_key(&mut keys, KeyCode::ArrowUp, true);
    set_key(&mut keys, KeyCode::ArrowDown, false);
}

/// Releases every pedal.
fn release_keys(keys: &mut ButtonInput<KeyCode>) {
    set_key(keys, KeyCode::ArrowUp, false);
    set_key(keys, KeyCode::ArrowDown, false);
    set_key(keys, KeyCode::ArrowLeft, false);
    set_key(keys, KeyCode::ArrowRight, false);
}

/// Presses or releases one key.
fn set_key(keys: &mut ButtonInput<KeyCode>, key: KeyCode, pressed: bool) {
    if pressed {
        keys.press(key);
    } else {
        keys.release(key);
    }
}

/// Everything the check keeps between frames.
#[derive(Default)]
struct CheckState {
    /// The cone line the car drives on.
    line: Option<ConeLine>,
    /// Whether the car was already placed on the line.
    placed: bool,
    /// Steering PWM counter.
    pwm_tick: u32,
    /// Car speed of the previous frame.
    last_speed: f32,
    /// Car speed right before the first toppled prop.
    speed_before: f32,
    /// Lowest car speed after the impact.
    speed_after: f32,
    /// Time of the first toppled prop.
    impact_at: Option<f32>,
    /// Number of toppled props already seen.
    toppled_seen: u32,
    /// Largest car tilt (degrees).
    max_tilt_deg: f32,
    /// Highest car body position (m).
    max_y: f32,
    /// Screenshots that are due.
    shots: Vec<(f32, String)>,
    /// No new screenshot before this time.
    quiet_until: f32,
    /// Number of overview screenshots already taken.
    shots_taken: u32,
}

/// Counts the props, takes the screenshots and prints the summary.
fn observe_props(
    mut commands: Commands,
    time: Res<Time>,
    players: Query<(&Transform, &Velocity), With<Player>>,
    props: Query<(&StreetProp, &Transform, Option<&Sleeping>)>,
    mut state: Local<CheckState>,
    mut exit: MessageWriter<AppExit>,
) {
    let t = time.elapsed_secs();
    let mut total = 0u32;
    let mut toppled = 0u32;
    let mut awake = 0u32;
    for (_, transform, sleeping) in &props {
        total += 1;
        if prop_tilt_deg(transform.rotation) > TOPPLED_TILT_DEG {
            toppled += 1;
        }
        if sleeping.is_some_and(|sleeping| !sleeping.sleeping) {
            awake += 1;
        }
    }

    let speed = players
        .single()
        .map(|(_, velocity)| velocity.linear.length())
        .unwrap_or(0.0);
    if let Ok((transform, _)) = players.single() {
        let up = transform.rotation.mul_vec3(Vec3::Y);
        state.max_tilt_deg = state.max_tilt_deg.max(up.angle_between(Vec3::Y).to_degrees());
        state.max_y = state.max_y.max(transform.translation.y);
    }

    // The first toppled prop marks the collision.
    if toppled > state.toppled_seen && state.impact_at.is_none() {
        state.impact_at = Some(t);
        state.speed_before = state.last_speed;
        state.speed_after = speed;
        state.shots.push((
            t + IMPACT_SHOT_DELAY,
            "target/street_props_impact.png".to_string(),
        ));
        println!(
            "IMPACT t={:.2} speed_before={:.2} m/s toppled={} total={} awake={}",
            t, state.speed_before, toppled, total, awake
        );
    }
    state.toppled_seen = toppled;
    state.last_speed = speed;
    if let Some(impact) = state.impact_at {
        if t <= impact + CONE_TIME {
            state.speed_after = state.speed_after.min(speed);
        }
    }

    // Overview screenshots while the car drives towards the cones.
    if state.shots_taken < 3 && t >= FIRST_SHOT + state.shots_taken as f32 * SHOT_INTERVAL {
        let number = state.shots_taken + 1;
        state.shots_taken = number;
        state.shots.push((
            t + 0.1,
            format!("target/street_props_approach_{}.png", number),
        ));
    }

    // Screenshots that are due.
    let mut due = Vec::new();
    let pending = std::mem::take(&mut state.shots);
    for (due_t, name) in pending {
        if t >= due_t {
            due.push(name);
        } else {
            state.shots.push((due_t, name));
        }
    }
    for name in due {
        println!("SCREENSHOT {name}");
        state.quiet_until = state.quiet_until.max(t + 0.3);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(name));
    }

    // The run ends after the impact screenshot and a short tail.
    let impact_done = state
        .impact_at
        .is_some_and(|impact| t >= impact + IMPACT_SHOT_DELAY + TAIL_TIME);
    let done = (impact_done && state.shots.is_empty() && t >= state.quiet_until) || t >= TIMEOUT;
    if !done {
        return;
    }

    let loss = if state.speed_before > 0.0 {
        (state.speed_before - state.speed_after) / state.speed_before
    } else {
        0.0
    };
    let pass = total > 0
        && toppled > 0
        && state.speed_before > 1.0
        && state.max_tilt_deg < MAX_CAR_TILT_DEG
        && state.max_y < MAX_CAR_Y
        && loss < MAX_SPEED_LOSS
        && awake <= toppled + 5;
    println!(
        "STREET_PROPS_CHECK props_total={} props_toppled={} props_awake={} speed_before={:.2} speed_after={:.2} speed_loss={:.1}% car_max_tilt_deg={:.1} car_max_y={:.2} result={}",
        total,
        toppled,
        awake,
        state.speed_before,
        state.speed_after,
        loss * 100.0,
        state.max_tilt_deg,
        state.max_y,
        if pass { "PASS" } else { "FAIL" },
    );
    if pass {
        exit.write(AppExit::Success);
    } else {
        exit.write(AppExit::error());
    }
}
