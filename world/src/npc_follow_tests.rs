// 실제 물리 스텝(60 Hz, substeps 20)에서 NPC 차체가 논리 위치를 얼마나 따라가는지 재는 테스트
use std::time::Duration;

use bevy::ecs::system::SystemState;
use bevy::prelude::*;
use bevy::time::{TimePlugin, TimeUpdateStrategy};
use bevy_rapier3d::plugin::{ReadRapierContext, WriteRapierContext};
use bevy_rapier3d::prelude::*;
use bevy_rapier3d::utils::iso_to_transform;

use crate::npc::{npc_car_puppet_system, spawn_car_puppet, NpcCarPose};
use crate::traffic::{spawn_npc_car, traffic_drive_system, NpcCar};
use crate::{RoadGraph, SignalClockOffset, VehicleKind, VehicleModels};

const PHYSICS_DT: f32 = 1.0 / 60.0;
/// Frames run before measuring, so bodies and rapier handles exist.
const WARMUP_FRAMES: usize = 4;
/// Puppets render this far behind the newest pose, like the net client.
const RENDER_DELAY: f32 = 0.1;
/// Pose sample rate of the server, Hz.
const NET_HZ: f32 = 15.0;

/// Rapier settings of the game crate's `rapier_config_start_system`.
fn configure_game_rapier(mut context: WriteRapierContext) {
    let Ok(mut context) = context.single_mut() else {
        return;
    };
    let params = &mut context.simulation.integration_parameters;
    params.num_solver_iterations = 6;
    params.warmstart_coefficient = 0.0;
    params.contact_softness.natural_frequency = 50.0;
    params.contact_softness.damping_ratio = 50.0;
}

fn build_models() -> VehicleModels {
    let mut meshes = Assets::<Mesh>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    VehicleModels::build(&mut meshes, &mut materials)
}

/// Game timestep, the real road grid and the traffic drive system.
fn physics_app(models: &VehicleModels, with_traffic: bool) -> App {
    let mut app = App::new();
    app.insert_resource(models.clone())
        .insert_resource(RoadGraph::grid(crate::GRID, crate::BLOCK))
        .insert_resource(SignalClockOffset::default())
        .add_plugins((
            TransformPlugin,
            TimePlugin,
            RapierPhysicsPlugin::<NoUserData>::default(),
        ))
        .insert_resource(TimestepMode::Interpolated {
            dt: PHYSICS_DT,
            time_scale: 1.0,
            substeps: 20,
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            PHYSICS_DT,
        )))
        .add_systems(Startup, configure_game_rapier);
    if with_traffic {
        app.add_systems(Update, traffic_drive_system);
    }
    app
}

/// Ground centre and forward of a car from its logical state, as the drive system sees it.
fn logical_pose(graph: &RoadGraph, car: &NpcCar) -> (Vec3, Vec3) {
    if let Some(turn) = car.turn {
        let t = (turn.distance / turn.curve.length.max(1e-3)).clamp(0.0, 1.0);
        (turn.curve.point(t), turn.curve.tangent(t))
    } else {
        let (start, end) = graph.lane(car.edge, car.from);
        let dir = Vec3::new(end.x - start.x, 0.0, end.z - start.z).normalize_or_zero();
        (start + dir * car.progress, dir)
    }
}

fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

fn yaw_of(forward: Vec3) -> f32 {
    forward.x.atan2(forward.z)
}

fn wrap_pi(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Body pose as rapier holds it after the last physics step (not the rendered,
/// interpolated `Transform`).
fn body_transform(app: &mut App, entity: Entity) -> Option<Transform> {
    let mut state: SystemState<(ReadRapierContext, Query<&RapierRigidBodyHandle>)> =
        SystemState::new(app.world_mut());
    let (context, handles) = state.get(app.world()).expect("rapier system params");
    let handle = handles.get(entity).ok()?;
    let context = context.single().ok()?;
    let body = context.rigidbody_set.bodies.get(handle.0)?;
    Some(iso_to_transform(body.position()))
}

fn body_velocity(app: &mut App, entity: Entity) -> Vec3 {
    let mut state: SystemState<(ReadRapierContext, Query<&RapierRigidBodyHandle>)> =
        SystemState::new(app.world_mut());
    let (context, handles) = state.get(app.world()).expect("rapier system params");
    let Some(handle) = handles.get(entity).ok() else {
        return Vec3::ZERO;
    };
    let Ok(context) = context.single() else {
        return Vec3::ZERO;
    };
    context
        .rigidbody_set
        .bodies
        .get(handle.0)
        .map(|body| body.linvel())
        .unwrap_or(Vec3::ZERO)
}

/// Frame lengths for one run: a constant 144 Hz frame, or a jittered 5 to 30 ms.
#[derive(Clone, Copy)]
enum FrameTiming {
    Hz144,
    Jittered,
}

impl FrameTiming {
    fn label(self) -> &'static str {
        match self {
            FrameTiming::Hz144 => "144Hz",
            FrameTiming::Jittered => "jitter5-30ms",
        }
    }

    /// Deterministic frame length for frame `index`.
    fn dt(self, index: usize) -> f32 {
        match self {
            FrameTiming::Hz144 => 1.0 / 144.0,
            FrameTiming::Jittered => {
                // 32-bit LCG hashed from the frame index: reproducible, uniform in 0..1.
                let state = (index as u32)
                    .wrapping_mul(747_796_405)
                    .wrapping_add(2_891_336_453);
                let u =
                    (state ^ (state >> 16)).wrapping_mul(2_654_435_769) as f32 / u32::MAX as f32;
                0.005 + 0.025 * u
            }
        }
    }
}

#[derive(Default, Debug)]
struct FollowStats {
    frames: usize,
    sim_seconds: f32,
    body_xz: f32,
    body_y: f32,
    body_yaw_deg: f32,
    body_xz_turn: f32,
    turn_frames: usize,
    render_xz: f32,
    stop_body_speed: f32,
    stop_drift: f32,
}

fn report(kind: &str, label: &str, stats: &FollowStats) {
    eprintln!(
        "FOLLOW {kind} {label}: sim={:.1}s frames={} body_xz={:.3} body_y={:.4} body_yaw={:.2}deg \
         body_xz_turn={:.3} (turn frames {}) render_xz={:.3} stopped_body_speed={:.4} stop_drift={:.4}",
        stats.sim_seconds,
        stats.frames,
        stats.body_xz,
        stats.body_y,
        stats.body_yaw_deg,
        stats.body_xz_turn,
        stats.turn_frames,
        stats.render_xz,
        stats.stop_body_speed,
        stats.stop_drift,
    );
}

/// Drives one NPC car through the grid for `seconds` of simulated time and records how
/// far its physics body and rendered transform sit from the logical pose.
fn run_local_npc(timing: FrameTiming, seconds: f32) -> FollowStats {
    let models = build_models();
    let mut app = physics_app(&models, true);
    let start = NpcCar {
        edge: 0,
        from: 0,
        progress: 10.0,
        speed: 11.0,
        cruise: 11.0,
        next_edge: None,
        turn: None,
    };
    let (ground, forward) = {
        let graph = RoadGraph::grid(crate::GRID, crate::BLOCK);
        logical_pose(&graph, &start)
    };
    let kind = VehicleKind::Sedan;
    let center_y = kind.dims().height * 0.5;
    let npc = {
        let mut commands = app.world_mut().commands();
        spawn_npc_car(
            &mut commands,
            &models,
            kind,
            0,
            start,
            ground + Vec3::Y * center_y,
            Quat::from_rotation_y(yaw_of(forward)),
        )
    };
    app.world_mut().flush();

    let mut stats = FollowStats::default();
    let mut stopped_frames = 0usize;
    let mut stop_anchor: Option<Vec3> = None;
    let mut index = 0usize;
    while stats.sim_seconds < seconds {
        let dt = timing.dt(index);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            dt,
        )));
        app.update();
        index += 1;
        stats.sim_seconds += dt;
        if index <= WARMUP_FRAMES {
            continue;
        }
        stats.frames += 1;

        let (target, target_forward, speed, in_turn) = {
            let car = app.world().entity(npc).get::<NpcCar>().unwrap();
            let graph = app.world().resource::<RoadGraph>();
            let (target, target_forward) = logical_pose(graph, car);
            (target, target_forward, car.speed, car.turn.is_some())
        };
        let target = target + Vec3::Y * center_y;
        let body = body_transform(&mut app, npc).expect("NPC body after warmup");
        let body_err = horizontal(body.translation - target).length();
        stats.body_xz = stats.body_xz.max(body_err);
        stats.body_y = stats.body_y.max((body.translation.y - target.y).abs());
        let body_forward = body.rotation * Vec3::Z;
        let yaw_err = wrap_pi(yaw_of(body_forward) - yaw_of(target_forward)).abs();
        stats.body_yaw_deg = stats.body_yaw_deg.max(yaw_err.to_degrees());
        if in_turn {
            stats.turn_frames += 1;
            stats.body_xz_turn = stats.body_xz_turn.max(body_err);
        }
        let rendered = app
            .world()
            .entity(npc)
            .get::<Transform>()
            .unwrap()
            .translation;
        stats.render_xz = stats.render_xz.max(horizontal(rendered - target).length());

        if speed < 1e-3 {
            stopped_frames += 1;
        } else {
            stopped_frames = 0;
            stop_anchor = None;
        }
        // A car held at a red light must not slide once it has been still for a second:
        // its body speed must be ~0 and its body must stay where it stopped.
        if stopped_frames >= 144 {
            let anchor = *stop_anchor.get_or_insert(body.translation);
            let linear = body_velocity(&mut app, npc);
            stats.stop_body_speed = stats.stop_body_speed.max(horizontal(linear).length());
            stats.stop_drift = stats
                .stop_drift
                .max(horizontal(body.translation - anchor).length());
        }
    }
    stats
}

#[test]
fn local_npc_body_follows_logical_pose_at_144hz() {
    let stats = run_local_npc(FrameTiming::Hz144, 60.0);
    report("local", FrameTiming::Hz144.label(), &stats);
    assert!(
        stats.body_xz <= 0.3,
        "body {:.3} m from logical pose",
        stats.body_xz
    );
    assert!(
        stats.body_y < 0.01,
        "body height drifted {:.4} m",
        stats.body_y
    );
}

#[test]
fn local_npc_body_follows_logical_pose_with_jittered_frames() {
    let stats = run_local_npc(FrameTiming::Jittered, 60.0);
    report("local", FrameTiming::Jittered.label(), &stats);
    assert!(
        stats.body_xz <= 0.3,
        "body {:.3} m from logical pose",
        stats.body_xz
    );
    assert!(
        stats.body_y < 0.01,
        "body height drifted {:.4} m",
        stats.body_y
    );
}

#[test]
fn stopped_npc_body_does_not_slide() {
    let models = build_models();
    let mut app = physics_app(&models, true);
    let car = NpcCar {
        edge: 0,
        from: 0,
        progress: 10.0,
        speed: 0.0,
        cruise: 0.0,
        next_edge: None,
        turn: None,
    };
    let (ground, forward) = {
        let graph = RoadGraph::grid(crate::GRID, crate::BLOCK);
        logical_pose(&graph, &car)
    };
    let kind = VehicleKind::Sedan;
    let npc = {
        let mut commands = app.world_mut().commands();
        spawn_npc_car(
            &mut commands,
            &models,
            kind,
            0,
            car,
            ground + Vec3::Y * kind.dims().height * 0.5,
            Quat::from_rotation_y(yaw_of(forward)),
        )
    };
    app.world_mut().flush();
    for _ in 0..240 {
        app.update();
    }
    let body = body_transform(&mut app, npc).expect("NPC body");
    let start = body.translation;
    let rest_speed = body_velocity(&mut app, npc);
    eprintln!("FOLLOW stopped: start={start:?} linvel={rest_speed:?}");
    assert!(
        rest_speed.length() < 0.01,
        "stopped body still moves at {rest_speed:?}"
    );
    let end = body_transform(&mut app, npc).expect("NPC body").translation;
    assert!(
        horizontal(end - start).length() < 0.01,
        "stopped body slid {:?}",
        end - start
    );
}

/// Server-side motion of a car: heading and speed change smoothly, so it turns and speeds up.
fn route_pose(t: f32) -> (f32, f32) {
    let yaw = 0.8 * (0.25 * t).sin();
    let speed = 12.0 + 3.0 * (0.4 * t).sin();
    (yaw, speed)
}

/// Pose samples at `NET_HZ` integrated from `route_pose`, as (time, ground, yaw, speed).
fn net_samples(seconds: f32) -> Vec<(f32, Vec3, f32, f32)> {
    let step = 1.0 / 1500.0;
    let mut ground = Vec3::ZERO;
    let mut samples = Vec::new();
    let count = (seconds * NET_HZ) as usize;
    let mut t = 0.0_f32;
    let mut next_sample = 0usize;
    while samples.len() <= count {
        let (yaw, speed) = route_pose(t);
        if t >= next_sample as f32 / NET_HZ - 1e-6 {
            samples.push((t, ground, yaw, speed));
            next_sample += 1;
        }
        ground += Vec3::new(yaw.sin(), 0.0, yaw.cos()) * speed * step;
        t += step;
    }
    samples
}

/// Pose at `time` by linear interpolation between the two surrounding samples.
fn interpolate_pose(samples: &[(f32, Vec3, f32, f32)], time: f32) -> NpcCarPose {
    let index = samples
        .partition_point(|sample| sample.0 <= time)
        .clamp(1, samples.len() - 1);
    let (t0, g0, y0, s0) = samples[index - 1];
    let (t1, g1, y1, s1) = samples[index];
    let u = ((time - t0) / (t1 - t0)).clamp(0.0, 1.0);
    NpcCarPose {
        kind: VehicleKind::Sedan,
        color_index: 0,
        ground: g0.lerp(g1, u),
        yaw: y0 + (y1 - y0) * u,
        speed: s0 + (s1 - s0) * u,
    }
}

fn run_puppet(timing: FrameTiming, seconds: f32) -> FollowStats {
    let models = build_models();
    let mut app = physics_app(&models, false);
    let samples = net_samples(seconds + 2.0);
    let first = interpolate_pose(&samples, 0.0);
    let kind = VehicleKind::Sedan;
    let center_y = kind.dims().height * 0.5;
    let puppet = {
        let mut commands = app.world_mut().commands();
        spawn_car_puppet(&mut commands, &models, first)
    };
    app.world_mut().flush();
    app.add_systems(Update, npc_car_puppet_system);

    let mut stats = FollowStats::default();
    let mut index = 0usize;
    let mut previous_render: Option<Vec3> = None;
    let mut previous_target: Option<Vec3> = None;
    let mut max_jitter = 0.0_f32;
    while stats.sim_seconds < seconds {
        let dt = timing.dt(index);
        // The pose of this frame is sampled at the time this frame ends, as the net client does.
        stats.sim_seconds += dt;
        let render_time = stats.sim_seconds - RENDER_DELAY;
        let pose = interpolate_pose(&samples, render_time.max(0.0));
        app.world_mut().entity_mut(puppet).insert(pose);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            dt,
        )));
        app.update();
        index += 1;
        if index <= WARMUP_FRAMES {
            continue;
        }
        stats.frames += 1;

        let target = pose.ground + Vec3::Y * center_y;
        let body = body_transform(&mut app, puppet).expect("puppet body after warmup");
        let body_err = horizontal(body.translation - target).length();
        stats.body_xz = stats.body_xz.max(body_err);
        stats.body_y = stats.body_y.max((body.translation.y - target.y).abs());
        let yaw_err = wrap_pi(yaw_of(body.rotation * Vec3::Z) - pose.yaw).abs();
        stats.body_yaw_deg = stats.body_yaw_deg.max(yaw_err.to_degrees());

        // Per-frame motion of the rendered transform against the target's own motion.
        let rendered = app
            .world()
            .entity(puppet)
            .get::<Transform>()
            .unwrap()
            .translation;
        stats.render_xz = stats.render_xz.max(horizontal(rendered - target).length());
        if let (Some(prev_render), Some(prev_target)) = (previous_render, previous_target) {
            let rendered_step = horizontal(rendered - prev_render);
            let target_step = horizontal(target - prev_target);
            max_jitter = max_jitter.max((rendered_step - target_step).length());
        }
        previous_render = Some(rendered);
        previous_target = Some(target);
    }
    eprintln!(
        "FOLLOW puppet {} per_frame_jitter_max={max_jitter:.4} m",
        timing.label()
    );
    stats
}

#[test]
fn puppet_body_follows_interpolated_pose_at_144hz() {
    let stats = run_puppet(FrameTiming::Hz144, 60.0);
    report("puppet", FrameTiming::Hz144.label(), &stats);
    assert!(
        stats.body_xz <= 0.3,
        "puppet body {:.3} m from pose",
        stats.body_xz
    );
}

#[test]
fn puppet_body_follows_interpolated_pose_with_jittered_frames() {
    let stats = run_puppet(FrameTiming::Jittered, 60.0);
    report("puppet", FrameTiming::Jittered.label(), &stats);
    assert!(
        stats.body_xz <= 0.3,
        "puppet body {:.3} m from pose",
        stats.body_xz
    );
}
