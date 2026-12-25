// 원격 플레이어 차량 바퀴의 회전·조향과 보행자 팔다리 걸음 동작을 계산해 적용하는 모듈
use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy_garage_car::CarSpec;
use bevy_garage_net::Body;
use bevy_garage_world::{hero::HeroGait, FootPart, VehicleKind};

/// Real car GLB wheel node names, same list as world/src/npc_models.rs WHEEL_NODES.
/// Only exact name matches are wheels; mesh children such as wheel_L_mesh are not.
pub(crate) const WHEEL_NODES: [&str; 6] = [
    "wheel_FL",
    "wheel_FR",
    "wheel_RL",
    "wheel_RR",
    "wheel_R2L",
    "wheel_R2R",
];

/// Maximum front wheel steering angle in radians.
pub(crate) const MAX_STEER_RAD: f32 = 0.5;
/// Below this speed a front wheel is considered stopped and steers straight.
const LOW_SPEED_START: f32 = 0.5;
/// At and above this speed the bicycle-model steering angle is fully applied.
const LOW_SPEED_FULL: f32 = 2.5;
/// 1/s rate at which the displayed steering angle follows its target.
const STEER_RESPONSE: f32 = 8.0;
/// Longest step used for easing, so a stalled frame never snaps a pose.
const MAX_ANIM_STEP: f32 = 0.05;
/// Frame gaps longer than this are treated as a stall or teleport.
const MAX_FRAME_DT: f32 = 0.25;
/// Highest plausible remote car speed in m/s (about 360 km/h).
const MAX_CAR_SPEED: f32 = 100.0;
/// Highest plausible remote yaw rate in rad/s.
const MAX_YAW_RATE: f32 = 20.0;
/// Highest plausible walking/running speed in m/s for a remote figure.
const MAX_FOOT_SPEED: f32 = 20.0;

// Gait parameters copied from world/src/player.rs (local on-foot character).
const STRIDE_WALK: f32 = 1.35;
const STRIDE_RUN: f32 = 1.9;
const LEG_SWING_WALK: f32 = 0.42;
const LEG_SWING_RUN: f32 = 0.85;
const ARM_SWING_WALK: f32 = 0.32;
const ARM_SWING_RUN: f32 = 0.75;
const ELBOW_BEND_WALK: f32 = 0.12;
const ELBOW_BEND_RUN: f32 = 1.05;
const TORSO_LEAN_WALK: f32 = 0.03;
const TORSO_LEAN_RUN: f32 = 0.2;
const BOB_WALK: f32 = 0.025;
const BOB_RUN: f32 = 0.06;
const GAIT_BLEND_RATE: f32 = 12.0;
const MIN_MOVE_SPEED: f32 = 0.05;
/// Speed above which a remote walker is drawn as running; midpoint of the
/// local walk (4 m/s) and sprint (8 m/s) speeds.
const RUN_SPEED_THRESHOLD: f32 = 6.0;

/// Car animation state of one remote player root.
#[derive(Component, Debug)]
pub(crate) struct RemoteCarAnim {
    radius: f32,
    wheelbase: f32,
    initialized: bool,
    last_position: Vec3,
    last_rotation: Quat,
    speed: f32,
    yaw_rate: f32,
    spin: f32,
    steer: f32,
}

impl RemoteCarAnim {
    pub(crate) fn new(radius: f32, wheelbase: f32) -> Self {
        Self {
            radius: radius.max(0.05),
            wheelbase: wheelbase.max(0.1),
            initialized: false,
            last_position: Vec3::ZERO,
            last_rotation: Quat::IDENTITY,
            speed: 0.0,
            yaw_rate: 0.0,
            spin: 0.0,
            steer: 0.0,
        }
    }

    /// Advances the wheel spin and steering from the interpolated pose change.
    pub(crate) fn observe(&mut self, position: Vec3, rotation: Quat, dt: f32) {
        if dt <= 0.0 || !position.is_finite() || !rotation.is_finite() {
            return;
        }
        self.observe_motion(position, rotation, dt);
        self.spin = (self.spin + self.speed * dt / self.radius).rem_euclid(TAU);
        let target = bicycle_steer_angle(self.wheelbase, self.yaw_rate, self.speed);
        let ease = (dt.min(MAX_ANIM_STEP) * STEER_RESPONSE).min(1.0);
        self.steer += (target - self.steer) * ease;
        if target == 0.0 && self.steer.abs() < 1e-4 {
            self.steer = 0.0;
        }
    }

    fn observe_motion(&mut self, position: Vec3, rotation: Quat, dt: f32) {
        let rotation = rotation.normalize();
        if !self.initialized {
            self.initialized = true;
            self.last_position = position;
            self.last_rotation = rotation;
            self.speed = 0.0;
            self.yaw_rate = 0.0;
            return;
        }
        if dt > MAX_FRAME_DT {
            self.snap_to(position, rotation);
            return;
        }
        let prev_yaw = forward_yaw(self.last_rotation);
        let cur_yaw = forward_yaw(rotation);
        let yaw_rate = wrap_signed(cur_yaw - prev_yaw) / dt;
        let forward = Vec2::new(prev_yaw.sin(), prev_yaw.cos());
        let delta = position - self.last_position;
        let speed = (delta.x * forward.x + delta.z * forward.y) / dt;
        self.last_position = position;
        self.last_rotation = rotation;
        if !speed.is_finite()
            || !yaw_rate.is_finite()
            || speed.abs() > MAX_CAR_SPEED
            || yaw_rate.abs() > MAX_YAW_RATE
        {
            // Teleport or a long stall: do not spin the wheels across the jump.
            self.speed = 0.0;
            self.yaw_rate = 0.0;
        } else {
            self.speed = speed;
            self.yaw_rate = yaw_rate;
        }
    }

    fn snap_to(&mut self, position: Vec3, rotation: Quat) {
        self.last_position = position;
        self.last_rotation = rotation;
        self.speed = 0.0;
        self.yaw_rate = 0.0;
    }
}

/// Builds the car animation parameters for a remote body, or None for a foot player.
pub(crate) fn car_anim_for_body(body: Body) -> Option<RemoteCarAnim> {
    match body {
        Body::RaceCar => {
            let spec = CarSpec::default();
            let front = spec
                .wheel_mount
                .iter()
                .find(|m| m.front)
                .map(|m| m.anchor.z)
                .unwrap_or(0.0);
            let rear = spec
                .wheel_mount
                .iter()
                .filter(|m| !m.front)
                .map(|m| m.anchor.z)
                .sum::<f32>()
                / 2.0;
            Some(RemoteCarAnim::new(spec.wheel_radius, (front - rear).abs()))
        }
        Body::Vehicle { kind, .. } => {
            let kind = VehicleKind::ALL
                .get(kind as usize)
                .copied()
                .unwrap_or(VehicleKind::Sedan);
            let layout = kind.wheel_layout();
            Some(RemoteCarAnim::new(
                layout.radius,
                (layout.front_z - layout.physical_rear_z()).abs(),
            ))
        }
        Body::Foot => None,
    }
}

/// Bicycle-model front wheel steer angle for a yaw rate and signed forward speed.
/// Low speeds fade smoothly to straight ahead and the result is angle limited.
pub(crate) fn bicycle_steer_angle(wheelbase: f32, yaw_rate: f32, speed: f32) -> f32 {
    if wheelbase <= 0.0 || !yaw_rate.is_finite() || !speed.is_finite() {
        return 0.0;
    }
    let fade = smoothstep(LOW_SPEED_START, LOW_SPEED_FULL, speed.abs());
    if fade <= 0.0 || speed == 0.0 {
        return 0.0;
    }
    let angle = (wheelbase * yaw_rate / speed).atan();
    (angle * fade).clamp(-MAX_STEER_RAD, MAX_STEER_RAD)
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn forward_yaw(rotation: Quat) -> f32 {
    let forward = rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

fn wrap_signed(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(TAU) - std::f32::consts::PI
}

/// Rotation of one wheel node in its car visual frame: steer about car Y, spin
/// about car +X (forward roll), then the node's own rest rotation.
pub(crate) fn wheel_rotation(rest_rotation: Quat, spin: f32, steer: f32) -> Quat {
    Quat::from_rotation_y(steer) * Quat::from_rotation_x(spin) * rest_rotation
}

/// Marks a wheel node or wheel entity that a remote car animation drives.
#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct RemoteWheel {
    pub(crate) owner: Entity,
    pub(crate) steerable: bool,
    pub(crate) rest_rotation: Quat,
}

/// On a remote hijacked-vehicle root: real GLB wheel nodes are linked once the
/// scene has been instanced.
#[derive(Component, Default, Debug)]
pub(crate) struct RemoteGlbWheels {
    linked: bool,
}

/// Finds the exact-named wheel nodes of a remote GLB car and tags them.
pub(crate) fn link_remote_glb_wheels_system(
    mut commands: Commands,
    mut roots: Query<(Entity, &mut RemoteGlbWheels, &Children)>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    tagged: Query<(), With<RemoteWheel>>,
) {
    for (root, mut glb, root_children) in &mut roots {
        if glb.linked {
            continue;
        }
        let mut nodes = Vec::new();
        let mut stack: Vec<Entity> = root_children.iter().collect();
        while let Some(entity) = stack.pop() {
            if let Ok(name) = names.get(entity) {
                if WHEEL_NODES.contains(&name.as_str()) && tagged.get(entity).is_err() {
                    nodes.push((entity, name.as_str().to_string()));
                }
            }
            if let Ok(kids) = children.get(entity) {
                stack.extend(kids.iter());
            }
        }
        if nodes.is_empty() {
            continue;
        }
        for (entity, name) in nodes {
            let rest_rotation = transforms
                .get(entity)
                .map(|t| t.rotation)
                .unwrap_or(Quat::IDENTITY);
            commands.entity(entity).insert(RemoteWheel {
                owner: root,
                steerable: is_front_wheel_node(&name),
                rest_rotation,
            });
        }
        glb.linked = true;
    }
}

fn is_front_wheel_node(name: &str) -> bool {
    matches!(name, "wheel_FL" | "wheel_FR")
}

/// Advances every remote car from its interpolated pose and writes wheel rotations.
pub(crate) fn animate_remote_cars_system(
    time: Res<Time>,
    mut roots: Query<(Entity, &Transform, &mut RemoteCarAnim), Without<RemoteWheel>>,
    mut wheels: Query<(&mut Transform, &RemoteWheel), Without<RemoteCarAnim>>,
) {
    let dt = time.delta_secs();
    let mut poses: HashMap<Entity, (f32, f32)> = HashMap::new();
    for (entity, transform, mut anim) in &mut roots {
        anim.observe(transform.translation, transform.rotation, dt);
        poses.insert(entity, (anim.spin, anim.steer));
    }
    for (mut transform, wheel) in &mut wheels {
        let Some(&(spin, steer)) = poses.get(&wheel.owner) else {
            continue;
        };
        let steer = if wheel.steerable { steer } else { 0.0 };
        transform.rotation = wheel_rotation(wheel.rest_rotation, spin, steer);
    }
}

/// Rest transform of one animated foot pivot.
#[derive(Clone, Copy, Debug)]
struct PivotRest {
    entity: Entity,
    translation: Vec3,
    rotation: Quat,
}

/// Pivots of a remote foot character visual.
#[derive(Clone, Copy, Debug)]
struct FootLimbs {
    visual_root: PivotRest,
    upper_body: PivotRest,
    left_leg: PivotRest,
    right_leg: PivotRest,
    left_knee: PivotRest,
    right_knee: PivotRest,
    left_arm: PivotRest,
    right_arm: PivotRest,
    left_elbow: PivotRest,
    right_elbow: PivotRest,
}

/// Gait state of one remote foot player root.
#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct RemoteFootAnim {
    initialized: bool,
    last_position: Vec3,
    phase: f32,
    blend: f32,
    run_blend: f32,
    limbs: Option<FootLimbs>,
}

impl RemoteFootAnim {
    pub(crate) fn new() -> Self {
        Self {
            initialized: false,
            last_position: Vec3::ZERO,
            phase: 0.0,
            blend: 0.0,
            run_blend: 0.0,
            limbs: None,
        }
    }

    /// Walk phase, blend and run blend for the real-model gait (`hero.rs`).
    pub(crate) fn gait(&self) -> (f32, f32, f32) {
        (self.phase, self.blend, self.run_blend)
    }

    /// Advances the walk phase from horizontal movement and eases the blend.
    pub(crate) fn observe(&mut self, position: Vec3, dt: f32) {
        if dt <= 0.0 || !position.is_finite() {
            return;
        }
        if !self.initialized {
            self.initialized = true;
            self.last_position = position;
            return;
        }
        let delta = position - self.last_position;
        self.last_position = position;
        let moved = Vec2::new(delta.x, delta.z).length();
        let speed = moved / dt;
        // A teleport or a long stall shows up as an impossible frame speed:
        // do not advance the stride; the blend eases the limbs back to rest.
        let valid = dt <= MAX_FRAME_DT && speed.is_finite() && speed <= MAX_FOOT_SPEED;
        let moved = if valid { moved } else { 0.0 };
        self.advance(moved, dt);
    }

    fn advance(&mut self, moved: f32, dt: f32) {
        let speed = moved / dt;
        let moving = speed > MIN_MOVE_SPEED;
        let target = if moving { 1.0 } else { 0.0 };
        let run_target = if moving && speed > RUN_SPEED_THRESHOLD {
            1.0
        } else {
            0.0
        };
        let ease = (dt.min(MAX_ANIM_STEP) * GAIT_BLEND_RATE).min(1.0);
        self.blend += (target - self.blend) * ease;
        self.run_blend += (run_target - self.run_blend) * ease;
        if moving {
            let stride = STRIDE_WALK + (STRIDE_RUN - STRIDE_WALK) * self.run_blend;
            self.phase = (self.phase + moved * TAU / stride).rem_euclid(TAU);
        } else if self.blend < 1e-3 {
            self.blend = 0.0;
            self.run_blend = 0.0;
        }
    }
}

/// Limb angles and bob for one frame of the walk, matching world/src/player.rs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct GaitPose {
    left_leg: f32,
    right_leg: f32,
    left_knee: f32,
    right_knee: f32,
    left_arm: f32,
    right_arm: f32,
    elbow_bend: f32,
    torso_lean: f32,
    bob: f32,
}

fn gait_pose(phase: f32, blend: f32, run_blend: f32) -> GaitPose {
    if blend <= 0.0 {
        return GaitPose::default();
    }
    let swing = phase.sin();
    let leg_amp = LEG_SWING_WALK + (LEG_SWING_RUN - LEG_SWING_WALK) * run_blend;
    let arm_amp = ARM_SWING_WALK + (ARM_SWING_RUN - ARM_SWING_WALK) * run_blend;
    let elbow = ELBOW_BEND_WALK + (ELBOW_BEND_RUN - ELBOW_BEND_WALK) * run_blend;
    let lean = TORSO_LEAN_WALK + (TORSO_LEAN_RUN - TORSO_LEAN_WALK) * run_blend;
    let bob_amp = BOB_WALK + (BOB_RUN - BOB_WALK) * run_blend;
    let leg = swing * leg_amp * blend;
    let arm = swing * arm_amp * blend;
    GaitPose {
        left_leg: leg,
        right_leg: -leg,
        left_knee: 0.0,
        right_knee: 0.0,
        left_arm: -arm,
        right_arm: arm,
        elbow_bend: -elbow * blend,
        torso_lean: lean * blend,
        bob: bob_amp * blend * 0.5 * (1.0 + (2.0 * phase).cos()),
    }
}

fn first_part_child(
    children: &Query<&Children>,
    is_part: &Query<(), With<FootPart>>,
    parent: Entity,
) -> Option<Entity> {
    children
        .get(parent)
        .ok()?
        .iter()
        .find(|&child| is_part.get(child).is_ok())
}

fn find_foot_limbs(
    root: Entity,
    children: &Query<&Children>,
    is_part: &Query<(), With<FootPart>>,
    parts: &mut Query<&mut Transform, With<FootPart>>,
) -> Option<FootLimbs> {
    let root_children = children.get(root).ok()?;
    let visual_root = root_children.iter().find_map(|child| {
        if is_part.get(child).is_ok() {
            return Some(child);
        }
        children
            .get(child)
            .ok()
            .and_then(|kids| kids.iter().find(|&grand| is_part.get(grand).is_ok()))
    })?;
    let visual_children = children.get(visual_root).ok()?;
    let mut left_leg = None;
    let mut right_leg = None;
    let mut upper_body = None;
    for child in visual_children.iter() {
        if is_part.get(child).is_err() {
            continue;
        }
        let translation = parts.get_mut(child).ok()?.translation;
        if translation.y > 0.05 {
            upper_body = Some(child);
        } else if translation.x > 0.0 {
            left_leg = Some(child);
        } else if translation.x < 0.0 {
            right_leg = Some(child);
        }
    }
    let left_leg = left_leg?;
    let right_leg = right_leg?;
    let upper_body = upper_body?;
    let left_knee = first_part_child(children, is_part, left_leg)?;
    let right_knee = first_part_child(children, is_part, right_leg)?;
    let upper_children = children.get(upper_body).ok()?;
    let mut left_arm = None;
    let mut right_arm = None;
    for child in upper_children.iter() {
        if is_part.get(child).is_err() {
            continue;
        }
        let translation = parts.get_mut(child).ok()?.translation;
        if translation.x > 0.0 {
            left_arm = Some(child);
        } else if translation.x < 0.0 {
            right_arm = Some(child);
        }
    }
    let left_arm = left_arm?;
    let right_arm = right_arm?;
    let left_elbow = first_part_child(children, is_part, left_arm)?;
    let right_elbow = first_part_child(children, is_part, right_arm)?;
    let rest =
        |entity: Entity, parts: &mut Query<&mut Transform, With<FootPart>>| -> Option<PivotRest> {
            let transform = parts.get_mut(entity).ok()?;
            Some(PivotRest {
                entity,
                translation: transform.translation,
                rotation: transform.rotation,
            })
        };
    Some(FootLimbs {
        visual_root: rest(visual_root, parts)?,
        upper_body: rest(upper_body, parts)?,
        left_leg: rest(left_leg, parts)?,
        right_leg: rest(right_leg, parts)?,
        left_knee: rest(left_knee, parts)?,
        right_knee: rest(right_knee, parts)?,
        left_arm: rest(left_arm, parts)?,
        right_arm: rest(right_arm, parts)?,
        left_elbow: rest(left_elbow, parts)?,
        right_elbow: rest(right_elbow, parts)?,
    })
}

fn set_pivot(
    parts: &mut Query<&mut Transform, With<FootPart>>,
    rest: &PivotRest,
    offset: Vec3,
    rotation: Quat,
) {
    if let Ok(mut transform) = parts.get_mut(rest.entity) {
        transform.translation = rest.translation + offset;
        transform.rotation = rest.rotation * rotation;
    }
}

fn apply_foot_pose(
    limbs: &FootLimbs,
    parts: &mut Query<&mut Transform, With<FootPart>>,
    pose: GaitPose,
) {
    set_pivot(
        parts,
        &limbs.visual_root,
        Vec3::Y * pose.bob,
        Quat::IDENTITY,
    );
    set_pivot(
        parts,
        &limbs.upper_body,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.torso_lean),
    );
    set_pivot(
        parts,
        &limbs.left_leg,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.left_leg),
    );
    set_pivot(
        parts,
        &limbs.right_leg,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.right_leg),
    );
    set_pivot(
        parts,
        &limbs.left_knee,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.left_knee),
    );
    set_pivot(
        parts,
        &limbs.right_knee,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.right_knee),
    );
    set_pivot(
        parts,
        &limbs.left_arm,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.left_arm),
    );
    set_pivot(
        parts,
        &limbs.right_arm,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.right_arm),
    );
    set_pivot(
        parts,
        &limbs.left_elbow,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.elbow_bend),
    );
    set_pivot(
        parts,
        &limbs.right_elbow,
        Vec3::ZERO,
        Quat::from_rotation_x(pose.elbow_bend),
    );
}

/// Advances every remote foot player from its interpolated pose and poses the limbs.
pub(crate) fn animate_remote_feet_system(
    time: Res<Time>,
    mut roots: Query<(Entity, &Transform, &mut RemoteFootAnim), Without<FootPart>>,
    children: Query<&Children>,
    is_part: Query<(), With<FootPart>>,
    mut parts: Query<&mut Transform, With<FootPart>>,
    mut hero_gaits: Query<&mut HeroGait>,
) {
    let dt = time.delta_secs();
    for (root, transform, mut anim) in &mut roots {
        anim.observe(transform.translation, dt);
        // The real-model figure is a child of the root and follows the same walk state.
        // 주캐릭터의 걸음 위상은 이동 거리로 세므로 진폭과 공중 상태만 옮긴다.
        let (_, blend, run_blend) = anim.gait();
        if let Ok(kids) = children.get(root) {
            for child in kids.iter() {
                if let Ok(mut gait) = hero_gaits.get_mut(child) {
                    gait.set_blend(blend, run_blend, 0.0);
                    gait.observe_motion(transform.translation, transform.rotation);
                    break;
                }
            }
        }
        if anim.limbs.is_none() {
            anim.limbs = find_foot_limbs(root, &children, &is_part, &mut parts);
        }
        let Some(limbs) = anim.limbs else {
            continue;
        };
        apply_foot_pose(
            &limbs,
            &mut parts,
            gait_pose(anim.phase, anim.blend, anim.run_blend),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;
    use bevy::time::TimeUpdateStrategy;
    use bevy_garage_world::hero::{hero_pose, HeroDims, HERO_STRIDE_WALK};
    use bevy_garage_world::spawn_foot_character_visual;
    use std::f32::consts::{FRAC_PI_2, TAU};
    use std::time::Duration;

    const DT: f32 = 1.0 / 60.0;

    fn angle_diff(a: f32, b: f32) -> f32 {
        wrap_signed(a - b)
    }

    fn step_forward(anim: &mut RemoteCarAnim, pos: &mut Vec3, yaw: f32, speed: f32, steps: usize) {
        let rotation = Quat::from_rotation_y(yaw);
        for _ in 0..steps {
            *pos += rotation * Vec3::Z * speed * DT;
            anim.observe(*pos, rotation, DT);
        }
    }

    #[test]
    fn forward_motion_spins_wheels_forward_at_speed_over_radius() {
        let mut anim = RemoteCarAnim::new(0.35, 2.7);
        let mut pos = Vec3::ZERO;
        anim.observe(pos, Quat::IDENTITY, DT);
        step_forward(&mut anim, &mut pos, 0.0, 10.0, 60);
        assert!((anim.speed - 10.0).abs() < 1e-2, "speed {}", anim.speed);
        let expected = (10.0 / 0.35) % TAU;
        assert!(
            angle_diff(anim.spin, expected).abs() < 1e-2,
            "spin {} expected {expected}",
            anim.spin
        );
        assert!(anim.steer.abs() < 1e-4, "straight steer {}", anim.steer);
        assert!(anim.yaw_rate.abs() < 1e-3);
        // Positive spin rotates the top of a wheel toward +Z (forward).
        let rolling = wheel_rotation(Quat::IDENTITY, 0.5, 0.0);
        assert!((rolling * Vec3::Y).z > 0.0);
    }

    #[test]
    fn reverse_motion_spins_wheels_backward() {
        let mut anim = RemoteCarAnim::new(0.35, 2.7);
        let mut pos = Vec3::ZERO;
        anim.observe(pos, Quat::IDENTITY, DT);
        step_forward(&mut anim, &mut pos, 0.0, -8.0, 60);
        assert!((anim.speed + 8.0).abs() < 1e-2, "speed {}", anim.speed);
        let expected = (-8.0 / 0.35_f32).rem_euclid(TAU);
        assert!(
            angle_diff(anim.spin, expected).abs() < 1e-2,
            "reverse spin {} expected {expected}",
            anim.spin
        );
        let forward = wheel_rotation(Quat::IDENTITY, 0.5, 0.0) * Vec3::Y;
        let backward = wheel_rotation(Quat::IDENTITY, -0.5, 0.0) * Vec3::Y;
        assert!(forward.z > 0.0 && backward.z < 0.0);
    }

    #[test]
    fn turning_sets_bicycle_steer_angle_and_rear_wheels_stay_straight() {
        let wheelbase = 2.7;
        let mut anim = RemoteCarAnim::new(0.35, wheelbase);
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0_f32;
        anim.observe(pos, Quat::from_rotation_y(yaw), DT);
        let yaw_rate = 0.6_f32;
        let speed = 8.0_f32;
        for _ in 0..120 {
            yaw += yaw_rate * DT;
            let rotation = Quat::from_rotation_y(yaw);
            pos += rotation * Vec3::Z * speed * DT;
            anim.observe(pos, rotation, DT);
        }
        assert!(
            (anim.yaw_rate - yaw_rate).abs() < 0.02,
            "yaw rate {}",
            anim.yaw_rate
        );
        assert!((anim.speed - speed).abs() < 0.1, "speed {}", anim.speed);
        let expected = (wheelbase * yaw_rate / speed).atan();
        assert!(
            (anim.steer - expected).abs() < 5e-3,
            "steer {} expected {expected}",
            anim.steer
        );
        assert!(anim.steer > 0.0);
        // Opposite yaw gives opposite lock.
        let mut left = RemoteCarAnim::new(0.35, wheelbase);
        left.observe(pos, Quat::from_rotation_y(yaw), DT);
        left.observe(
            pos + Quat::from_rotation_y(yaw - 0.01) * Vec3::Z * 0.1,
            Quat::from_rotation_y(yaw - 0.01),
            DT,
        );
        assert!(left.yaw_rate < 0.0);
        // Front wheel rotates about car Y by the steer angle; rear wheel does not.
        let rest = Quat::from_rotation_z(FRAC_PI_2);
        let rear = wheel_rotation(rest, 0.4, 0.0);
        let front = wheel_rotation(rest, 0.4, 0.3);
        assert!(rear.dot(front).abs() < 0.9999);
        assert!(front.dot(Quat::from_rotation_y(0.3) * rear).abs() > 0.9999);
    }

    #[test]
    fn low_speed_steer_fades_to_zero_and_angle_is_limited() {
        let wheelbase = 2.7;
        assert_eq!(bicycle_steer_angle(wheelbase, 1.0, 0.0), 0.0);
        assert_eq!(bicycle_steer_angle(wheelbase, 1.0, 0.2), 0.0);
        let slow = bicycle_steer_angle(wheelbase, 0.6, 0.8).abs();
        let medium = bicycle_steer_angle(wheelbase, 0.6, 1.5).abs();
        let full = bicycle_steer_angle(wheelbase, 0.6, 3.0).abs();
        assert!(slow > 0.0 && slow < medium && medium < full);
        assert!(full <= MAX_STEER_RAD + 1e-6);
        let capped = bicycle_steer_angle(wheelbase, 50.0, 5.0);
        assert!((capped - MAX_STEER_RAD).abs() < 1e-5, "capped {capped}");
    }

    #[test]
    fn stopping_stops_wheel_spin_and_eases_steer_to_zero() {
        let mut anim = RemoteCarAnim::new(0.35, 2.7);
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0_f32;
        anim.observe(pos, Quat::from_rotation_y(yaw), DT);
        for _ in 0..60 {
            yaw += 0.5 * DT;
            let rotation = Quat::from_rotation_y(yaw);
            pos += rotation * Vec3::Z * 8.0 * DT;
            anim.observe(pos, rotation, DT);
        }
        assert!(anim.steer > 0.05);
        let spin_before = anim.spin;
        let steer_before = anim.steer;
        let rotation = Quat::from_rotation_y(yaw);
        // Hold still: the interpolated pose stops changing.
        anim.observe(pos, rotation, DT);
        assert!(anim.speed.abs() < 1e-5);
        assert!(anim.spin - spin_before < 1e-5, "wheels kept spinning");
        // Steering is still easing out, not snapped straight in one frame.
        assert!(anim.steer > 0.0 && anim.steer < steer_before);
        for _ in 0..120 {
            anim.observe(pos, rotation, DT);
        }
        assert!(
            anim.steer < 1e-3,
            "steer did not return to zero: {}",
            anim.steer
        );
        assert!(angle_diff(anim.spin, spin_before).abs() < 1e-4);
    }

    #[test]
    fn teleport_freezes_spin_without_rotating_wheels_across_the_jump() {
        let mut anim = RemoteCarAnim::new(0.35, 2.7);
        let mut pos = Vec3::ZERO;
        anim.observe(pos, Quat::IDENTITY, DT);
        step_forward(&mut anim, &mut pos, 0.0, 12.0, 30);
        let spin_before = anim.spin;
        // Jump 60 m in one frame with a large yaw change: not plausible motion.
        let rotation = Quat::from_rotation_y(1.2);
        anim.observe(pos + Vec3::new(60.0, 0.0, 0.0), rotation, DT);
        assert_eq!(anim.speed, 0.0);
        assert_eq!(anim.yaw_rate, 0.0);
        assert!(
            angle_diff(anim.spin, spin_before).abs() < 1e-5,
            "spin jumped from {spin_before} to {}",
            anim.spin
        );
        // A long frame gap is also a discontinuity.
        let mut after_gap = pos + Vec3::new(60.0, 0.0, 3.0);
        anim.observe(after_gap, rotation, 1.0);
        assert_eq!(anim.speed, 0.0);
        assert!(angle_diff(anim.spin, spin_before).abs() < 1e-5);
        // Normal motion resumes after the jump without a huge spin.
        after_gap += rotation * Vec3::Z * 8.0 * DT;
        anim.observe(after_gap, rotation, DT);
        assert!(
            (anim.speed - 8.0).abs() < 0.2,
            "resumed speed {}",
            anim.speed
        );
        let expected_step = 8.0 * DT / 0.35;
        let spin_step = angle_diff(anim.spin, spin_before);
        assert!(
            (spin_step - expected_step).abs() < 0.05,
            "resumed spin step {spin_step} expected {expected_step}"
        );
    }

    #[test]
    fn steering_follows_turn_sign_for_reverse() {
        // Reversing while yaw decreases (turning the nose right) means the wheels
        // point left: steering angle is positive for a left lock.
        let wheelbase = 2.7;
        let mut anim = RemoteCarAnim::new(0.35, wheelbase);
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0_f32;
        anim.observe(pos, Quat::from_rotation_y(yaw), DT);
        for _ in 0..120 {
            yaw -= 0.3 * DT;
            let rotation = Quat::from_rotation_y(yaw);
            pos -= rotation * Vec3::Z * 5.0 * DT;
            anim.observe(pos, rotation, DT);
        }
        assert!((anim.speed + 5.0).abs() < 0.1, "speed {}", anim.speed);
        assert!((anim.yaw_rate + 0.3).abs() < 0.02);
        let expected = (wheelbase * -0.3 / -5.0).atan();
        assert!(
            (anim.steer - expected).abs() < 5e-3,
            "steer {} expected {expected}",
            anim.steer
        );
        assert!(anim.steer > 0.0);
    }

    fn anim_app(add_systems: impl FnOnce(&mut App)) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
                DT,
            )));
        add_systems(&mut app);
        app
    }

    #[test]
    fn glb_wheel_nodes_are_linked_by_exact_name_and_only_front_nodes_steer() {
        let mut app = anim_app(|app| {
            app.add_systems(
                Update,
                (link_remote_glb_wheels_system, animate_remote_cars_system).chain(),
            );
        });
        let root = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0.0, 0.0, 0.0),
                RemoteCarAnim::new(0.33, 2.85),
                RemoteGlbWheels::default(),
            ))
            .id();
        let visual = app
            .world_mut()
            .spawn((Transform::from_xyz(0.0, -0.4, 0.0), ChildOf(root)))
            .id();
        let names = ["wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR"];
        let mut wheels = Vec::new();
        for name in names {
            let rest = Quat::from_rotation_z(FRAC_PI_2);
            let wheel = app
                .world_mut()
                .spawn((
                    Name::new(name),
                    Transform::from_xyz(0.7, 0.4, 0.0).with_rotation(rest),
                    ChildOf(visual),
                ))
                .id();
            app.world_mut().spawn((
                Name::new(format!("{name}_mesh")),
                Transform::IDENTITY,
                ChildOf(wheel),
            ));
            wheels.push((name, wheel));
        }
        // A mesh child whose name merely contains a wheel node name is not a wheel.
        let mesh_only = app
            .world_mut()
            .spawn((
                Name::new("wheel_L_mesh"),
                Transform::IDENTITY,
                ChildOf(visual),
            ))
            .id();
        app.update();

        let world = app.world();
        for (name, wheel) in &wheels {
            let tag = world
                .entity(*wheel)
                .get::<RemoteWheel>()
                .unwrap_or_else(|| panic!("{name} not tagged"));
            assert_eq!(tag.owner, root);
            assert_eq!(tag.steerable, name.starts_with("wheel_F"));
        }
        assert!(world.entity(mesh_only).get::<RemoteWheel>().is_none());

        // Drive forward in a left turn.
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0_f32;
        for _ in 0..60 {
            yaw += 0.5 * DT;
            let rotation = Quat::from_rotation_y(yaw);
            pos += rotation * Vec3::Z * 8.0 * DT;
            let mut entity = app.world_mut().entity_mut(root);
            let mut tf = entity.get_mut::<Transform>().unwrap();
            tf.translation = pos;
            tf.rotation = rotation;
            app.update();
        }
        let steer = app
            .world()
            .entity(root)
            .get::<RemoteCarAnim>()
            .unwrap()
            .steer;
        assert!(steer > 0.05, "steer {steer}");
        let mut front = Vec::new();
        let mut rear = Vec::new();
        for (name, wheel) in &wheels {
            let tf = *app.world().entity(*wheel).get::<Transform>().unwrap();
            let rest = Quat::from_rotation_z(FRAC_PI_2);
            // Undo the rest orientation to read the applied car-frame rotation.
            let applied = tf.rotation * rest.inverse();
            if name.starts_with("wheel_F") {
                front.push(applied);
            } else {
                rear.push(applied);
            }
        }
        // Front wheels carry a yaw (steer) component: q = R_y(steer) * R_x(spin).
        for q in &front {
            let axle = *q * Vec3::X;
            assert!(axle.z.abs() > 0.01, "front wheel did not steer: {axle:?}");
            let expected_axle = Quat::from_rotation_y(steer) * Vec3::X;
            assert!(
                (axle - expected_axle).length() < 1e-4,
                "axle {axle:?} expected {expected_axle:?}"
            );
            // Without the steer, only the roll about car X remains.
            let spin_only = Quat::from_rotation_y(-steer) * *q;
            let rolled_axle = spin_only * Vec3::X;
            assert!((rolled_axle - Vec3::X).length() < 1e-4);
        }
        for q in &rear {
            let axle = *q * Vec3::X;
            // Rear wheels only roll about car X: q * X stays along X.
            assert!(
                (axle - Vec3::X).length() < 1e-4,
                "rear wheel steered: {axle:?}"
            );
        }
        // Mesh child never moves.
        let mut mesh_query = app.world_mut().query::<(&Name, &Transform)>();
        let mut checked_mesh = 0;
        for (name, tf) in mesh_query.iter(app.world()) {
            if name.as_str() == "wheel_FL_mesh" {
                assert_eq!(*tf, Transform::IDENTITY);
                checked_mesh += 1;
            }
        }
        assert_eq!(checked_mesh, 1);
    }

    #[test]
    fn race_car_wheel_rotation_preserves_axle_along_car_x() {
        for left in [true, false] {
            let rest = crate::remote::remote_wheel_rotation(left);
            let joint_axis = if left { -Vec3::Y } else { Vec3::Y };
            for (spin, steer) in [(0.0, 0.0), (1.2, 0.0), (0.0, 0.4), (2.4, -0.4)] {
                let rotation = wheel_rotation(rest, spin, steer);
                let axle = rotation * joint_axis;
                if steer == 0.0 {
                    assert!(
                        (axle.abs() - Vec3::X).length() < 1e-4,
                        "left={left} spin={spin} steer={steer}: axle {axle:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn foot_gait_walks_on_distance_and_returns_to_stand_when_stopped() {
        let mut app = anim_app(|app| {
            app.init_resource::<Assets<Mesh>>()
                .init_resource::<Assets<StandardMaterial>>()
                .add_systems(Update, animate_remote_feet_system);
        });
        let root = app
            .world_mut()
            .spawn((Transform::from_xyz(0.0, 0.9, 0.0), RemoteFootAnim::new()))
            .id();
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut meshes: ResMut<Assets<Mesh>>,
                      mut materials: ResMut<Assets<StandardMaterial>>| {
                    let visual = spawn_foot_character_visual(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        Transform::IDENTITY,
                        None,
                    );
                    commands.entity(visual).insert(ChildOf(root));
                },
            )
            .unwrap();
        // Warm up two frames so time starts advancing and the animation initializes.
        app.update();
        app.update();

        let rest: HashMap<Entity, Transform> = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(Entity, &Transform), With<FootPart>>();
            q.iter(world).map(|(e, t)| (e, *t)).collect()
        };
        assert!(rest.len() >= 10, "foot parts {}", rest.len());

        // Walk 1 m/s along +Z for one second.
        let mut z = 0.0_f32;
        for _ in 0..60 {
            z += DT;
            app.world_mut()
                .entity_mut(root)
                .get_mut::<Transform>()
                .unwrap()
                .translation = Vec3::new(0.0, 0.9, z);
            app.update();
        }
        let anim = *app.world().entity(root).get::<RemoteFootAnim>().unwrap();
        let expected_phase = (TAU / STRIDE_WALK) % TAU;
        assert!(
            (anim.phase - expected_phase).abs() < 1e-2,
            "phase {} expected {expected_phase}",
            anim.phase
        );
        assert!(anim.blend > 0.99, "blend {}", anim.blend);
        // Limbs moved away from their rest pose while walking.
        let moved_parts = moved_foot_parts(&mut app, &rest);
        assert!(moved_parts >= 6, "only {moved_parts} foot parts moved");

        // Stop: the blend eases out and every pivot returns exactly to rest.
        let blend_before = anim.blend;
        app.update();
        let anim = *app.world().entity(root).get::<RemoteFootAnim>().unwrap();
        assert!(
            anim.blend < blend_before && anim.blend > 0.5,
            "blend snapped {}",
            anim.blend
        );
        for _ in 0..120 {
            app.update();
        }
        let anim = *app.world().entity(root).get::<RemoteFootAnim>().unwrap();
        assert_eq!(anim.blend, 0.0);
        assert!(
            moved_foot_parts(&mut app, &rest) == 0,
            "limbs did not return to rest"
        );
    }

    #[test]
    fn remote_walk_drives_the_real_model_gait() {
        let mut app = anim_app(|app| {
            app.init_resource::<Assets<Mesh>>()
                .init_resource::<Assets<StandardMaterial>>()
                .add_systems(Update, animate_remote_feet_system);
        });
        let root = app
            .world_mut()
            .spawn((Transform::from_xyz(0.0, 0.9, 0.0), RemoteFootAnim::new()))
            .id();
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut meshes: ResMut<Assets<Mesh>>,
                      mut materials: ResMut<Assets<StandardMaterial>>| {
                    let visual = spawn_foot_character_visual(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        Transform::IDENTITY,
                        None,
                    );
                    commands
                        .entity(visual)
                        .insert((ChildOf(root), HeroGait::new(Vec3::new(0.0, 0.9, 0.0))));
                },
            )
            .unwrap();
        app.update();
        app.update();

        let mut z = 0.0_f32;
        for _ in 0..60 {
            z += DT;
            app.world_mut()
                .entity_mut(root)
                .get_mut::<Transform>()
                .unwrap()
                .translation = Vec3::new(0.0, 0.9, z);
            app.update();
        }
        let gait = hero_gait_of(&mut app);
        // 주캐릭터 위상은 이동 거리 z를 주캐릭터 보폭으로 나눈 만큼 돈다.
        let expected = (z * TAU / HERO_STRIDE_WALK).rem_euclid(TAU);
        assert!(
            (gait.phase - expected).abs() < 1e-4,
            "phase {} want {expected}",
            gait.phase
        );
        assert!(gait.blend > 0.99, "blend {}", gait.blend);
        assert_eq!(gait.dir, 1.0);
        // 한 순간의 위상에서는 다리가 거의 곧을 수 있으므로 한 주기를 나눠 본다.
        let swing = (0..8)
            .map(|i| {
                let mut cycle_gait = gait;
                cycle_gait.phase = i as f32 * TAU / 8.;
                hero_pose(&cycle_gait, &HeroDims::default(), 0.0)
                    .upper_leg_l
                    .abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(swing > 0.3, "real model legs stayed still, swing {swing}");

        // Walking backward flips the direction the feet are planted for.
        for _ in 0..30 {
            z -= DT;
            app.world_mut()
                .entity_mut(root)
                .get_mut::<Transform>()
                .unwrap()
                .translation = Vec3::new(0.0, 0.9, z);
            app.update();
        }
        assert_eq!(hero_gait_of(&mut app).dir, -1.0);
    }

    fn hero_gait_of(app: &mut App) -> HeroGait {
        let world = app.world_mut();
        let mut q = world.query::<&HeroGait>();
        *q.iter(world).next().expect("hero gait on the visual")
    }

    fn moved_foot_parts(app: &mut App, rest: &HashMap<Entity, Transform>) -> usize {
        let world = app.world_mut();
        let mut q = world.query_filtered::<(Entity, &Transform), With<FootPart>>();
        q.iter(world)
            .filter(|(e, tf)| {
                let r = rest[e];
                (r.translation - tf.translation).length() > 1e-4
                    || r.rotation.dot(tf.rotation).abs() < 0.9999
            })
            .count()
    }

    #[test]
    fn fast_foot_movement_blends_to_the_run_gait() {
        let mut anim = RemoteFootAnim::new();
        let mut pos = Vec3::new(0.0, 0.9, 0.0);
        anim.observe(pos, DT);
        let mut moved = 0.0_f32;
        for _ in 0..90 {
            let step = 8.0 * DT;
            pos.z += step;
            moved += step;
            anim.observe(pos, DT);
        }
        assert!(anim.blend > 0.99, "blend {}", anim.blend);
        assert!(anim.run_blend > 0.99, "run_blend {}", anim.run_blend);
        assert!(moved > 0.0);
        // Once the run blend is full, phase advances by distance / run stride.
        let phase_before = anim.phase;
        let mut extra = 0.0_f32;
        for _ in 0..30 {
            let step = 8.0 * DT;
            pos.z += step;
            extra += step;
            anim.observe(pos, DT);
        }
        let expected = phase_before + extra * TAU / STRIDE_RUN;
        assert!(
            angle_diff(anim.phase, expected).abs() < 0.05,
            "run phase {} expected {expected}",
            anim.phase
        );
        let walk = gait_pose(std::f32::consts::FRAC_PI_2, 1.0, 0.0);
        let run = gait_pose(std::f32::consts::FRAC_PI_2, 1.0, 1.0);
        assert!((walk.left_leg - LEG_SWING_WALK).abs() < 1e-5);
        assert!((run.left_leg - LEG_SWING_RUN).abs() < 1e-5);
        assert!(run.left_arm.abs() > walk.left_arm.abs());
        assert!(-run.left_leg == run.right_leg);
    }

    #[test]
    fn foot_teleport_does_not_advance_stride_and_blend_eases_out() {
        let mut anim = RemoteFootAnim::new();
        let mut pos = Vec3::new(0.0, 0.9, 0.0);
        anim.observe(pos, DT);
        for _ in 0..60 {
            pos.z += DT;
            anim.observe(pos, DT);
        }
        assert!(anim.blend > 0.99);
        let phase_before = anim.phase;
        let blend_before = anim.blend;
        // Teleport 40 m in one frame.
        pos.z += 40.0;
        anim.observe(pos, DT);
        assert!(
            (anim.phase - phase_before).abs() < 1e-6,
            "stride advanced on teleport"
        );
        assert!(anim.blend < blend_before, "blend did not ease out");
        assert!(anim.blend > 0.0, "blend snapped to rest");
        for _ in 0..120 {
            anim.observe(pos, DT);
        }
        assert_eq!(anim.blend, 0.0);
        assert!((anim.phase - phase_before).abs() < 1e-6);
    }
}
