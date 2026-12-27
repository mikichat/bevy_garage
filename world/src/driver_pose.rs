// 운전석에 앉은 주인공의 관절 회전을 3차원 두 뼈 IK로 구하는 모듈
use bevy::prelude::*;

use crate::hero::HeroJoints;

/// Hip joint line on the seat cushion, in car space (left seat, forward +Z).
const HIP_CENTER: Vec3 = Vec3::new(0.370, 0.160, -0.210);
/// Backward recline of pelvis and torso. A negative X rotation leans back.
const TORSO_LEAN: f32 = -22.0_f32.to_radians();
/// Radius of the steering wheel rim centre line.
const RIM_RADIUS: f32 = 0.185;
/// Point the curled left hand closes around, relative to the wrist at rest
/// (fingers down, thumb forward). The right hand mirrors X.
const GRIP_IN_HAND: Vec3 = Vec3::new(-0.045, -0.085, 0.020);
/// Ankles: the left foot on the footrest, the right foot at the accelerator.
const ANKLE_L: Vec3 = Vec3::new(0.470, -0.090, 0.560);
const ANKLE_R: Vec3 = Vec3::new(0.270, -0.080, 0.590);
/// Toes point up along the pedals.
const FOOT_PITCH: f32 = -25.0_f32.to_radians();

/// Rest translations of the joints the seated pose needs. Rest rotations are identity.
#[derive(Clone, Copy, Debug)]
pub struct SeatedRig {
    pub pelvis: Vec3,
    pub spine: Vec3,
    /// Upper arm, lower arm and hand of the left side, then of the right side.
    pub arms: [[Vec3; 3]; 2],
    /// Upper leg, lower leg and foot of the left side, then of the right side.
    pub legs: [[Vec3; 3]; 2],
}

/// Local joint rotations of the seated driver, plus the scene root in car space.
#[derive(Clone, Copy, Debug)]
pub struct SeatedPose {
    pub root: Transform,
    pub pelvis: Quat,
    pub head: Quat,
    pub arms: [[Quat; 3]; 2],
    pub legs: [[Quat; 3]; 2],
}

/// Two-bone IK. Returns the world rotations of the upper and lower bone that bring
/// the end of the chain to `target` with the middle joint pushed towards `pole`.
/// A target out of reach leaves the limb almost straight; bones never stretch.
fn two_bone(parent: Quat, base: Vec3, bones: [Vec3; 2], target: Vec3, pole: Vec3) -> [Quat; 2] {
    let (a, b) = (bones[0].length(), bones[1].length());
    let to = target - base;
    let direction = to.normalize_or(Vec3::Z);
    let reach = to.length().clamp((a - b).abs() + 1e-3, a + b - 1e-3);
    let along = (a * a + reach * reach - b * b) / (2. * reach);
    let side = (pole - direction * pole.dot(direction)).normalize_or(Vec3::Y);
    let middle = direction * along + side * (a * a - along * along).max(0.).sqrt();
    let swing = |from: Quat, bone: Vec3, to: Vec3| {
        Quat::from_rotation_arc((from * bone).normalize(), to.normalize()) * from
    };
    let upper = swing(parent, bones[0], middle);
    let lower = swing(upper, bones[1], direction * reach - middle);
    [upper, lower]
}

/// Scene root that puts the hip joints of the reclined driver on the seat.
pub fn seated_root(rig: &SeatedRig) -> Transform {
    let hip =
        rig.pelvis + Quat::from_rotation_x(TORSO_LEAN) * (rig.legs[0][0] * Vec3::new(0., 1., 1.));
    Transform::from_translation(HIP_CENTER - hip)
}

/// Rim point the left (`side` = 0) or right hand holds, in car space. `steering` is the rest
/// transform of the wheel node and `turn` its rotation around the local Z axis.
pub fn rim_grip(steering: &Transform, turn: f32, side: usize) -> Vec3 {
    let x = if side == 0 { RIM_RADIUS } else { -RIM_RADIUS };
    steering.translation + steering.rotation * (Quat::from_rotation_z(turn) * Vec3::new(x, 0., 0.))
}

/// Seated pose with both hands on the rim at nine and three o'clock, turned by `turn`.
pub fn seated_pose(rig: &SeatedRig, steering: &Transform, turn: f32) -> SeatedPose {
    let root = seated_root(rig);
    let pelvis = Quat::from_rotation_x(TORSO_LEAN);
    let pelvis_at = root.translation + rig.pelvis;
    let spine_at = pelvis_at + pelvis * rig.spine;
    let wheel_turn = steering.rotation * Quat::from_rotation_z(turn) * steering.rotation.inverse();
    let mut pose = SeatedPose {
        root,
        pelvis,
        head: pelvis.inverse(),
        arms: [[Quat::IDENTITY; 3]; 2],
        legs: [[Quat::IDENTITY; 3]; 2],
    };
    for side in 0..2 {
        let out = if side == 0 { 1. } else { -1. };
        // Fingers forward and a little inwards around the rim, thumb up.
        let hand = wheel_turn
            * Quat::from_rotation_y(-25.0_f32.to_radians() * out)
            * Quat::from_rotation_x(-80.0_f32.to_radians());
        let wrist = rim_grip(steering, turn, side) - hand * (GRIP_IN_HAND * Vec3::new(out, 1., 1.));
        let [shoulder, elbow, wrist_rest] = rig.arms[side];
        let [upper, lower] = two_bone(
            pelvis,
            spine_at + pelvis * shoulder,
            [elbow, wrist_rest],
            wrist,
            Vec3::new(0.6 * out, -1., -0.2),
        );
        pose.arms[side] = [
            pelvis.inverse() * upper,
            upper.inverse() * lower,
            lower.inverse() * hand,
        ];

        let [hip, knee, ankle_rest] = rig.legs[side];
        let ankle = if side == 0 { ANKLE_L } else { ANKLE_R };
        let [upper, lower] = two_bone(
            pelvis,
            pelvis_at + pelvis * hip,
            [knee, ankle_rest],
            ankle,
            Vec3::new(0.3 * out, 1., 0.3),
        );
        let foot = Quat::from_rotation_x(FOOT_PITCH);
        pose.legs[side] = [
            pelvis.inverse() * upper,
            upper.inverse() * lower,
            lower.inverse() * foot,
        ];
    }
    pose
}

impl SeatedRig {
    /// Reads the rest layout from resolved joints. None when an arm, hand or foot is missing.
    pub(crate) fn from_joints(joints: &HeroJoints) -> Option<Self> {
        let rest = |joint: crate::hero::HeroJoint| joint.rest_translation;
        Some(Self {
            pelvis: rest(joints.pelvis),
            spine: rest(joints.spine?),
            arms: [
                [joints.upper_arm_l?, joints.lower_arm_l?, joints.hand_l?].map(rest),
                [joints.upper_arm_r?, joints.lower_arm_r?, joints.hand_r?].map(rest),
            ],
            legs: [
                [joints.upper_leg_l, joints.lower_leg_l, joints.foot_l?].map(rest),
                [joints.upper_leg_r, joints.lower_leg_r, joints.foot_r?].map(rest),
            ],
        })
    }
}

/// Writes the pose. Only rotations change, so every bone keeps its length.
pub(crate) fn write_seated_pose(
    joints: &HeroJoints,
    transforms: &mut Query<&mut Transform>,
    pose: &SeatedPose,
) {
    let arms = [
        [joints.upper_arm_l, joints.lower_arm_l, joints.hand_l],
        [joints.upper_arm_r, joints.lower_arm_r, joints.hand_r],
    ];
    let legs = [
        [
            Some(joints.upper_leg_l),
            Some(joints.lower_leg_l),
            joints.foot_l,
        ],
        [
            Some(joints.upper_leg_r),
            Some(joints.lower_leg_r),
            joints.foot_r,
        ],
    ];
    let limbs = arms
        .iter()
        .zip(&pose.arms)
        .chain(legs.iter().zip(&pose.legs));
    let limbs = limbs.flat_map(|(limb, rotations)| limb.iter().copied().zip(*rotations));
    let body = [(Some(joints.pelvis), pose.pelvis), (joints.head, pose.head)];
    for (joint, rotation) in body.into_iter().chain(limbs) {
        let Some(joint) = joint else { continue };
        if let Ok(mut transform) = transforms.get_mut(joint.entity) {
            transform.rotation = joint.rest_rotation * rotation;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rest layout of assets/hero/hero.glb.
    fn rig() -> SeatedRig {
        let mirror = |limb: [Vec3; 3]| limb.map(|v| v * Vec3::new(-1., 1., 1.));
        let arm = [
            Vec3::new(0.1955, 0.2972, 0.0381),
            Vec3::new(0.0316, -0.2573, -0.0078),
            Vec3::new(0.0134, -0.2590, 0.0314),
        ];
        let leg = [
            Vec3::new(0.1063, 0.4636, -0.0126),
            Vec3::new(-0.0061, -0.4486, 0.0341),
            Vec3::new(-0.0019, -0.4167, -0.0143),
        ];
        SeatedRig {
            pelvis: Vec3::new(0., 0.4887, -0.0882),
            spine: Vec3::new(0., 0.6206, -0.0250),
            arms: [arm, mirror(arm)],
            legs: [leg, mirror(leg)],
        }
    }

    fn steering() -> Transform {
        Transform::from_xyz(0.370, 0.420, 0.160)
            .with_rotation(Quat::from_rotation_x(22.0_f32.to_radians()))
    }

    /// Forward kinematics from the local rotations only: joint positions and the end rotation.
    fn chain(base: Vec3, parent: Quat, rest: [Vec3; 3], local: [Quat; 3]) -> ([Vec3; 3], Quat) {
        let mut rotation = parent;
        let mut at = base;
        let mut points = [Vec3::ZERO; 3];
        for i in 0..3 {
            at += rotation * rest[i];
            rotation *= local[i];
            points[i] = at;
        }
        (points, rotation)
    }

    #[test]
    fn both_hands_hold_the_rim_through_the_whole_turn() {
        let (rig, steering) = (rig(), steering());
        for turn in [-45.0_f32, -20., 0., 20., 45.].map(f32::to_radians) {
            let pose = seated_pose(&rig, &steering, turn);
            let spine = pose.root.translation + rig.pelvis + pose.pelvis * rig.spine;
            for side in 0..2 {
                let out = if side == 0 { 1. } else { -1. };
                let ([shoulder, elbow, wrist], hand) =
                    chain(spine, pose.pelvis, rig.arms[side], pose.arms[side]);
                let grip = wrist + hand * (GRIP_IN_HAND * Vec3::new(out, 1., 1.));
                let miss = grip.distance(rim_grip(&steering, turn, side));
                assert!(
                    miss < 0.01,
                    "side {side} turn {turn} misses the rim by {miss}"
                );
                let straight = shoulder.lerp(wrist, 0.5);
                assert!(
                    elbow.y < straight.y,
                    "side {side} turn {turn}: the elbow hangs down"
                );
            }
        }
    }

    #[test]
    fn the_head_stays_under_the_roof_lining_and_level() {
        let rig = rig();
        let pose = seated_pose(&rig, &steering(), 0.);
        let spine = pose.root.translation + rig.pelvis + pose.pelvis * rig.spine;
        let neck_and_head = Vec3::new(0., 0.4004, 0.0317) + Vec3::new(0., 0.0954, 0.0410);
        let head = spine + pose.pelvis * neck_and_head;
        // The hair ends 0.175 m above the head joint; the lining is at 0.98 m there.
        let top = head.y + 0.175;
        assert!((0.90..0.97).contains(&top), "top of the hair at {top}");
        assert!(((pose.pelvis * pose.head) * Vec3::Z).distance(Vec3::Z) < 1e-5);
    }

    #[test]
    fn the_feet_reach_the_pedals_with_the_knees_up() {
        let rig = rig();
        let pose = seated_pose(&rig, &steering(), 0.);
        let pelvis = pose.root.translation + rig.pelvis;
        for (side, target) in [ANKLE_L, ANKLE_R].into_iter().enumerate() {
            let ([hip, knee, ankle], _) =
                chain(pelvis, pose.pelvis, rig.legs[side], pose.legs[side]);
            assert!((hip.y - HIP_CENTER.y).abs() < 1e-4);
            assert!(
                ankle.distance(target) < 0.01,
                "side {side}: ankle at {ankle}"
            );
            assert!(
                knee.y > hip.lerp(ankle, 0.5).y,
                "side {side}: the knee bends up"
            );
        }
    }
}
