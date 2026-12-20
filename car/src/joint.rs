use bevy::prelude::{Quat, Vec3};
use bevy_rapier3d::{
    dynamics::TypedJoint,
    prelude::GenericJointBuilder,
    rapier::prelude::{JointAxesMask, JointAxis},
};

/// Suspension stiffness tuned for the default 1000 kg car.
pub(crate) const DEFAULT_SPRING_STIFFNESS: f32 = 1e6;
/// Suspension damping paired with `DEFAULT_SPRING_STIFFNESS`.
pub(crate) const DEFAULT_SPRING_DAMPING: f32 = 1e3;

pub fn build_joint(anchor: Vec3, is_left: bool) -> TypedJoint {
    build_joint_with_spring(
        anchor,
        is_left,
        DEFAULT_SPRING_STIFFNESS,
        DEFAULT_SPRING_DAMPING,
    )
}

/// Builds a wheel joint with explicit suspension spring stiffness and damping,
/// so heavy car bodies can scale both with mass and keep the default car's
/// static sag and landing response.
pub(crate) fn build_joint_with_spring(
    anchor: Vec3,
    is_left: bool,
    stiffness: f32,
    damping: f32,
) -> TypedJoint {
    let joint = GenericJointBuilder::new(
        JointAxesMask::ANG_Y | JointAxesMask::ANG_Z | JointAxesMask::LIN_X | JointAxesMask::LIN_Z,
    )
    .local_axis1(Vec3::X)
    .local_axis2(match is_left {
        true => -Vec3::Y,
        false => Vec3::Y,
    })
    .local_basis1(Quat::from_axis_angle(Vec3::Y, 0.)) // hackfix, prevents jumping on collider edges
    .local_anchor1(anchor)
    .local_anchor2(Vec3::ZERO)
    .set_motor(JointAxis::LinY, 0., 0., stiffness, damping)
    .build();
    TypedJoint::GenericJoint(joint)
}
