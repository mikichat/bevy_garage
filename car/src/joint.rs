use bevy::prelude::{Quat, Vec3};
use bevy_rapier3d::{
    dynamics::TypedJoint,
    prelude::GenericJointBuilder,
    rapier::prelude::{JointAxesMask, JointAxis, MotorModel},
};

/// Suspension stiffness for the wheel joints. Rapier's motor model is
/// `AccelerationBased`, so stiffness and damping are acceleration coefficients
/// independent of body mass: the same values give light cars and heavy buses
/// the same response. Do not multiply these by body mass.
pub(crate) const SPRING_STIFFNESS: f32 = 1e6;
/// Suspension damping paired with `SPRING_STIFFNESS`.
pub(crate) const SPRING_DAMPING: f32 = 1e3;

pub fn build_joint(anchor: Vec3, is_left: bool) -> TypedJoint {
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
    .set_motor(JointAxis::LinY, 0., 0., SPRING_STIFFNESS, SPRING_DAMPING)
    .motor_model(JointAxis::LinY, MotorModel::AccelerationBased)
    .build();
    TypedJoint::GenericJoint(joint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_joint_uses_acceleration_based_default_spring() {
        let TypedJoint::GenericJoint(joint) = build_joint(Vec3::new(0.5, -0.1, 1.2), false) else {
            panic!("expected a generic wheel joint");
        };
        let motor = &joint.raw.motors[JointAxis::LinY as usize];
        assert_eq!(
            joint.motor_model(JointAxis::LinY),
            Some(MotorModel::AccelerationBased)
        );
        assert_eq!(motor.stiffness, SPRING_STIFFNESS);
        assert_eq!(motor.damping, SPRING_DAMPING);
    }
}
