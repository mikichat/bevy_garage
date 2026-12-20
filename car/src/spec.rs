use bevy::prelude::{Component, Vec3};
use std::f32::consts::FRAC_PI_4;

/// Gap between the body's bottom edge and the ground when the car rests on its
/// wheels; also used to place the wheel mounts.
const RIDE_HEIGHT: f32 = 0.06;
/// Default steering authority (270 km/h) paired with the default 300 km/h top speed.
const DEFAULT_MAX_STEERING_SPEED: f32 = 270. * 1000. / 3600.;

#[derive(Debug, Clone)]
pub struct CarSize {
    pub hw: f32,
    pub hh: f32,
    pub hl: f32,
}

#[derive(Component, Debug)]
pub struct CarSpec {
    pub size: CarSize,
    pub wheel_radius: f32,
    pub wheel_width: f32,
    pub wheel_mount: [WheelMount; 4],

    pub wheel_max_torque: f32,
    pub wheel_max_angle: f32,
    pub max_speed: f32,
    pub max_steering_speed: f32,
}

impl CarSpec {
    /// Builds a spec for custom body half-extents `(hw, hh, hl)` in metres,
    /// wheel radius/width, top speed and wheel torque. Wheel mounts use the
    /// same rule as `Default`: tucked inside the body sides and ends, with the
    /// wheel centre `RIDE_HEIGHT` above the body's bottom edge plus the wheel
    /// radius. Steering authority scales with `max_speed` the same way the
    /// default 300 km/h top speed pairs with 270 km/h steering.
    pub fn with_body(
        hw: f32,
        hh: f32,
        hl: f32,
        wheel_radius: f32,
        wheel_width: f32,
        max_speed: f32,
        wheel_max_torque: f32,
    ) -> Self {
        let size = CarSize { hw, hh, hl };
        let shift = Vec3::new(
            size.hw - wheel_width / 2. - 0.1,
            -size.hh + wheel_radius - RIDE_HEIGHT,
            size.hl - wheel_radius - 0.5,
        );
        let anchors: [(Vec3, bool, bool); 4] = [
            (Vec3::new(shift.x, shift.y, shift.z), true, false), // front right
            (Vec3::new(-shift.x, shift.y, shift.z), true, true), // front left
            (Vec3::new(shift.x, shift.y, -shift.z), false, false), // rear right
            (Vec3::new(-shift.x, shift.y, -shift.z), false, true), // rear left
        ];

        Self {
            size,
            max_speed,
            max_steering_speed: DEFAULT_MAX_STEERING_SPEED * (max_speed / (300. * 1000. / 3600.)),
            wheel_max_torque,
            wheel_max_angle: FRAC_PI_4,
            wheel_radius,
            wheel_width,
            wheel_mount: anchors.map(|a| WheelMount {
                anchor: a.0,
                front: a.1,
                left: a.2,
            }),
        }
    }

    /// Height of the body origin above the ground when the car rests on its
    /// wheels: the wheel centre sits `mount.anchor.y` below the origin and the
    /// wheel radius reaches down to the ground.
    pub fn ground_offset(&self) -> f32 {
        self.wheel_radius - self.wheel_mount[0].anchor.y
    }
}

impl Default for CarSpec {
    fn default() -> Self {
        let ride_height = RIDE_HEIGHT;
        let wheel_radius: f32 = 0.35;
        let wheel_width: f32 = 0.34;

        let size = CarSize {
            hw: 1.,
            hh: 0.35,
            hl: 2.2,
        };

        let shift = Vec3::new(
            size.hw - wheel_width / 2. - 0.1,
            -size.hh + wheel_radius - ride_height,
            size.hl - wheel_radius - 0.5,
        );

        let anchors: [(Vec3, bool, bool); 4] = [
            (Vec3::new(shift.x, shift.y, shift.z), true, false), // front right
            (Vec3::new(-shift.x, shift.y, shift.z), true, true), // front left
            (Vec3::new(shift.x, shift.y, -shift.z), false, false), // rear right
            (Vec3::new(-shift.x, shift.y, -shift.z), false, true), // rear left
        ];

        Self {
            size,
            max_speed: 300. * 1000. / 3600.,
            max_steering_speed: 270. * 1000. / 3600.,
            wheel_max_torque: 1200.,
            wheel_max_angle: FRAC_PI_4,
            wheel_radius,
            wheel_width,
            wheel_mount: anchors.map(|a| WheelMount {
                anchor: a.0,
                front: a.1,
                left: a.2,
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WheelMount {
    pub anchor: Vec3,
    pub front: bool,
    pub left: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_body_matches_default_for_default_dimensions() {
        let default = CarSpec::default();
        let custom = CarSpec::with_body(
            default.size.hw,
            default.size.hh,
            default.size.hl,
            default.wheel_radius,
            default.wheel_width,
            default.max_speed,
            default.wheel_max_torque,
        );
        assert_eq!(custom.size.hw, default.size.hw);
        assert_eq!(custom.size.hh, default.size.hh);
        assert_eq!(custom.size.hl, default.size.hl);
        assert_eq!(custom.wheel_radius, default.wheel_radius);
        assert_eq!(custom.wheel_width, default.wheel_width);
        assert_eq!(custom.max_speed, default.max_speed);
        assert_eq!(custom.max_steering_speed, default.max_steering_speed);
        assert_eq!(custom.wheel_max_torque, default.wheel_max_torque);
        assert_eq!(custom.wheel_max_angle, default.wheel_max_angle);
        for (a, b) in custom.wheel_mount.iter().zip(default.wheel_mount.iter()) {
            assert_eq!(a.anchor, b.anchor);
            assert_eq!(a.front, b.front);
            assert_eq!(a.left, b.left);
        }
        assert_eq!(custom.ground_offset(), default.ground_offset());
    }

    #[test]
    fn larger_body_shifts_mounts_and_ground_offset() {
        let spec = CarSpec::with_body(1.25, 0.7724, 5.75, 0.5, 0.45, 25., 13200.);
        // Wheel bottom sits on the ground when the origin is ground_offset up.
        assert!((spec.ground_offset() - (0.7724 + RIDE_HEIGHT)).abs() < 1e-5);
        assert!(spec.wheel_mount[0].anchor.z > CarSpec::default().wheel_mount[0].anchor.z);
    }
}
