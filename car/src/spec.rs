use bevy::prelude::{Component, Vec3};
use std::f32::consts::FRAC_PI_4;

/// Gap between the body's bottom edge and the ground when the car rests on its
/// wheels; also used to place the wheel mounts.
const RIDE_HEIGHT: f32 = 0.06;

#[derive(Debug, Clone)]
pub struct CarSize {
    pub hw: f32,
    pub hh: f32,
    pub hl: f32,
}

#[derive(Component, Debug, Clone)]
pub struct CarSpec {
    pub size: CarSize,
    pub wheel_radius: f32,
    pub wheel_width: f32,
    pub wheel_mount: [WheelMount; 4],

    pub wheel_max_torque: f32,
    pub wheel_max_angle: f32,
    pub max_speed: f32,
    /// 전/후 바퀴 토크 감쇠가 0이 되는 속도 불일치 한계(m/s).
    pub front_slip_limit: f32,
    pub rear_slip_limit: f32,
}

impl CarSpec {
    /// Builds a spec for custom body half-extents `(hw, hh, hl)` in metres,
    /// wheel radius/width, top speed and wheel torque. Wheel mounts use the
    /// same rule as `Default`: tucked inside the body sides and ends, with the
    /// wheel centre `RIDE_HEIGHT` above the body's bottom edge plus the wheel
    /// radius.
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
            wheel_max_torque,
            wheel_max_angle: FRAC_PI_4,
            front_slip_limit: 50.0,
            rear_slip_limit: 5.0,
            wheel_radius,
            wheel_width,
            wheel_mount: anchors.map(|a| WheelMount {
                anchor: a.0,
                front: a.1,
                left: a.2,
            }),
        }
    }

    /// Overrides the four wheel mounts with an explicit axle layout (local
    /// metres, forward +Z): left/right wheels at `±half_track`, the front axle
    /// at `front_z` and the rear axle at `rear_z`. The mount height keeps the
    /// same ride-height rule as `with_body`, so `ground_offset()` is unchanged.
    pub fn with_axles(mut self, half_track: f32, front_z: f32, rear_z: f32) -> Self {
        let y = -self.size.hh + self.wheel_radius - RIDE_HEIGHT;
        let anchors: [(Vec3, bool, bool); 4] = [
            (Vec3::new(half_track, y, front_z), true, false), // front right
            (Vec3::new(-half_track, y, front_z), true, true), // front left
            (Vec3::new(half_track, y, rear_z), false, false), // rear right
            (Vec3::new(-half_track, y, rear_z), false, true), // rear left
        ];
        self.wheel_mount = anchors.map(|a| WheelMount {
            anchor: a.0,
            front: a.1,
            left: a.2,
        });
        self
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
        // 일반 세단: 충돌 상자 반폭 0.95 m, 반높이 0.35 m, 반길이 2.45 m.
        // GLB 바퀴 규약과 맞추기 위해 바퀴 위치는 기본 여유 식 대신 고정 축 배치를 쓴다.
        let mut spec = Self::with_body(
            0.95,
            0.35,
            2.45,
            0.345,
            0.26,
            // `max_speed`는 esp_system의 토크 감쇠 곡선 인자다. 300 km/h 설정과
            // 750 N·m로 200 km/h대 실측 종단 속도와 8초대 가속을 함께 만족한다.
            300. * 1000. / 3600.,
            750.,
        );
        spec.wheel_max_angle = 39.0f32.to_radians();
        spec.front_slip_limit = 50.0;
        spec.rear_slip_limit = 5.0;
        spec.wheel_mount = [
            Vec3::new(0.8, -0.065, 1.49),
            Vec3::new(-0.8, -0.065, 1.49),
            Vec3::new(0.8, -0.065, -1.49),
            Vec3::new(-0.8, -0.065, -1.49),
        ]
        .map(|anchor| WheelMount {
            anchor,
            front: anchor.z > 0.,
            left: anchor.x < 0.,
        });
        spec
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
        assert_eq!(custom.wheel_max_torque, default.wheel_max_torque);
        assert_eq!(custom.front_slip_limit, default.front_slip_limit);
        assert_eq!(custom.rear_slip_limit, default.rear_slip_limit);
        assert_eq!(custom.ground_offset(), default.ground_offset());
    }

    /// GLB·물리 규약과 성능 설정값을 한 곳에서 잠근다.
    #[test]
    fn sedan_default_matches_convention_and_performance_targets() {
        let spec = CarSpec::default();
        assert_eq!(spec.size.hw, 0.95);
        assert_eq!(spec.size.hh, 0.35);
        assert_eq!(spec.size.hl, 2.45);
        assert_eq!(spec.wheel_radius, 0.345);
        assert_eq!(spec.wheel_width, 0.26);
        let mounts: Vec<(Vec3, bool, bool)> = spec
            .wheel_mount
            .iter()
            .map(|m| (m.anchor, m.front, m.left))
            .collect();
        assert_eq!(
            mounts,
            vec![
                (Vec3::new(0.8, -0.065, 1.49), true, false),
                (Vec3::new(-0.8, -0.065, 1.49), true, true),
                (Vec3::new(0.8, -0.065, -1.49), false, false),
                (Vec3::new(-0.8, -0.065, -1.49), false, true),
            ]
        );
        assert_eq!(spec.ground_offset(), 0.41);
        assert!(
            (spec.wheel_max_angle - 39.0f32.to_radians()).abs() < 1e-6,
            "최대 조향각은 39도"
        );
        // max_speed는 esp_system의 토크 감쇠 파라미터이고, 실제 종단 속도는
        // drive_tests의 세단 성능 회귀 시험이 잠근다.
    }

    #[test]
    fn with_axles_places_explicit_front_and_rear_mounts() {
        let base = CarSpec::with_body(0.9, 0.35, 2.3, 0.33, 0.22, 45., 1560.);
        let offset = base.ground_offset();
        let spec = base.with_axles(0.77, 1.40, -1.45);
        assert_eq!(spec.ground_offset(), offset);
        let anchors: Vec<(Vec3, bool, bool)> = spec
            .wheel_mount
            .iter()
            .map(|m| (m.anchor, m.front, m.left))
            .collect();
        let y = -0.35 + 0.33 - RIDE_HEIGHT;
        assert_eq!(anchors[0], (Vec3::new(0.77, y, 1.40), true, false));
        assert_eq!(anchors[1], (Vec3::new(-0.77, y, 1.40), true, true));
        assert_eq!(anchors[2], (Vec3::new(0.77, y, -1.45), false, false));
        assert_eq!(anchors[3], (Vec3::new(-0.77, y, -1.45), false, true));
    }

    #[test]
    fn larger_body_shifts_mounts_and_ground_offset() {
        let spec = CarSpec::with_body(1.25, 0.7724, 5.75, 0.5, 0.45, 25., 13200.);
        // Wheel bottom sits on the ground when the origin is ground_offset up.
        assert!((spec.ground_offset() - (0.7724 + RIDE_HEIGHT)).abs() < 1e-5);
        assert!(spec.wheel_mount[0].anchor.z > CarSpec::default().wheel_mount[0].anchor.z);
    }
}
