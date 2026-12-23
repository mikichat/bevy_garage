// 입력 없이 거의 멈춘 차를 감쇠로 세운 뒤 차체를 고정해 붙잡고, 입력이나 충돌이 생기면 바로 푸는 정지 유지 로직
use crate::Car;
use bevy_rapier3d::prelude::Damping;

/// 정지 유지를 걸 수 있는 수평 속도 상한(m/s). 이 값 이상이면 유지가 걸리지 않고, 걸린 상태에서도 바로 풀린다.
pub(crate) const HOLD_SPEED: f32 = 0.5;
/// 가스·브레이크·조향이 모두 0이고 `HOLD_SPEED` 아래인 상태가 이 시간(s) 이어져야 붙잡는다.
pub(crate) const HOLD_AFTER_SECS: f32 = 1.0;
/// 붙잡힌 뒤 감쇠를 0에서 최대까지 올리는 시간(s). 저속에서 갑자기 서는 느낌을 줄인다.
pub(crate) const HOLD_RAMP_SECS: f32 = 0.5;
/// 붙잡혔을 때 차체와 바퀴에 더하는 선형·각 감쇠(1/s). 서스펜션 떨림을 몇 십 ms 안에 죽인다.
pub(crate) const HOLD_DAMPING: f32 = 20.0;
/// 차체를 고정하려면 3D 속도가 이 값(m/s) 아래여야 한다. 속도계가 0.0으로 보이는 기준과 같다.
pub(crate) const FREEZE_SPEED: f32 = 0.02;
/// 차 둘레에서 이 거리(m) 안으로 빠르게 다가오는 동적 물체를 접촉 전에 감지해 정지 유지를 푼다.
/// 접촉 뒤에 풀면 고정된 차체가 충격을 흡수해 버리므로 미리 풀어야 차가 밀린다.
pub(crate) const HOLD_LOOKAHEAD: f32 = 0.5;

/// 한 프레임 뒤 정지 유지 상태를 정한다.
/// 가스·브레이크·조향 중 하나라도 있거나, 수평 속도가 `HOLD_SPEED` 이상이거나, 충돌(`hit`)이 있으면 즉시 푼다.
pub(crate) fn advance_hold(car: &mut Car, planar_speed: f32, hit: bool, dt: f32) {
    let pedals_up = car.gas == 0. && car.brake == 0. && car.steering == 0.;
    if !pedals_up || hit || planar_speed >= HOLD_SPEED {
        car.idle_secs = 0.;
        car.holding = false;
        return;
    }
    car.idle_secs += dt;
    car.holding = car.idle_secs >= HOLD_AFTER_SECS;
}

/// 현재 상태에서 차체나 바퀴에 줄 감쇠. 유지가 없으면 `base`를 그대로 돌려준다.
pub(crate) fn hold_damping(car: &Car, base: Damping) -> Damping {
    if !car.holding {
        return base;
    }
    let ramp = ((car.idle_secs - HOLD_AFTER_SECS) / HOLD_RAMP_SECS).clamp(0., 1.);
    let extra = HOLD_DAMPING * ramp;
    Damping {
        linear_damping: base.linear_damping + extra,
        angular_damping: base.angular_damping + extra,
    }
}

/// 차체를 고정해도 되는 시점인지. 유지 시작 뒤 램프가 끝났고, 3D 속도가 `FREEZE_SPEED` 아래로 가라앉은 뒤다.
/// 떨림 중에 고정하면 서스펜션이 눌린 채로 굳어, 풀 때 출발이 달라진다. 그래서 정지 높이에서만 고정한다.
pub(crate) fn should_freeze(car: &Car, speed_3d: f32) -> bool {
    car.holding && car.idle_secs >= HOLD_AFTER_SECS + HOLD_RAMP_SECS && speed_3d < FREEZE_SPEED
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car::{BODY_DAMPING, WHEEL_DAMPING};

    const FRAME: f32 = 1.0 / 60.0;

    fn run_frames(car: &mut Car, planar_speed: f32, frames: usize) {
        for _ in 0..frames {
            advance_hold(car, planar_speed, false, FRAME);
        }
    }

    #[test]
    fn still_car_is_held_only_after_one_second() {
        let mut car = Car::default();
        run_frames(&mut car, 0.1, 59);
        assert!(!car.holding, "1 s 전에 붙잡혔다");
        run_frames(&mut car, 0.1, 2);
        assert!(car.holding, "1 s 뒤에도 붙잡히지 않았다");
    }

    #[test]
    fn speed_at_or_above_limit_never_holds() {
        let mut car = Car::default();
        run_frames(&mut car, HOLD_SPEED, 300);
        assert!(!car.holding);
        assert_eq!(car.idle_secs, 0.);
    }

    #[test]
    fn rolling_car_is_not_held_even_when_it_slows_below_limit() {
        let mut car = Car::default();
        run_frames(&mut car, 0.6, 120);
        assert!(!car.holding);
        run_frames(&mut car, 0.4, 59);
        assert!(!car.holding, "속도가 0.5 아래로 내려간 직후 바로 붙잡혔다");
    }

    #[test]
    fn any_pedal_or_steering_releases_at_once() {
        for input in [
            Car {
                gas: 0.1,
                ..Car::default()
            },
            Car {
                brake: 0.1,
                ..Car::default()
            },
            Car {
                steering: -0.3,
                ..Car::default()
            },
        ] {
            let mut car = Car {
                holding: true,
                idle_secs: 3.0,
                ..input
            };
            advance_hold(&mut car, 0.0, false, FRAME);
            assert!(!car.holding && car.idle_secs == 0., "{input:?}");
        }
    }

    #[test]
    fn collision_releases_at_once() {
        let mut car = Car {
            holding: true,
            idle_secs: 3.0,
            ..Car::default()
        };
        advance_hold(&mut car, 0.0, true, FRAME);
        assert!(!car.holding);
        assert_eq!(car.idle_secs, 0.);
    }

    #[test]
    fn freeze_waits_for_ramp_and_calm_body() {
        let mut car = Car::default();
        run_frames(&mut car, 0.0, 90);
        assert!(
            car.holding && !should_freeze(&car, 0.0),
            "램프 중에 고정됐다"
        );
        run_frames(&mut car, 0.0, 30);
        assert!(!should_freeze(&car, 0.1), "떨리는 중에 고정됐다");
        assert!(
            should_freeze(&car, 0.0),
            "램프가 끝나고 가라앉았는데 고정되지 않았다"
        );
    }

    #[test]
    fn damping_is_base_until_held_then_ramps_up() {
        let mut car = Car::default();
        assert_eq!(hold_damping(&car, BODY_DAMPING).linear_damping, 0.05);
        run_frames(&mut car, 0.0, 60);
        let just_held = hold_damping(&car, BODY_DAMPING);
        assert!(
            just_held.linear_damping < 0.1,
            "{}",
            just_held.linear_damping
        );
        run_frames(&mut car, 0.0, 60);
        let full = hold_damping(&car, WHEEL_DAMPING);
        assert!((full.linear_damping - (0.05 + HOLD_DAMPING)).abs() < 1e-3);
        assert!((full.angular_damping - (0.05 + HOLD_DAMPING)).abs() < 1e-3);
    }
}
