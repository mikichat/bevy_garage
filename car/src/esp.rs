use bevy::{color::palettes::css, prelude::*};
use bevy_rapier3d::prelude::*;
use std::f32::consts::PI;

use crate::car::{BODY_DAMPING, WHEEL_DAMPING};
use crate::hold::{advance_hold, hold_damping, should_freeze, HOLD_LOOKAHEAD, HOLD_SPEED};
use crate::{Car, CarSpec, CarWheels, Wheel};
use bevy_rapier3d::plugin::{RapierContext, ReadRapierContext};

use crate::drive_harness::DriveExperiment;

/// 공기저항·하향력과 구름 저항을 차체 힘으로 쓴다. 이 시스템이 `force.force`를 매 프레임 대입하므로 구름 저항도 여기서 더한다.
pub fn aero_system(
    mut car_query: Query<
        (
            &Velocity,
            &Transform,
            &mut ExternalForce,
            &ReadMassProperties,
            &Car,
        ),
        With<Car>,
    >,
) {
    for (velocity, transform, mut force, mass, car) in car_query.iter_mut() {
        let car_vector = transform.rotation.mul_vec3(Vec3::Z);
        let car_vector_norm = car_vector.normalize();
        let car_mps = velocity.linear.length();
        let f_drag = 1. / 2. * 1.2 * car_mps.powi(2) * 0.2 * 1.5;
        let f_down = car_mps.powi(2) * 2.;
        // println!("drag:{f_drag:.1} down:{f_down:.1}");
        force.force = -Vec3::Y * f_down - car_vector_norm * f_drag
            + coasting_rolling_force(car, velocity.linear, mass.get().mass);
    }
}

/// 타이어 구름 저항 계수(포장 도로 승용차 대략 0.010~0.020). 차 무게에 이 비율의 힘이 속도 반대 방향으로 걸린다.
const ROLLING_RESISTANCE_COEFF: f32 = 0.015;
const GRAVITY: f32 = 9.81;
/// 이 속도(m/s) 아래에서는 구름 저항이 선형으로 줄어 부호가 떨리지 않는다.
const ROLLING_SPEED_EPS: f32 = 0.005;

/// 구름 저항을 걸지 정한다. 가스나 브레이크를 밟는 동안에는 0이고, 둘 다 0일 때(관성 주행과 정지)만 건다.
pub(crate) fn coasting_rolling_force(car: &Car, linear: Vec3, mass: f32) -> Vec3 {
    if car.gas != 0. || car.brake != 0. {
        return Vec3::ZERO;
    }
    rolling_resistance_force(linear, mass)
}

/// 구름 저항 힘(N). 차 무게 × Crr을 수평 속도 반대 방향으로 건다.
/// `v / sqrt(|v|² + ε²)`로 부드럽게 해서 정지 근처에서 힘이 떨리지 않게 한다.
pub(crate) fn rolling_resistance_force(linear: Vec3, mass: f32) -> Vec3 {
    let planar = Vec3::new(linear.x, 0., linear.z);
    let magnitude = ROLLING_RESISTANCE_COEFF * mass * GRAVITY;
    let smooth = (planar.length_squared() + ROLLING_SPEED_EPS * ROLLING_SPEED_EPS).sqrt();
    -planar * (magnitude / smooth)
}

// Quat::from_axis_angle(-Vec3::Y, PI / 2.) = Quat(-0.0, -0.70710677, -0.0, 0.70710677);
const WHEEL_RAY_END_QUAT: Quat = Quat::from_xyzw(-0.0, -0.70710677, -0.0, 0.70710677);
const WHEEL_RAY_SHIFT: Vec3 = Vec3 {
    x: 0.,
    y: 0.5,
    z: 0.,
};

/// 차 둘레 `HOLD_LOOKAHEAD`(m) 안에 `HOLD_SPEED`보다 빠르게 움직이는 다른 동적 물체가 있는지.
/// 이 차의 차체와 바퀴는 `parts`로 빼고, 땅·벽 같은 고정 물체와 정차한 차는 무시한다.
fn moving_body_near(
    ctx: &RapierContext,
    parts: &[Entity],
    transform: &Transform,
    spec: &CarSpec,
    bodies: &Query<(&RigidBody, &Velocity)>,
) -> bool {
    let m = HOLD_LOOKAHEAD;
    let shape = Collider::cuboid(spec.size.hw + m, spec.size.hh + m, spec.size.hl + m);
    let moving = |e: Entity, _: &bevy_rapier3d::rapier::prelude::Collider| {
        !parts.contains(&e)
            && bodies.get(e).is_ok_and(|(rb, v)| {
                matches!(rb, RigidBody::Dynamic) && v.linear.length() > HOLD_SPEED
            })
    };
    let mut found = false;
    ctx.intersect_shape(
        transform.translation,
        transform.rotation,
        &shape,
        QueryFilter::default().predicate(&moving),
        |_, _| {
            found = true;
            false
        },
    );
    found
}

/// 차체 쿼리: 차 한 대의 입력·상태와 차체 감쇠.
type CarBodyQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut Car,
        &'static CarSpec,
        &'static CarWheels,
        &'static Velocity,
        &'static Transform,
        &'static mut Damping,
    ),
    Without<Wheel>,
>;

/// 바퀴 쿼리: 바퀴별 힘·토크, 조향 관절, 바퀴 감쇠.
type WheelQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Wheel,
        &'static mut ExternalForce,
        &'static Transform,
        &'static Velocity,
        &'static mut ImpulseJoint,
        &'static mut Damping,
    ),
    Without<Car>,
>;

/// 조향 감도가 절반이 되는 기준 속도(m/s).
const STEERING_GAIN_SPEED: f32 = 10.0;

/// 속도(m/s)에 따른 조향 감도. 정지에서 1, 10 m/s에서 0.5이고 속도가 커질수록 계속 줄어든다.
/// 고속에서는 `speed² * steering_gain(speed)`가 100에 가까워져, 끝까지 조향했을 때의 횡가속 요구가 더 커지지 않는다.
pub fn steering_gain(speed: f32) -> f32 {
    1. / (1. + (speed / STEERING_GAIN_SPEED).powi(2))
}

#[allow(clippy::too_many_arguments)]
pub fn esp_system(
    time: Res<Time>,
    mut car_query: CarBodyQuery,
    mut wheels_query: WheelQuery,
    mut collisions: MessageReader<CollisionEvent>,
    rigid_bodies: Query<(&RigidBody, &Velocity)>,
    rapier: ReadRapierContext,
    mut commands: Commands,
    experiment: Option<Res<DriveExperiment>>,
    #[cfg(feature = "graphics")] car_res: Option<Res<crate::CarRes>>,
    #[cfg(feature = "graphics")] mut gizmos: Option<Gizmos>,
) {
    let d_seconds = time.delta_secs();
    let experiment = experiment.map(|experiment| *experiment);
    let started: Vec<(Entity, Entity)> = collisions
        .read()
        .filter_map(|event| match *event {
            CollisionEvent::Started(a, b, _) => Some((a, b)),
            CollisionEvent::Stopped(..) => None,
        })
        .collect();
    let is_dynamic = |e: Entity| {
        rigid_bodies
            .get(e)
            .is_ok_and(|(rb, _)| matches!(rb, RigidBody::Dynamic))
    };
    let ctx = rapier.single().ok();
    for (entity, mut car, spec, car_wheels, velocity, transform, mut body_damping) in
        car_query.iter_mut()
    {
        // 이 차의 차체와 네 바퀴. 이 차 부품끼리의 접촉은 충돌로 치지 않는다.
        let wheels = car_wheels.entities;
        let parts = [entity, wheels[0], wheels[1], wheels[2], wheels[3]];
        // 다른 움직이는 물체와 새로 닿았는지. 땅·벽(고정 물체)과 닿은 것은 충돌로 치지 않는다.
        let hit = started.iter().any(|&(a, b)| {
            (parts.contains(&a) && !parts.contains(&b) && is_dynamic(b))
                || (parts.contains(&b) && !parts.contains(&a) && is_dynamic(a))
        });
        let planar_speed = Vec2::new(velocity.linear.x, velocity.linear.z).length();
        // 정지 유지 후보인 차에만 둘레 검사를 한다. 빠르게 다가오는 물체는 접촉 전에 감지한다.
        let approaching = planar_speed < HOLD_SPEED
            && ctx
                .as_ref()
                .is_some_and(|ctx| moving_body_near(ctx, &parts, transform, spec, &rigid_bodies));
        advance_hold(&mut car, planar_speed, hit || approaching, d_seconds);
        *body_damping = hold_damping(&car, BODY_DAMPING);
        // 감쇠로 멈춘 뒤에는 차체를 고정해 떨림이 다시 올라오지 않게 하고, 풀면 동적 물체로 되돌린다.
        let fixed = matches!(rigid_bodies.get(entity), Ok((RigidBody::Fixed, _)));
        let speed_3d = velocity.linear.length();
        match (should_freeze(&car, speed_3d), fixed) {
            (true, false) => {
                commands
                    .entity(entity)
                    .insert((RigidBody::Fixed, Velocity::zero()));
            }
            (false, true) => {
                commands.entity(entity).insert(RigidBody::Dynamic);
            }
            _ => {}
        }

        let car_vector = transform.rotation.mul_vec3(Vec3::Z);
        let car_vector_norm = car_vector.normalize();
        let delta = velocity.linear.normalize() - car_vector_norm;
        let car_angle_slip_rad = Vec3::new(delta.x, 0., delta.z).length();
        let moving_forward: bool = car_angle_slip_rad < PI / 2.;
        let braking = match moving_forward {
            true => car.brake > 0.,
            false => car.gas > 0.,
        };
        let linvel = velocity.linear.length();
        let torque_speed_x: f32 = match braking {
            true => 2.,
            _ => match linvel / spec.max_speed {
                x if x >= 1. => 0.,
                x => 0.7 + 0.3 * (1. - x),
            },
        };
        let pedal = if moving_forward {
            if braking {
                -car.brake
            } else {
                car.gas
            }
        } else {
            if braking {
                car.gas
            } else {
                -car.brake
            }
        };
        let dir = pedal.signum();
        let is_same_dir = car.prev_dir == dir;
        let car_torque = pedal.abs() * spec.wheel_max_torque;
        let prev_torque = if is_same_dir { car.prev_torque } else { 0. };
        let prev_steering = car.prev_steering;
        let (steering, mut torque) = (
            prev_steering + (car.steering - prev_steering) * d_seconds * 5.,
            prev_torque + (car_torque - prev_torque) * d_seconds * 10.,
        );
        car.prev_steering = steering;
        car.prev_torque = torque;
        car.prev_dir = dir;

        torque *= dir;

        let angle: f32 = spec.wheel_max_angle * steering * steering_gain(linvel);
        let quat = -Quat::from_axis_angle(Vec3::Y, -angle);
        let torque_vec = Vec3::new(0., torque, 0.);
        let steering_torque_vec = quat.mul_vec3(torque_vec);

        for wheel_entity in car_wheels.entities.iter() {
            let (wheel, mut f, transform, v, mut j, mut damping) =
                wheels_query.get_mut(*wheel_entity).unwrap();
            *damping = hold_damping(&car, WHEEL_DAMPING);
            let radius_vel = v.angular * wheel.radius;
            let velocity_slip = (radius_vel[0] - v.linear[2], radius_vel[2] + v.linear[0]);
            let slip_sq = (velocity_slip.0.powi(2) + velocity_slip.1.powi(2)).sqrt();
            if wheel.front {
                let max_slip =
                    experiment.as_ref().map_or(50., |experiment| experiment.front_slip);
                let slip_sq_x: f32 = match slip_sq / max_slip {
                    x if x >= 1. => 0.,
                    x => 1. - x,
                };
                let total_torque = steering_torque_vec * slip_sq_x * torque_speed_x;
                let wheel_torque = if wheel.left {
                    -total_torque
                } else {
                    total_torque
                };
                f.torque = transform.rotation.mul_vec3(wheel_torque);

                #[cfg(feature = "graphics")]
                if car_res.as_ref().is_some_and(|r| r.show_rays) {
                    let start = transform.translation + WHEEL_RAY_SHIFT;
                    let end = start + WHEEL_RAY_END_QUAT.mul_vec3(f.torque) / 200.;
                    if let Some(g) = gizmos.as_mut() {
                        g.line(start, end, css::VIOLET);
                    }
                }

                j.data.as_mut().set_local_basis1(quat);
            } else {
                let max_slip = experiment.as_ref().map_or(5., |experiment| experiment.rear_slip);
                let slip_sq_x: f32 = match slip_sq / max_slip {
                    x if x >= 1. => 0.,
                    x => 1. - x,
                };
                let total_torque = torque_vec * slip_sq_x * torque_speed_x;
                let wheel_torque = if wheel.left {
                    -total_torque
                } else {
                    total_torque
                };
                f.torque = transform.rotation.mul_vec3(wheel_torque);

                #[cfg(feature = "graphics")]
                if car_res.as_ref().is_some_and(|r| r.show_rays) {
                    let start = transform.translation + WHEEL_RAY_SHIFT;
                    let end = start + WHEEL_RAY_END_QUAT.mul_vec3(f.torque) / 200.;
                    if let Some(g) = gizmos.as_mut() {
                        g.line(start, end, Color::BLACK);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_gain_is_one_at_rest_and_half_at_ten_mps() {
        assert_eq!(steering_gain(0.), 1.);
        assert!((steering_gain(10.) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn steering_gain_decreases_continuously_over_0_to_90_mps() {
        for v in 0..90 {
            let low = steering_gain(v as f32);
            let high = steering_gain((v + 1) as f32);
            assert!(
                high < low,
                "gain({}) {} >= gain({}) {}",
                v + 1,
                high,
                v,
                low
            );
        }
    }

    #[test]
    fn race_car_max_angle_at_100_kmh_is_at_most_6_degrees() {
        let speed = 100. * 1000. / 3600.;
        let angle = CarSpec::default().wheel_max_angle * steering_gain(speed);
        let degrees = angle.to_degrees();
        assert!(degrees <= 6., "100 km/h max steering angle {degrees}° > 6°");
    }

    #[test]
    fn speed_squared_times_gain_does_not_exceed_100() {
        for half_mps in 0..=600 {
            let v = half_mps as f32 * 0.5;
            let demand = v * v * steering_gain(v);
            assert!(
                demand <= 100.,
                "v {v} m/s: v² * gain = {demand} > 100"
            );
        }
    }
}
