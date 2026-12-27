// 서버 NPC 방송의 순수 함수: 자세 변환·양자화·거리 필터·메시지 분할과 틱 계획
use std::time::Duration;

use bevy::math::{Quat, Vec3};
use bevy_garage_car::CarSpec;
use bevy_garage_net::{
    encode, Body, NpcCarState, NpcId, NpcPedState, ParkedCarState, PlayerState, ServerMessage,
    RACE_CAR_KIND, TICK_HZ, VEHICLE_KINDS, NPC_MESSAGE_MAX_BYTES,
};
use bevy_garage_world::{
    NpcCarPose, NpcPedPose, NpcSimBody, NpcSimParkedCar, NpcSimPlayer, VehicleKind, CHUNK_SIZE,
    ENTER_RANGE,
};

/// NPC를 보내는 수평 반경(m). 청크 하나(240 m)와 같게 잡는다.
///
/// 클라이언트는 LOAD_RADIUS 2로 5x5 청크(약 ±600 m)를 불러오지만, 카메라 시야에
/// 실제로 들어오는 NPC는 가까운 몇백 m 안이다. 반경 240 m면 면적으로 약 3.1청크에
/// 해당해 보행자 약 38명(청크당 12명)과 차 약 8대가 잡힌다. 보행자 1명 약 14 B,
/// 차 1대 약 13 B이므로 한 번에 약 650 B(메시지 1개)이고 15 Hz로 약 10 KB/s다.
/// 같은 영역에 NPC가 몰려 최대 활성 NPC(차 60·보행자 300)가 모두 들어와도
/// 약 5 KB x 15 Hz = 75 KB/s이고 메시지는 1100 B 이하로 나뉘므로, 채널 메모리
/// 256 KiB와 30 Hz Snapshot 대역폭을 압박하지 않는다.
pub const NPC_VIEW_RADIUS_M: f32 = CHUNK_SIZE;

/// 탈취 요청 시 플레이어의 서버 최신 상태와 차 사이에 허용하는 이동 여유(m).
/// 클라이언트의 도보 선택은 차체 사각형에 ENTER_RANGE까지이고, 도보 최고 속도
/// 8 m/s로 30 Hz 상태 간격의 두 배(약 0.07초)를 덮는다.
pub const HIJACK_MOVE_MARGIN_M: f32 = 2.0;

/// 한 서버 틱에서 NPC 시뮬레이션에 넣는 최대 세부 스텝 수(30 Hz 기준 2초).
/// 긴 멈춤이 들어와도 최근 2초만 잘게 나눠 따라잡고, 신호 시각은 현재
/// 서버 world_time에 맞춘다.
pub const MAX_NPC_STEPS_PER_TICK: usize = 60;

/// 한 틱의 dt를 NPC 시뮬레이션용 세부 스텝으로 나눈다. 반환값은 (스텝 수, 스텝 dt).
/// 합계는 dt를 min(dt, 2초)로 제한한 값과 같고, 각 스텝은 1/TICK_HZ 이하다.
pub fn step_plan(dt: Duration) -> (usize, f32) {
    let max_step = 1.0 / f64::from(TICK_HZ);
    let max_span = max_step * MAX_NPC_STEPS_PER_TICK as f64;
    let span = dt.as_secs_f64().min(max_span);
    let steps = ((span / max_step).ceil() as usize).clamp(1, MAX_NPC_STEPS_PER_TICK);
    (steps, (span / steps as f64) as f32)
}

/// 미터를 센티미터 i32로. NaN은 0, 범위 초과와 무한대는 i32 경계로 포화한다.
pub fn quantize_cm(meters: f32) -> i32 {
    if meters.is_nan() {
        return 0;
    }
    let cm = (f64::from(meters) * 100.0).round();
    cm.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// 라디안 회전(yaw)을 1/65536 바퀴 u16으로. 0은 +Z, 값은 주기 TAU로 감싼다.
/// NaN과 무한대는 0.
pub fn quantize_yaw(radians: f32) -> u16 {
    if !radians.is_finite() {
        return 0;
    }
    let turns = f64::from(radians) / std::f64::consts::TAU;
    let scaled = (turns.rem_euclid(1.0) * 65536.0).round() as u32;
    (scaled & 0xFFFF) as u16
}

/// 속도 m/s를 센티미터 u16으로. 음수와 NaN은 0, 범위 초과는 u16::MAX로 포화한다.
pub fn quantize_speed_cm(speed: f32) -> u16 {
    if speed.is_nan() || speed <= 0.0 {
        return 0;
    }
    let cm = (f64::from(speed) * 100.0).round();
    cm.clamp(0.0, f64::from(u16::MAX)) as u16
}

/// -1..=1 비율을 -127..=127 i8로. 범위 밖은 끝값으로 자르고 NaN은 0.
pub fn quantize_unit_i8(value: f32) -> i8 {
    if value.is_nan() {
        return 0;
    }
    let clamped = f64::from(value).clamp(-1.0, 1.0);
    (clamped * 127.0).round() as i8
}

/// 차종을 VehicleKind::ALL 순서의 인덱스로.
pub fn kind_index(kind: VehicleKind) -> u8 {
    VehicleKind::ALL
        .iter()
        .position(|candidate| *candidate == kind)
        .unwrap_or(0) as u8
}

/// VehicleKind::ALL 인덱스를 차종으로. 범위 밖은 Sedan.
pub fn kind_from_index(index: u8) -> VehicleKind {
    VehicleKind::ALL
        .get(index as usize)
        .copied()
        .unwrap_or(VehicleKind::Sedan)
}

/// NPC 차 자세를 프로토콜 상태로 양자화한다.
pub fn car_state(id: NpcId, pose: &NpcCarPose) -> NpcCarState {
    NpcCarState {
        id,
        kind: kind_index(pose.kind),
        color: pose.color_index.min(usize::from(u8::MAX)) as u8,
        xz_cm: [quantize_cm(pose.ground.x), quantize_cm(pose.ground.z)],
        yaw: quantize_yaw(pose.yaw),
        speed_cm: quantize_speed_cm(pose.speed),
    }
}

/// NPC 보행자 자세를 프로토콜 상태로 양자화한다.
pub fn ped_state(id: NpcId, pose: &NpcPedPose) -> NpcPedState {
    NpcPedState {
        id,
        look: pose.look,
        pos_cm: [
            quantize_cm(pose.position.x),
            quantize_cm(pose.position.y),
            quantize_cm(pose.position.z),
        ],
        yaw: quantize_yaw(pose.yaw),
        swing: quantize_unit_i8(pose.swing),
        roll: quantize_unit_i8(pose.roll),
    }
}

/// 두 위치의 수평(x/z) 거리가 반경 안인지. y 차이와 NaN은 무시/불일치로 처리한다.
pub fn is_near(origin: [f32; 3], target: [f32; 3], radius_m: f32) -> bool {
    let dx = f64::from(target[0]) - f64::from(origin[0]);
    let dz = f64::from(target[2]) - f64::from(origin[2]);
    let radius = f64::from(radius_m);
    dx * dx + dz * dz <= radius * radius
}

/// 플레이어 수평 위치와 차체 사각형(차종 치수·yaw) 사이의 최단 거리(m).
pub fn car_body_distance(player_position: [f32; 3], pose: &NpcCarPose) -> f32 {
    if !player_position.iter().all(|value| value.is_finite())
        || !pose.ground.x.is_finite()
        || !pose.ground.z.is_finite()
        || !pose.yaw.is_finite()
    {
        return f32::NAN;
    }
    let wx = player_position[0] - pose.ground.x;
    let wz = player_position[2] - pose.ground.z;
    let (sin, cos) = pose.yaw.sin_cos();
    // 세계 오프셋을 차 로컬(+Z 전방, +X 왼쪽)으로 되돌린다.
    let local_x = wx * cos - wz * sin;
    let local_z = wx * sin + wz * cos;
    let dims = pose.kind.dims();
    let outside_x = (local_x.abs() - dims.width * 0.5).max(0.0);
    let outside_z = (local_z.abs() - dims.half_length()).max(0.0);
    (outside_x * outside_x + outside_z * outside_z).sqrt()
}

/// 플레이어 최신 위치에서 이 차를 탈취할 수 있는 거리인지.
/// 차체 사각형까지 ENTER_RANGE + HIJACK_MOVE_MARGIN_M 이내면 허용한다.
/// 노린 차 중앙으로 플레이어 위치가 옮겨진 뒤에도 거리는 0이라 통과한다.
pub fn hijack_in_range(player_position: [f32; 3], pose: &NpcCarPose) -> bool {
    car_body_distance(player_position, pose) <= ENTER_RANGE + HIJACK_MOVE_MARGIN_M
}

/// 프로토콜 yaw 단위(1/65536 바퀴 u16)를 라디안으로 되돌린다.
pub fn yaw_from_units(units: u16) -> f32 {
    (units as f32 / 65536.0) * std::f32::consts::TAU
}

fn parked_half_extents(kind: u8) -> (f32, f32) {
    if kind < VEHICLE_KINDS {
        let dims = kind_from_index(kind).dims();
        (dims.width * 0.5, dims.half_length())
    } else {
        // 와이어의 RACE_CAR_KIND는 기본 세단을 뜻하므로 실제 CarSpec 크기를 쓴다.
        let spec = CarSpec::default();
        (spec.size.hw, spec.size.hl)
    }
}

/// 플레이어 수평 위치와 주차 차체 사각형(차종·yaw) 사이의 최단 거리(m).
pub fn parked_body_distance(player_position: [f32; 3], car: &ParkedCarState) -> f32 {
    if !player_position.iter().all(|value| value.is_finite()) {
        return f32::NAN;
    }
    let x = car.xz_cm[0] as f32 / 100.0;
    let z = car.xz_cm[1] as f32 / 100.0;
    let yaw = yaw_from_units(car.yaw);
    let wx = player_position[0] - x;
    let wz = player_position[2] - z;
    let (sin, cos) = yaw.sin_cos();
    // 세계 오프셋을 차 로컬(+Z 전방, +X 왼쪽)으로 되돌린다.
    let local_x = wx * cos - wz * sin;
    let local_z = wx * sin + wz * cos;
    let (half_width, half_length) = parked_half_extents(car.kind);
    let outside_x = (local_x.abs() - half_width).max(0.0);
    let outside_z = (local_z.abs() - half_length).max(0.0);
    (outside_x * outside_x + outside_z * outside_z).sqrt()
}

/// 플레이어가 이 주차 차에 탈 수 있는 거리인지. 탈취와 같은 차체 거리와
/// 이동 여유(HIJACK_MOVE_MARGIN_M)를 허용한다.
pub fn parked_enter_in_range(player_position: [f32; 3], car: &ParkedCarState) -> bool {
    parked_body_distance(player_position, car) <= ENTER_RANGE + HIJACK_MOVE_MARGIN_M
}

/// 프로토콜 주차 차 상태를 NpcSim 장애물로 바꾼다.
pub fn sim_parked_car(car: &ParkedCarState) -> NpcSimParkedCar {
    let kind = if car.kind == RACE_CAR_KIND {
        None
    } else {
        Some(kind_from_index(car.kind))
    };
    NpcSimParkedCar {
        kind,
        color_index: car.color as usize,
        ground: Vec3::new(
            car.xz_cm[0] as f32 / 100.0,
            0.0,
            car.xz_cm[1] as f32 / 100.0,
        ),
        yaw: yaw_from_units(car.yaw),
    }
}

/// 프로토콜 Body를 NPC 시뮬레이션 몸체로 바꾼다.
pub fn sim_body(body: Body) -> NpcSimBody {
    match body {
        Body::Foot => NpcSimBody::Foot,
        Body::RaceCar => NpcSimBody::RaceCar,
        Body::Vehicle { kind, .. } => NpcSimBody::Vehicle(kind_from_index(kind)),
    }
}

/// 검증된 PlayerState를 NPC 시뮬레이션 입력으로 바꾼다.
pub fn sim_player(state: &PlayerState) -> NpcSimPlayer {
    let [x, y, z] = state.position;
    let [rx, ry, rz, rw] = state.rotation;
    NpcSimPlayer {
        position: Vec3::new(x, y, z),
        rotation: Quat::from_xyzw(rx, ry, rz, rw),
        velocity: Vec3::new(state.velocity[0], state.velocity[1], state.velocity[2]),
        body: sim_body(state.body),
    }
}

fn varint_len(value: usize) -> usize {
    let mut value = value as u64;
    let mut bytes = 1;
    while value >= 0x80 {
        value >>= 7;
        bytes += 1;
    }
    bytes
}

/// NPC 상태를 NPC_MESSAGE_MAX_BYTES 이하의 독립된 Npcs 메시지들로 인코딩한다.
/// 모두 비면 보낼 메시지가 없다. 차를 먼저, 보행자를 다음에 그리디하게 채운다.
pub fn encode_npc_messages(
    world_time: f64,
    cars: &[NpcCarState],
    peds: &[NpcPedState],
) -> Vec<Vec<u8>> {
    if cars.is_empty() && peds.is_empty() {
        return Vec::new();
    }
    let empty = encode(&ServerMessage::Npcs {
        world_time,
        cars: Vec::new(),
        peds: Vec::new(),
    });
    // postcard는 Vec 길이를 varint로 쓴다. 빈 메시지의 길이 접두사(1B+1B)를 빼고
    // 실제 개수에 맞는 접두사 크기를 더하면 전체 크기가 정확히 나온다.
    let base_len = empty.len() - 2;
    let mut messages = Vec::new();
    let mut msg_cars: Vec<NpcCarState> = Vec::new();
    let mut msg_peds: Vec<NpcPedState> = Vec::new();
    let mut car_bytes = 0usize;
    let mut ped_bytes = 0usize;

    for car in cars {
        let item = encode(car).len();
        let next_len = base_len
            + varint_len(msg_cars.len() + 1)
            + car_bytes
            + item
            + varint_len(msg_peds.len())
            + ped_bytes;
        if next_len > NPC_MESSAGE_MAX_BYTES && (!msg_cars.is_empty() || !msg_peds.is_empty()) {
            messages.push(encode(&ServerMessage::Npcs {
                world_time,
                cars: std::mem::take(&mut msg_cars),
                peds: std::mem::take(&mut msg_peds),
            }));
            car_bytes = 0;
            ped_bytes = 0;
        }
        let next_len = base_len
            + varint_len(msg_cars.len() + 1)
            + car_bytes
            + item
            + varint_len(msg_peds.len())
            + ped_bytes;
        if next_len > NPC_MESSAGE_MAX_BYTES {
            continue;
        }
        msg_cars.push(*car);
        car_bytes += item;
    }

    for ped in peds {
        let item = encode(ped).len();
        let next_len = base_len
            + varint_len(msg_cars.len())
            + car_bytes
            + varint_len(msg_peds.len() + 1)
            + ped_bytes
            + item;
        if next_len > NPC_MESSAGE_MAX_BYTES && (!msg_cars.is_empty() || !msg_peds.is_empty()) {
            messages.push(encode(&ServerMessage::Npcs {
                world_time,
                cars: std::mem::take(&mut msg_cars),
                peds: std::mem::take(&mut msg_peds),
            }));
            car_bytes = 0;
            ped_bytes = 0;
        }
        let next_len = base_len
            + varint_len(msg_cars.len())
            + car_bytes
            + varint_len(msg_peds.len() + 1)
            + ped_bytes
            + item;
        if next_len > NPC_MESSAGE_MAX_BYTES {
            continue;
        }
        msg_peds.push(*ped);
        ped_bytes += item;
    }

    if !msg_cars.is_empty() || !msg_peds.is_empty() {
        messages.push(encode(&ServerMessage::Npcs {
            world_time,
            cars: msg_cars,
            peds: msg_peds,
        }));
    }
    messages
}

/// 한 플레이어 주변 NPC만 골라 양자화하고 크기 제한 메시지들로 인코딩한다.
pub fn npc_messages_for_player(
    world_time: f64,
    player_position: [f32; 3],
    cars: &[(NpcId, NpcCarPose)],
    peds: &[(NpcId, NpcPedPose)],
) -> Vec<Vec<u8>> {
    let cars: Vec<NpcCarState> = cars
        .iter()
        .filter(|(_, pose)| {
            is_near(
                player_position,
                [pose.ground.x, pose.ground.y, pose.ground.z],
                NPC_VIEW_RADIUS_M,
            )
        })
        .map(|(id, pose)| car_state(*id, pose))
        .collect();
    let peds: Vec<NpcPedState> = peds
        .iter()
        .filter(|(_, pose)| {
            is_near(
                player_position,
                [pose.position.x, pose.position.y, pose.position.z],
                NPC_VIEW_RADIUS_M,
            )
        })
        .map(|(id, pose)| ped_state(*id, pose))
        .collect();
    encode_npc_messages(world_time, &cars, &peds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_garage_net::{decode, NpcCarState, NpcPedState, NPC_HZ};
    use bevy_garage_world::VehicleKind;

    fn car_pose(x: f32, z: f32, kind: VehicleKind, yaw: f32, speed: f32) -> NpcCarPose {
        NpcCarPose {
            kind,
            color_index: 2,
            ground: Vec3::new(x, 0.0, z),
            yaw,
            speed,
        }
    }

    /// 기본 차(와이어로는 RACE_CAR_KIND)가 세단 크기로 판정되는지 잠근다.
    #[test]
    fn parked_default_car_uses_sedan_half_extents() {
        let (half_width, half_length) = parked_half_extents(RACE_CAR_KIND);
        let spec = CarSpec::default();
        assert_eq!(half_width, spec.size.hw);
        assert_eq!(half_length, spec.size.hl);
        let car = ParkedCarState {
            id: 1,
            kind: RACE_CAR_KIND,
            color: 0,
            xz_cm: [0, 0],
            yaw: 0,
        };
        let reach = ENTER_RANGE + HIJACK_MOVE_MARGIN_M;
        assert!(parked_enter_in_range([spec.size.hw + reach, 0.9, 0.0], &car));
        assert!(!parked_enter_in_range(
            [spec.size.hw + reach + 0.001, 0.9, 0.0],
            &car
        ));
        assert!(parked_enter_in_range([0.9, 0.9, spec.size.hl + reach], &car));
        assert!(!parked_enter_in_range(
            [0.9, 0.9, spec.size.hl + reach + 0.001],
            &car
        ));
    }

    fn ped_pose(x: f32, y: f32, z: f32, look: u8) -> NpcPedPose {
        NpcPedPose {
            look,
            position: Vec3::new(x, y, z),
            yaw: 0.5,
            swing: -0.5,
            roll: 0.25,
        }
    }

    #[test]
    fn quantization_handles_rounding_range_and_bad_floats() {
        assert_eq!(quantize_cm(1.234), 123);
        assert_eq!(quantize_cm(-1.235), -124);
        assert_eq!(quantize_cm(0.0), 0);
        assert_eq!(quantize_cm(f32::NAN), 0);
        assert_eq!(quantize_cm(1.0e20), i32::MAX);
        assert_eq!(quantize_cm(-1.0e20), i32::MIN);
        assert_eq!(quantize_cm(f32::INFINITY), i32::MAX);

        assert_eq!(quantize_yaw(0.0), 0);
        assert_eq!(quantize_yaw(std::f32::consts::PI), 32768);
        assert_eq!(quantize_yaw(-std::f32::consts::PI), 32768);
        assert_eq!(quantize_yaw(std::f32::consts::TAU), 0);
        assert_eq!(quantize_yaw(-std::f32::consts::FRAC_PI_2), 49152);
        assert_eq!(quantize_yaw(f32::NAN), 0);
        assert_eq!(quantize_yaw(f32::INFINITY), 0);

        assert_eq!(quantize_speed_cm(1.5), 150);
        assert_eq!(quantize_speed_cm(0.0), 0);
        assert_eq!(quantize_speed_cm(-2.0), 0);
        assert_eq!(quantize_speed_cm(f32::NAN), 0);
        assert_eq!(quantize_speed_cm(1.0e9), u16::MAX);
        assert_eq!(quantize_speed_cm(f32::INFINITY), u16::MAX);

        assert_eq!(quantize_unit_i8(0.0), 0);
        assert_eq!(quantize_unit_i8(1.0), 127);
        assert_eq!(quantize_unit_i8(-1.0), -127);
        assert_eq!(quantize_unit_i8(2.0), 127);
        assert_eq!(quantize_unit_i8(-2.0), -127);
        assert_eq!(quantize_unit_i8(f32::NAN), 0);
        assert_eq!(quantize_unit_i8(f32::INFINITY), 127);
    }

    #[test]
    fn state_conversion_matches_vehicle_kind_order() {
        for (index, kind) in VehicleKind::ALL.into_iter().enumerate() {
            assert_eq!(usize::from(kind_index(kind)), index);
            assert_eq!(kind_from_index(index as u8), kind);
            let state = car_state(7, &car_pose(12.34, -5.67, kind, 1.0, 9.5));
            assert_eq!(state.id, 7);
            assert_eq!(state.kind, index as u8);
            assert_eq!(state.color, 2);
            assert_eq!(state.xz_cm, [1234, -567]);
            assert_eq!(state.yaw, quantize_yaw(1.0));
            assert_eq!(state.speed_cm, 950);
        }
        assert_eq!(kind_from_index(99), VehicleKind::Sedan);

        let ped = ped_state(11, &ped_pose(1.5, 0.9, -2.5, 5));
        assert_eq!(
            ped,
            NpcPedState {
                id: 11,
                look: 5,
                pos_cm: [150, 90, -250],
                yaw: quantize_yaw(0.5),
                swing: quantize_unit_i8(-0.5),
                roll: quantize_unit_i8(0.25),
            }
        );
    }

    #[test]
    fn sim_player_maps_body_and_pose() {
        let state = PlayerState {
            position: [1.0, 2.0, 3.0],
            rotation: [0.0, 1.0, 0.0, 0.0],
            velocity: [4.0, 0.0, -5.0],
            body: Body::Vehicle { kind: 4, color: 9 },
        };
        let player = sim_player(&state);
        assert_eq!(player.position, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(player.velocity, Vec3::new(4.0, 0.0, -5.0));
        assert_eq!(player.body, NpcSimBody::Vehicle(VehicleKind::Bus));
        assert!((player.rotation * Vec3::Z).distance(Vec3::NEG_Z) < 1e-5);

        assert_eq!(sim_body(Body::Foot), NpcSimBody::Foot);
        assert_eq!(sim_body(Body::RaceCar), NpcSimBody::RaceCar);
        assert_eq!(
            sim_body(Body::Vehicle { kind: 0, color: 0 }),
            NpcSimBody::Vehicle(VehicleKind::Sedan)
        );
        assert_eq!(
            sim_body(Body::Vehicle { kind: 200, color: 0 }),
            NpcSimBody::Vehicle(VehicleKind::Sedan)
        );
    }

    #[test]
    fn view_filter_uses_horizontal_radius() {
        let origin = [10.0, 0.9, -10.0];
        assert!(is_near(origin, [250.0, 500.0, -10.0], 240.0));
        assert!(!is_near(origin, [250.001, 0.0, -10.0], 240.0));
        assert!(is_near(origin, [10.0, -1000.0, 230.0], 240.0));
        assert!(!is_near([f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0], 240.0));

        let cars = vec![
            (1, car_pose(200.0, 0.0, VehicleKind::Sedan, 0.0, 5.0)),
            (2, car_pose(250.0, 0.0, VehicleKind::Sedan, 0.0, 5.0)),
        ];
        let peds = vec![
            (3, ped_pose(0.0, 0.9, -239.0, 1)),
            (4, ped_pose(0.0, 0.9, -241.0, 1)),
        ];
        let messages = npc_messages_for_player(3.0, [0.0, 0.9, 0.0], &cars, &peds);
        assert_eq!(messages.len(), 1);
        match decode::<ServerMessage>(&messages[0]) {
            Some(ServerMessage::Npcs { cars, peds, .. }) => {
                assert_eq!(cars.iter().map(|c| c.id).collect::<Vec<_>>(), vec![1]);
                assert_eq!(peds.iter().map(|p| p.id).collect::<Vec<_>>(), vec![3]);
            }
            other => panic!("unexpected message {other:?}"),
        }
    }

    #[test]
    fn hijack_range_measures_to_car_body_with_margin() {
        let sedan = car_pose(0.0, 0.0, VehicleKind::Sedan, 0.0, 0.0);
        // 세단 반길이 2.3 m. 차체에서 4.0 m 떨어진 정면은 통과한다.
        assert!(hijack_in_range([0.0, 0.9, 2.3 + ENTER_RANGE], &sedan));
        // 차체에서 ENTER_RANGE + 이동 여유경계.
        let limit = ENTER_RANGE + HIJACK_MOVE_MARGIN_M;
        assert!(hijack_in_range([0.0, 0.9, 2.3 + limit], &sedan));
        assert!(!hijack_in_range([0.0, 0.9, 2.3 + limit + 0.001], &sedan));
        // 측면 반폭 0.9 m 기준.
        assert!(hijack_in_range([0.9 + limit, 0.9, 0.0], &sedan));
        assert!(!hijack_in_range([0.9 + limit + 0.001, 0.9, 0.0], &sedan));
        // 탈취 직후 플레이어가 차 중앙으로 옮겨져도 거리는 0.
        assert_eq!(car_body_distance([0.0, 0.47, 0.0], &sedan), 0.0);
        // 차에서 멀리 떨어진 플레이어는 거절.
        assert!(!hijack_in_range([20.0, 0.9, 0.0], &sedan));
        assert!(!hijack_in_range([f32::NAN, 0.9, 0.0], &sedan));

        // yaw 90도인 버스(+Z 전방이 +X로 회전): +X 6 m는 앞 범퍼에서 0.25 m.
        let bus = car_pose(0.0, 0.0, VehicleKind::Bus, std::f32::consts::FRAC_PI_2, 0.0);
        assert!((car_body_distance([6.0, 0.9, 0.0], &bus) - 0.25).abs() < 1e-4);
        assert!(hijack_in_range([6.0, 0.9, 0.0], &bus));
        // 같은 버스의 측면(+Z 방향)으로 6.25 m는 반폭 1.25 m 기준 5 m 밖이라 거절.
        assert!(!hijack_in_range([0.0, 0.9, 6.25 + limit], &bus));
    }

    #[test]
    fn step_plan_splits_and_caps_long_pauses() {
        let (steps, dt) = step_plan(Duration::ZERO);
        assert_eq!(steps, 1);
        assert_eq!(dt, 0.0);

        let (steps, dt) = step_plan(Duration::from_millis(10));
        assert_eq!(steps, 1);
        assert!((dt - 0.01).abs() < 1e-6);

        let max_step = 1.0 / NPC_HZ as f32;
        let (steps, dt) = step_plan(Duration::from_secs(1));
        assert_eq!(steps, 30);
        assert!(dt <= max_step + 1e-6);
        assert!((f64::from(dt) * steps as f64 - 1.0).abs() < 1e-5);

        let (steps, dt) = step_plan(Duration::from_secs(600));
        assert_eq!(steps, MAX_NPC_STEPS_PER_TICK);
        assert!(dt <= max_step + 1e-6);
        let span = f64::from(dt) * steps as f64;
        assert!((span - 2.0).abs() < 1e-4, "span {span}");
    }

    #[test]
    fn npc_messages_split_under_limit_and_preserve_every_state() {
        let cars: Vec<(NpcId, NpcCarPose)> = (0..60u32)
            .map(|i| {
                (
                    i,
                    car_pose(
                        -100.0 + i as f32 * 3.7,
                        -80.0 + i as f32 * 1.3,
                        VehicleKind::ALL[i as usize % VehicleKind::ALL.len()],
                        i as f32 * 0.37,
                        12.3 + i as f32 * 0.11,
                    ),
                )
            })
            .collect();
        let peds: Vec<(NpcId, NpcPedPose)> = (0..300u32)
            .map(|i| {
                (
                    60 + i,
                    NpcPedPose {
                        look: (i % 8) as u8,
                        position: Vec3::new(-150.0 + i as f32 * 0.9, 0.9, 150.0 - i as f32 * 0.7),
                        yaw: i as f32 * -0.13,
                        swing: (i as f32 / 300.0) * 2.0 - 1.0,
                        roll: 0.0,
                    },
                )
            })
            .collect();
        let expected_cars: Vec<NpcCarState> = cars
            .iter()
            .map(|(id, pose)| car_state(*id, pose))
            .collect();
        let expected_peds: Vec<NpcPedState> = peds
            .iter()
            .map(|(id, pose)| ped_state(*id, pose))
            .collect();

        let messages = npc_messages_for_player(42.25, [0.0, 0.9, 0.0], &cars, &peds);
        assert!(messages.len() > 1, "expected several messages");
        let mut got_cars = Vec::new();
        let mut got_peds = Vec::new();
        for bytes in &messages {
            assert!(
                bytes.len() <= NPC_MESSAGE_MAX_BYTES,
                "message {} bytes exceeds limit",
                bytes.len()
            );
            match decode::<ServerMessage>(bytes) {
                Some(ServerMessage::Npcs {
                    world_time,
                    cars,
                    peds,
                }) => {
                    assert_eq!(world_time, 42.25);
                    assert!(!cars.is_empty() || !peds.is_empty());
                    got_cars.extend(cars);
                    got_peds.extend(peds);
                }
                other => panic!("unexpected message {other:?}"),
            }
        }
        got_cars.sort_by_key(|c| c.id);
        got_peds.sort_by_key(|p| p.id);
        assert_eq!(got_cars, expected_cars);
        assert_eq!(got_peds, expected_peds);

        // 모두 범위 밖이거나 입력이 비면 메시지를 만들지 않는다.
        assert!(encode_npc_messages(1.0, &[], &[]).is_empty());
        assert!(npc_messages_for_player(1.0, [5000.0; 3], &cars, &peds).is_empty());
    }
}
