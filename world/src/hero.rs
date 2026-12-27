// 실사 주캐릭터 GLB를 도보 플레이어 도형 자리에 붙이고, 걸음 상태로 관절 자세를 계산하는 모듈
use bevy::camera::visibility::{NoFrustumCulling, VisibilitySystems};
use bevy::{prelude::*, world_serialization::WorldInstanceReady};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use crate::npc_models::subtree;
use crate::player::{enter_exit_car_system, player_on_foot_system, FootAnimation, FootRig};

/// 주캐릭터 GLB 경로. 파일이 없거나 아직 읽는 중이면 도형 모델이 그대로 보인다.
pub const HERO_SCENE: &str = "hero/hero.glb#Scene0";
/// 캡슐 중심에서 발바닥까지 거리 (m). GLB 원점은 두 발바닥 가운데다.
const FEET_BELOW_CENTER: f32 = 0.9;
/// 발바닥에서 발목 관절까지 높이 (m). GLB 발 메시에서 0.087 m로 읽었다.
const ANKLE_HEIGHT: f32 = 0.087;
/// 발바닥이 구르는 둥근 면의 반지름 (m). 평평한 발바닥 대신 둥근 바닥으로 보면 디딘 발이 미끄러지지 않고 구른다.
const ROCKER_RADIUS: f32 = 0.20;
/// 발끝을 축으로 발목이 들릴 때 쓰는 발 길이 (발목에서 발끝까지, m).
const TOE_LEN: f32 = 0.201;
/// 뒤꿈치부터 닿을 때 발끝이 들린 각도 (rad). 디딤 처음 0.15 동안 발끝을 들었다 내린다. 음수는 발끝이 들린 쪽.
const HEEL_STRIKE_PITCH: f32 = -0.15;
/// 걷기 한 주기 (m). 두 걸음이다. 4 m/s에서 초당 약 3.1걸음이다.
pub const HERO_STRIDE_WALK: f32 = 2.6;
/// 뛰기 한 주기 (m). 두 걸음이다. 8 m/s에서 초당 약 3.8걸음이다.
pub const HERO_STRIDE_RUN: f32 = 4.2;
/// 발이 땅에 닿는 비율 (한 주기 대비). 걷기와 뛰기.
const DUTY_WALK: f32 = 0.25;
const DUTY_RUN: f32 = 0.18;
/// 접지 앞쪽과 뒤쪽 (m, 골반 기준). 앞은 골반 앞, 뒤는 골반 뒤다.
const FRONT_WALK: f32 = 0.24;
const FRONT_RUN: f32 = 0.28;
const BACK_WALK: f32 = 0.41;
const BACK_RUN: f32 = 0.476;
/// 흔드는 발의 들림 (m). 걸을 때와 뛸 때.
const LIFT_WALK: f32 = 0.22;
const LIFT_RUN: f32 = 0.38;
/// 디딤 중 골반 낮춤 (m).
const CROUCH_WALK: f32 = 0.06;
const CROUCH_RUN: f32 = 0.08;
/// 골반 오르내림 진폭의 절반 (m). 두 걸음에 한 번씩 오르내린다.
const BOB_WALK: f32 = 0.03;
const BOB_RUN: f32 = 0.035;
/// 디딤 끝의 뒤꿈치 들림 (m).
const HEEL_WALK: f32 = 0.10;
const HEEL_RUN: f32 = 0.14;
/// 팔 흔들림 진폭 (rad). 뛸 때는 손이 가슴 아래에 머물도록 작게 한다.
const ARM_SWING_WALK: f32 = 0.30;
const ARM_SWING_RUN: f32 = 0.50;
/// 팔꿈치 굽힘 (rad, 양수는 뒤로 굽힘). 가만히, 걸을 때, 뛸 때 순서.
const ELBOW_IDLE: f32 = 0.12;
const ELBOW_WALK: f32 = 0.60;
const ELBOW_RUN: f32 = 1.00;
/// 상체 앞기울기 (rad). 걸을 때와 뛸 때.
const LEAN_WALK: f32 = 0.03;
const LEAN_RUN: f32 = 0.20;
/// 골반이 좌우로 도는 양과 기우는 양 (rad). 상체는 골반과 반대로 더 돈다.
const PELVIS_YAW: f32 = 0.06;
const PELVIS_ROLL: f32 = 0.04;
const COUNTER_TWIST: f32 = 1.5;
/// 숨쉬기 (rad, 주기 s)와 가만히 있을 때 무게 이동 (rad, 주기 s).
const BREATH_PITCH: f32 = 0.012;
const BREATH_PERIOD: f32 = 4.0;
const WEIGHT_SHIFT_ROLL: f32 = 0.012;
const WEIGHT_SHIFT_PERIOD: f32 = 8.0;
/// 머리가 상체 흔들림을 상쇄하는 비율. 0은 상쇄 없음, 1은 완전히 수평.
const HEAD_STABILIZE: f32 = 0.8;
/// 공중 자세: 다리를 접고 팔을 앞으로 든다 (rad).
const AIR_HIP: f32 = -0.6;
const AIR_KNEE: f32 = 1.1;
const AIR_FOOT_PITCH: f32 = 0.3;
const AIR_ARM: f32 = -2.4;
const AIR_ELBOW: f32 = -0.3;
/// 한 프레임에 이 이상 움직이면 순간이동으로 보고 걸음 위상에 넣지 않는다 (m).
const MAX_STEP_PER_FRAME: f32 = 1.0;

/// 미리 그리는 주인공 씬을 두는 높이 (m). 땅속이라 카메라에 보이지 않는다.
const PREWARM_DEPTH_Y: f32 = -100.;
/// 미리 그린 주인공 씬을 실제로 그린 뒤 지우기까지 두는 프레임 수.
const PREWARM_DRAW_FRAMES: u32 = 2;

/// 주캐릭터 GLB 핸들. 시작할 때 한 번 읽어 둔다. 이 자원이 없으면 도형 모델만 쓴다.
#[derive(Resource, Clone)]
pub struct HeroAssets {
    scene: Handle<WorldAsset>,
}

impl HeroAssets {
    pub fn load(server: &AssetServer) -> Self {
        Self::from_path(server, HERO_SCENE)
    }

    /// `파일#Scene0` 형식의 에셋 경로에서 씬을 읽는다. 예제가 다른 GLB를 볼 때 쓴다.
    pub fn from_path(server: &AssetServer, path: &str) -> Self {
        Self {
            scene: server.load(path.to_string()),
        }
    }
}

/// 미리 그리기 상태. 게임당 한 번만 주인공 씬을 땅속에 만들어 그려 두고 지운다.
#[derive(Resource, Default)]
struct HeroPrewarm {
    /// 미리 그리는 씬 루트. 지운 뒤에는 None.
    scene: Option<Entity>,
    /// 한 번 그리고 지웠으면 true. 다시 만들지 않는다.
    done: bool,
}

/// 미리 그리는 중인 주인공 씬 루트.
#[derive(Component, Default)]
struct HeroPrewarmScene {
    /// 씬 인스턴스가 만들어졌으면 true.
    ready: bool,
    /// 메시에 NoFrustumCulling을 붙이고 재질을 조정했으면 true.
    prepared: bool,
    /// 준비를 마친 뒤 렌더에 보낸 프레임 수.
    drawn_frames: u32,
}

/// 주기 값. 걸음 종류(걷기, 뛰기)와 `run_blend`로 정한다.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cycle {
    /// 한 주기 동안 몸이 가는 거리 (m).
    stride: f32,
    /// 한 발이 땅에 닿는 비율 (주기 대비).
    duty: f32,
    /// 접지 앞쪽 (m, 골반 기준).
    front: f32,
    /// 접지 뒤쪽 (m, 골반 기준, 양수).
    back: f32,
    /// 흔드는 발의 들림 (m).
    lift: f32,
    /// 디딤 중 골반을 낮추는 양 (m).
    crouch: f32,
    /// 골반 오르내림 진폭의 절반 (m).
    bob: f32,
    /// 디딤 끝의 뒤꿈치 들림 (m).
    heel: f32,
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn cycle_for(run_blend: f32) -> Cycle {
    let run = run_blend.clamp(0., 1.);
    Cycle {
        stride: lerp(HERO_STRIDE_WALK, HERO_STRIDE_RUN, run),
        duty: lerp(DUTY_WALK, DUTY_RUN, run),
        front: lerp(FRONT_WALK, FRONT_RUN, run),
        back: lerp(BACK_WALK, BACK_RUN, run),
        lift: lerp(LIFT_WALK, LIFT_RUN, run),
        crouch: lerp(CROUCH_WALK, CROUCH_RUN, run),
        bob: lerp(BOB_WALK, BOB_RUN, run),
        heel: lerp(HEEL_WALK, HEEL_RUN, run),
    }
}

/// 주캐릭터 자세 입력. 걸음 위상은 이동 거리에서 직접 세고, 진폭과 공중 상태는 `FootAnimation` 또는 `RemoteFootAnim`에서 옮긴다.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct HeroGait {
    /// 걸음 위상 (rad). 한 바퀴가 한 번의 디딤 주기다.
    pub phase: f32,
    /// 걸음 진폭 (0은 가만히, 1은 걷기 전체).
    pub blend: f32,
    /// 걷기(0)에서 뛰기(1)까지.
    pub run_blend: f32,
    /// 공중 자세 (0은 땅, 1은 점프 자세).
    pub air_blend: f32,
    /// 걸음 방향. 앞으로 +1, 뒤로 -1.
    pub dir: f32,
    /// 마지막으로 관측한 위치. 이동 거리와 방향을 잴 때 쓴다.
    last_position: Vec3,
}

impl HeroGait {
    pub fn new(position: Vec3) -> Self {
        Self {
            phase: 0.,
            blend: 0.,
            run_blend: 0.,
            air_blend: 0.,
            dir: 1.,
            last_position: position,
        }
    }

    /// 위상까지 직접 쓴다. 촬영처럼 자세를 고정할 때 쓴다.
    pub fn set_gait(&mut self, phase: f32, blend: f32, run_blend: f32, air_blend: f32) {
        self.phase = phase;
        self.set_blend(blend, run_blend, air_blend);
    }

    /// 진폭과 공중 상태만 옮긴다. 위상은 `observe_motion`이 이동 거리로 센다.
    pub fn set_blend(&mut self, blend: f32, run_blend: f32, air_blend: f32) {
        self.blend = blend;
        self.run_blend = run_blend;
        self.air_blend = air_blend;
    }

    /// 이동 거리로 걸음 위상을 세고, 위치 변화로 걸음 방향을 정한다. 멈추거나 옆으로만 움직이면 방향은 그대로다.
    pub fn observe_motion(&mut self, position: Vec3, rotation: Quat) {
        let delta = Vec2::new(
            position.x - self.last_position.x,
            position.z - self.last_position.z,
        );
        self.last_position = position;
        let moved = delta.length();
        if !moved.is_finite() || moved > MAX_STEP_PER_FRAME {
            return;
        }
        let forward = rotation * Vec3::Z;
        let along = delta.dot(Vec2::new(forward.x, forward.z));
        if along.abs() > 1e-5 {
            self.dir = along.signum();
        }
        self.phase = (self.phase + moved * TAU / cycle_for(self.run_blend).stride).rem_euclid(TAU);
    }
}

/// 주캐릭터 관절 사이 치수 (m). GLB의 선 자세에서 읽는다.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeroDims {
    pub thigh: f32,
    pub shin: f32,
    /// 선 자세에서 엉덩이 관절의 바닥 위 높이.
    pub hip_height: f32,
    pub ankle_height: f32,
    /// 발바닥이 구르는 둥근 면의 반지름.
    pub rocker: f32,
}

impl HeroDims {
    /// 허벅지 길이와 엉덩이 높이에서 정강이 길이를 구한다.
    pub fn new(thigh: f32, hip_height: f32) -> Self {
        Self {
            thigh,
            shin: hip_height - thigh - ANKLE_HEIGHT,
            hip_height,
            ankle_height: ANKLE_HEIGHT,
            rocker: ROCKER_RADIUS,
        }
    }
}

impl Default for HeroDims {
    fn default() -> Self {
        Self::new(0.448, 0.952)
    }
}

/// 발목을 골반 기준 앞쪽 `x`, 아래쪽 `depth`에 둘 때 엉덩이 각과 무릎 굽힘 (rad).
/// 엉덩이 각은 앞으로 기울면 음수다. 무릎은 앞쪽으로 굽고, 곧게 펴면 0이다.
fn leg_ik(x: f32, depth: f32, d: &HeroDims) -> (f32, f32) {
    let (thigh, shin) = (d.thigh, d.shin);
    let reach = (x * x + depth * depth).sqrt().clamp(1e-4, thigh + shin);
    let line = x.atan2(depth);
    let knee = PI
        - ((thigh * thigh + shin * shin - reach * reach) / (2. * thigh * shin))
            .clamp(-1., 1.)
            .acos();
    let between = ((thigh * thigh + reach * reach - shin * shin) / (2. * thigh * reach))
        .clamp(-1., 1.)
        .acos();
    (-(line + between), knee)
}

/// 발끝을 축으로 발목이 `lift`만큼 들린 자세. 발끝은 땅에 남는다.
/// 반환은 (발목의 발끝 기준 앞뒤 오프셋, 발 각도). 오프셋은 발끝 뒤쪽이라 음수이고, 발 각도는 발끝이 내려가면 양수다.
fn toe_pivot(lift: f32, d: &HeroDims) -> (f32, f32) {
    let height = d.ankle_height + lift;
    let reach = (TOE_LEN * TOE_LEN + d.ankle_height * d.ankle_height - height * height)
        .max(0.)
        .sqrt();
    let flat = d.ankle_height.atan2(-TOE_LEN);
    (-reach, flat - height.atan2(-reach))
}

/// 한 다리의 발목 상태.
#[derive(Clone, Copy, Debug)]
struct Ankle {
    /// 발목 앞뒤 위치 (골반 기준, m, 앞이 양수, 걸음 방향 적용 전).
    z: f32,
    /// 발목 들림 (m, 평평한 발의 발목 높이 기준).
    lift: f32,
    /// 발 각도 (rad, 발끝이 내려가면 양수).
    pitch: f32,
    /// 디딤 중이면 true.
    stance: bool,
}

/// `p`는 이 다리의 주기 진행(0..1)이다. 0..duty는 디딤이고 나머지는 흔들기다.
/// 디딤에서는 발끝 접촉점이 땅에 고정되고, 흔들 때는 디딤 끝에서 다음 디딤 시작까지 부드럽게 지나간다.
fn ankle_at(p: f32, cycle: &Cycle, blend: f32, d: &HeroDims) -> Ankle {
    let ground = cycle.front + cycle.back;
    if p < cycle.duty {
        let u = p / cycle.duty;
        // 발끝 접촉점은 몸 기준으로 접지 길이만큼 뒤로 간다.
        let toe = TOE_LEN + blend * (cycle.front - ground * u);
        let lift = blend * cycle.heel * ((u - 0.6) / 0.4).max(0.).powf(1.5);
        let (offset, pitch) = toe_pivot(lift, d);
        let pitch = if u < 0.15 {
            HEEL_STRIKE_PITCH * blend * (1. - u / 0.15)
        } else {
            pitch
        };
        return Ankle {
            z: toe + offset,
            lift,
            pitch,
            stance: true,
        };
    }
    let q = (p - cycle.duty) / (1. - cycle.duty);
    let toe_end = TOE_LEN + blend * (cycle.front - ground);
    let (offset_end, _) = toe_pivot(blend * cycle.heel, d);
    let z0 = toe_end + offset_end;
    let z1 = blend * cycle.front;
    let v = -blend * cycle.stride * (1. - cycle.duty) * 0.35;
    let (q2, q3) = (q * q, q * q * q);
    let z = (2. * q3 - 3. * q2 + 1.) * z0
        + (q3 - 2. * q2 + q) * v
        + (-2. * q3 + 3. * q2) * z1
        + (q3 - q2) * v;
    let lift = blend
        * (cycle.heel * (1. - q).max(0.).powi(3)
            + cycle.lift * 1.35 * (PI * q).sin().max(0.).powf(1.2) * (1. - q).max(0.).powf(0.6));
    let (_, pitch) = toe_pivot(lift, d);
    Ankle {
        z,
        lift,
        pitch,
        stance: false,
    }
}

/// 한 다리의 걸음 상태. 값은 걸음 방향과 blend를 적용한 뒤의 것이다.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LegStep {
    /// 발목의 앞뒤 위치 (골반 기준, m, 양수는 앞).
    ankle_fwd: f32,
    /// 엉덩이 굽힘 (rad, 앞으로 기울면 음수).
    hip: f32,
    /// 무릎 굽힘 (rad).
    knee: f32,
    /// 발 각도 (rad, 발끝이 내려가면 양수).
    pitch: f32,
    /// 발바닥 높이 (땅 기준, m). 디딘 발은 0이다.
    sole: f32,
    /// 디딤 중이면 true.
    stance: bool,
}

/// 다리 한쪽의 걸음 상태. `p`는 이 다리의 주기 진행(0..1)이고, 골반 높이는 `pelvis`(땅 기준, m)다.
fn leg_step(p: f32, pelvis: f32, cycle: &Cycle, dir: f32, blend: f32, d: &HeroDims) -> LegStep {
    let ankle = ankle_at(p, cycle, blend, d);
    let depth = pelvis - d.ankle_height - ankle.lift;
    let (hip, knee) = leg_ik(dir * ankle.z, depth, d);
    LegStep {
        ankle_fwd: dir * ankle.z,
        hip,
        knee,
        pitch: ankle.pitch,
        sole: if ankle.stance { 0. } else { ankle.lift },
        stance: ankle.stance,
    }
}

/// 골반 높이 (바닥 기준, m). 디딤 가운데에서 가장 낮고, 두 발이 모두 뜬 가운데에서 가장 높다.
/// `p`는 왼발의 주기 진행(0..1)이다. 골반 오르내림은 한 주기에 두 번이다.
fn pelvis_height(p: f32, cycle: &Cycle, blend: f32, d: &HeroDims) -> f32 {
    let wave = (4. * PI * (p - 0.5 * cycle.duty)).cos();
    d.thigh + d.shin + d.ankle_height - blend * (cycle.crouch + cycle.bob * wave)
}

/// 두 다리의 걸음 상태와 골반 높이 (바닥 기준, m).
#[derive(Clone, Copy, Debug)]
struct GaitLegs {
    left: LegStep,
    right: LegStep,
    pelvis: f32,
}

fn gait_legs(gait: &HeroGait, d: &HeroDims) -> GaitLegs {
    let blend = gait.blend.clamp(0., 1.);
    let cycle = cycle_for(gait.run_blend);
    let p = gait.phase.rem_euclid(TAU) / TAU;
    let pelvis = pelvis_height(p, &cycle, blend, d);
    GaitLegs {
        left: leg_step(p, pelvis, &cycle, gait.dir, blend, d),
        right: leg_step((p + 0.5).fract(), pelvis, &cycle, gait.dir, blend, d),
        pelvis,
    }
}

/// 한 프레임의 관절 회전. 모든 값은 기본(bind) 로컬 회전 위에 더하는 회전이다.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeroPose {
    /// 골반의 높이 변화 (m, 음수는 내려감).
    pub pelvis_dy: f32,
    pub pelvis: Quat,
    pub spine: Quat,
    pub head: Quat,
    pub upper_arm_l: f32,
    pub lower_arm_l: f32,
    pub hand_l: Quat,
    /// 앉은 자세가 손목 관절 위치를 보정할 때만 쓴다.
    pub hand_l_offset: Vec3,
    pub upper_arm_r: f32,
    pub lower_arm_r: f32,
    pub hand_r: Quat,
    pub hand_r_offset: Vec3,
    pub upper_leg_l: f32,
    pub lower_leg_l: f32,
    pub foot_l: f32,
    pub upper_leg_r: f32,
    pub lower_leg_r: f32,
    pub foot_r: f32,
}

/// 걸음 상태와 치수로 한 프레임의 자세를 계산한다. `time`은 숨쉬기와 무게 이동에 쓴다.
pub fn hero_pose(gait: &HeroGait, d: &HeroDims, time: f32) -> HeroPose {
    let blend = gait.blend.clamp(0., 1.);
    let run = gait.run_blend.clamp(0., 1.);
    let air = gait.air_blend.clamp(0., 1.);
    let legs = gait_legs(gait, d);
    let (left, right) = (legs.left, legs.right);
    // 공중에서는 골반이 떨어져도 된다. 땅 기준 높이를 공중 비율만큼 푼다.
    let pelvis_dy = (legs.pelvis - d.hip_height) * (1. - air);
    let mix = |walk: f32, air_value: f32| walk + (air_value - walk) * air;

    let arm_amp = ARM_SWING_WALK + (ARM_SWING_RUN - ARM_SWING_WALK) * run;
    let elbow =
        -(ELBOW_IDLE + (ELBOW_WALK - ELBOW_IDLE) * blend + (ELBOW_RUN - ELBOW_WALK) * run * blend);
    // 팔은 같은 쪽 다리와 반대로 흔든다. 같은 쪽 발목이 앞에 있으면 팔은 뒤로 간다(양수 X 회전).
    let cycle = cycle_for(gait.run_blend);
    // 발목이 몸 뒤로 가장 멀리 갈 때 팔이 최대로 간다.
    let reach = cycle.back;
    let arm_l = arm_amp * (left.ankle_fwd / reach).clamp(-1., 1.);
    let arm_r = arm_amp * (right.ankle_fwd / reach).clamp(-1., 1.);

    let swing = gait.phase.sin() * blend * (1. - air);
    let idle = (1. - blend) * (1. - air);
    let pelvis_yaw = PELVIS_YAW * swing;
    let pelvis_roll =
        -PELVIS_ROLL * swing + WEIGHT_SHIFT_ROLL * idle * (TAU * time / WEIGHT_SHIFT_PERIOD).sin();
    let pelvis = Quat::from_rotation_y(pelvis_yaw) * Quat::from_rotation_z(pelvis_roll);
    let lean = (LEAN_WALK + (LEAN_RUN - LEAN_WALK) * run) * blend * (1. - air);
    let breath = BREATH_PITCH * (TAU * time / BREATH_PERIOD).sin();
    let spine = Quat::from_rotation_x(lean + breath)
        * Quat::from_rotation_y(-COUNTER_TWIST * pelvis_yaw)
        * Quat::from_rotation_z(-0.5 * pelvis_roll);
    let head = Quat::IDENTITY.slerp(spine.inverse(), HEAD_STABILIZE);

    let ankle_l = left.pitch - (left.hip + left.knee);
    let ankle_r = right.pitch - (right.hip + right.knee);
    let air_ankle = AIR_FOOT_PITCH - (AIR_HIP + AIR_KNEE);
    HeroPose {
        pelvis_dy,
        pelvis,
        spine,
        head,
        upper_arm_l: mix(arm_l, AIR_ARM),
        lower_arm_l: mix(elbow, AIR_ELBOW),
        hand_l: Quat::IDENTITY,
        hand_l_offset: Vec3::ZERO,
        upper_arm_r: mix(arm_r, AIR_ARM),
        lower_arm_r: mix(elbow, AIR_ELBOW),
        hand_r: Quat::IDENTITY,
        hand_r_offset: Vec3::ZERO,
        upper_leg_l: mix(left.hip, AIR_HIP),
        lower_leg_l: mix(left.knee, AIR_KNEE),
        foot_l: mix(ankle_l, air_ankle),
        upper_leg_r: mix(right.hip, AIR_HIP),
        lower_leg_r: mix(right.knee, AIR_KNEE),
        foot_r: mix(ankle_r, air_ankle),
    }
}

/// 씬 안의 관절 하나. 엔티티와 기본 로컬 변환을 담는다.
#[derive(Clone, Copy, Debug)]
pub struct HeroJoint {
    pub entity: Entity,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
}

/// 주캐릭터 관절 묶음. 골반과 두 다리(위, 아래)가 있어야 만들어진다.
/// 목, 척추, 머리, 팔, 발이 없으면 그 관절만 움직이지 않는다.
#[derive(Clone, Copy, Debug)]
pub struct HeroJoints {
    pub dims: HeroDims,
    pelvis: HeroJoint,
    spine: Option<HeroJoint>,
    head: Option<HeroJoint>,
    upper_arm_l: Option<HeroJoint>,
    lower_arm_l: Option<HeroJoint>,
    upper_arm_r: Option<HeroJoint>,
    lower_arm_r: Option<HeroJoint>,
    upper_leg_l: HeroJoint,
    lower_leg_l: HeroJoint,
    upper_leg_r: HeroJoint,
    lower_leg_r: HeroJoint,
    hand_l: Option<HeroJoint>,
    hand_r: Option<HeroJoint>,
    foot_l: Option<HeroJoint>,
    foot_r: Option<HeroJoint>,
}

/// 관절 이름으로 묶음을 만든다. 골반이나 다리가 없거나 치수가 맞지 않으면 None.
pub fn resolve_joints(find: impl Fn(&str) -> Option<HeroJoint>) -> Option<HeroJoints> {
    let pelvis = find("pelvis")?;
    let upper_leg_l = find("upper_leg_L")?;
    let lower_leg_l = find("lower_leg_L")?;
    let upper_leg_r = find("upper_leg_R")?;
    let lower_leg_r = find("lower_leg_R")?;
    let thigh = -lower_leg_l.rest_translation.y;
    let hip_height = pelvis.rest_translation.y + upper_leg_l.rest_translation.y;
    let dims = HeroDims::new(thigh, hip_height);
    if thigh <= 0. || dims.shin <= 0. {
        return None;
    }
    Some(HeroJoints {
        dims,
        pelvis,
        spine: find("spine"),
        head: find("head"),
        upper_arm_l: find("upper_arm_L"),
        lower_arm_l: find("lower_arm_L"),
        upper_arm_r: find("upper_arm_R"),
        lower_arm_r: find("lower_arm_R"),
        hand_l: find("hand_L"),
        hand_r: find("hand_R"),
        upper_leg_l,
        lower_leg_l,
        upper_leg_r,
        lower_leg_r,
        foot_l: find("foot_L"),
        foot_r: find("foot_R"),
    })
}

fn write_joint(
    transforms: &mut Query<&mut Transform>,
    joint: &HeroJoint,
    rotation: Quat,
    lift: f32,
) {
    if let Ok(mut transform) = transforms.get_mut(joint.entity) {
        transform.translation = joint.rest_translation + Vec3::Y * lift;
        transform.rotation = joint.rest_rotation * rotation;
    }
}

fn hero_joint_global(
    entity: Entity,
    transforms: &mut Query<&mut Transform>,
    parents: &Query<&ChildOf>,
) -> Transform {
    let local = transforms.get(entity).expect("posed hero joint exists");
    let local = Transform {
        translation: local.translation,
        rotation: local.rotation,
        scale: local.scale,
    };
    if let Ok(parent) = parents.get(entity) {
        let parent = hero_joint_global(parent.parent(), transforms, parents);
        Transform {
            translation: parent.translation + parent.rotation * local.translation,
            rotation: parent.rotation * local.rotation,
            scale: parent.scale * local.scale,
        }
    } else {
        local
    }
}

impl HeroJoints {
    pub fn write_pose(&self, transforms: &mut Query<&mut Transform>, pose: &HeroPose) {
        write_joint(transforms, &self.pelvis, pose.pelvis, pose.pelvis_dy);
        let optional = [(self.spine, pose.spine), (self.head, pose.head)];
        for (joint, rotation) in optional {
            if let Some(joint) = joint {
                write_joint(transforms, &joint, rotation, 0.);
            }
        }
        let hand_rotations = [(self.hand_l, pose.hand_l), (self.hand_r, pose.hand_r)];
        let hand_offsets = [pose.hand_l_offset, pose.hand_r_offset];
        for ((joint, rotation), offset) in hand_rotations.into_iter().zip(hand_offsets) {
            if let Some(joint) = joint {
                write_joint(transforms, &joint, rotation, 0.);
                if offset != Vec3::ZERO {
                    if let Ok(mut transform) = transforms.get_mut(joint.entity) {
                        transform.translation = joint.rest_translation + offset;
                    }
                }
            }
        }
        let angles = [
            (self.upper_arm_l, pose.upper_arm_l),
            (self.lower_arm_l, pose.lower_arm_l),
            (self.upper_arm_r, pose.upper_arm_r),
            (self.lower_arm_r, pose.lower_arm_r),
            (Some(self.upper_leg_l), pose.upper_leg_l),
            (Some(self.lower_leg_l), pose.lower_leg_l),
            (self.foot_l, pose.foot_l),
            (Some(self.upper_leg_r), pose.upper_leg_r),
            (Some(self.lower_leg_r), pose.lower_leg_r),
            (self.foot_r, pose.foot_r),
        ];
        for (joint, angle) in angles {
            if let Some(joint) = joint {
                write_joint(transforms, &joint, Quat::from_rotation_x(angle), 0.);
            }
        }
    }

    /// `World`만 있는 시험·도구에서도 같은 자세를 쓸 수 있게 한다.
    pub fn write_pose_world(&self, world: &mut World, pose: &HeroPose) {
        let mut write = |joint: &HeroJoint, rotation: Quat, lift: f32, offset: Vec3| {
            if let Some(mut transform) = world.get_mut::<Transform>(joint.entity) {
                transform.translation = joint.rest_translation + Vec3::Y * lift + offset;
                transform.rotation = joint.rest_rotation * rotation;
            }
        };
        write(&self.pelvis, pose.pelvis, pose.pelvis_dy, Vec3::ZERO);
        for (joint, rotation) in [(self.spine, pose.spine), (self.head, pose.head)] {
            if let Some(joint) = joint {
                write(&joint, rotation, 0., Vec3::ZERO);
            }
        }
        for (joint, angle) in [
            (self.upper_arm_l, pose.upper_arm_l),
            (self.lower_arm_l, pose.lower_arm_l),
            (self.upper_arm_r, pose.upper_arm_r),
            (self.lower_arm_r, pose.lower_arm_r),
            (Some(self.upper_leg_l), pose.upper_leg_l),
            (Some(self.lower_leg_l), pose.lower_leg_l),
            (self.foot_l, pose.foot_l),
            (Some(self.upper_leg_r), pose.upper_leg_r),
            (Some(self.lower_leg_r), pose.lower_leg_r),
            (self.foot_r, pose.foot_r),
        ] {
            if let Some(joint) = joint {
                write(&joint, Quat::from_rotation_x(angle), 0., Vec3::ZERO);
            }
        }
        let hand_offsets = [pose.hand_l_offset, pose.hand_r_offset];
        for ((joint, rotation), offset) in [(self.hand_l, pose.hand_l), (self.hand_r, pose.hand_r)]
            .into_iter()
            .zip(hand_offsets)
        {
            if let Some(joint) = joint {
                write(&joint, rotation, 0., offset);
            }
        }
    }

    /// 실제 계층의 아래팔을 부모로 삼아 두 손목을 9시·3시 목표로 보정한다.
    pub fn correct_hands(
        &self,
        transforms: &mut Query<&mut Transform>,
        parents: &Query<&ChildOf>,
        left_target: Vec3,
        right_target: Vec3,
    ) {
        for (hand, target) in [(self.hand_l, left_target), (self.hand_r, right_target)] {
            let Some(hand) = hand else {
                continue;
            };
            let parent = parents
                .get(hand.entity)
                .expect("hand joint has a lower-arm parent")
                .parent();
            let lower = hero_joint_global(parent, transforms, parents);
            if let Ok(mut transform) = transforms.get_mut(hand.entity) {
                transform.translation = lower.rotation.inverse() * (target - lower.translation);
            }
        }
    }
}

/// 도보 캐릭터 아래에 붙는 주캐릭터 씬의 상태. 관절이 찾아지면 `joints`가 채워지고 도형이 숨는다.
#[derive(Component, Clone, Copy, Debug)]
pub struct HeroRig {
    /// 준비되면 숨길 도형 묶음 (`FootRig::visual_root`).
    shape_root: Entity,
    joints: Option<HeroJoints>,
}

impl HeroRig {
    /// 관절이 모두 찾아져 자세를 쓸 수 있으면 true.
    pub fn is_ready(&self) -> bool {
        self.joints.is_some()
    }
}

/// 주캐릭터 재질 조정값. GLB 재질은 그대로 쓰고, 머리카락과 피부의 거칠기·반사·알파는 여기서만 고친다.
#[derive(Clone, Copy, Debug)]
pub struct HeroMaterialTuning {
    /// 머리카락 알파 방식. 카드 가장자리를 자르는 MASK가 기본이다.
    pub hair_alpha: AlphaMode,
    /// 머리카락 거칠기. GLB 거칠기 텍스처 대신 이 값을 쓴다. 0.65 이상이어야 플라스틱처럼 번들거리지 않는다.
    pub hair_roughness: f32,
    /// 머리카락 반사 (0..1).
    pub hair_reflectance: f32,
    /// 머리카락 이방성. 0.2로 두면 정수리가 하얗게 떠서 0으로 끈다.
    pub hair_anisotropy: f32,
    /// 속눈썹 알파 방식.
    pub eyelash_alpha: AlphaMode,
    /// 피부 거칠기. GLB 거칠기 텍스처 대신 이 값을 쓴다.
    pub skin_roughness: f32,
    /// 피부 반사 (0..1).
    pub skin_reflectance: f32,
    /// 재킷 기본색 배율. GLB 재킷은 금속 1이라 그늘에서 거의 검게 묻힌다. 1보다 크게 해서 밝힌다.
    pub outfit_brightness: f32,
}

pub const HERO_MATERIAL_TUNING: HeroMaterialTuning = HeroMaterialTuning {
    hair_alpha: AlphaMode::AlphaToCoverage,
    hair_roughness: 0.7,
    hair_reflectance: 0.2,
    hair_anisotropy: 0.0,
    eyelash_alpha: AlphaMode::Blend,
    skin_roughness: 0.55,
    skin_reflectance: 0.35,
    outfit_brightness: 1.0,
};

/// 재질 이름에 맞춰 조정한다. 거칠기 텍스처는 떼고 수치만 쓴다. 텍스처 G 채널이 거칠기를 0.45 근처로 눌러 광택이 남기 때문이다.
fn tune_material(tuning: &HeroMaterialTuning, name: &str, material: &mut StandardMaterial) {
    match name {
        "hair" => {
            material.alpha_mode = tuning.hair_alpha;
            material.metallic_roughness_texture = None;
            material.perceptual_roughness = tuning.hair_roughness;
            material.reflectance = tuning.hair_reflectance;
            material.anisotropy_strength = tuning.hair_anisotropy;
        }
        "eyelashes" => material.alpha_mode = tuning.eyelash_alpha,
        "outfit" => {
            let c = LinearRgba::from(material.base_color);
            let k = tuning.outfit_brightness;
            material.base_color =
                LinearRgba::new(c.red * k, c.green * k, c.blue * k, c.alpha).into();
        }
        "skin" => {
            material.metallic_roughness_texture = None;
            material.perceptual_roughness = tuning.skin_roughness;
            material.reflectance = tuning.skin_reflectance;
        }
        _ => {}
    }
}

/// 프리미티브 엔티티 이름은 `메시.재질` 꼴이라 마지막 점 뒤가 재질 이름이다.
fn material_name_of(primitive: &str) -> &str {
    primitive.rsplit('.').next().unwrap_or(primitive)
}

/// 주인공 씬 엔티티들의 재질을 조정한다. 실제 캐릭터와 미리 그리기가 같은 조정을 쓴다.
fn tune_scene_materials(
    scene: &[Entity],
    names: &Query<&Name>,
    mesh_materials: &Query<&MeshMaterial3d<StandardMaterial>>,
    materials: &mut Assets<StandardMaterial>,
) {
    for &entity in scene {
        let (Ok(handle), Ok(name)) = (mesh_materials.get(entity), names.get(entity)) else {
            continue;
        };
        if let Some(mut material) = materials.get_mut(handle.0.id()) {
            tune_material(
                &HERO_MATERIAL_TUNING,
                material_name_of(name.as_str()),
                &mut material,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn on_hero_ready(
    ready: On<WorldInstanceReady>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    mut rigs: Query<&mut HeroRig>,
    mut visibility: Query<&mut Visibility>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Ok(parent) = parents.get(ready.entity) else {
        return;
    };
    let Ok(mut rig) = rigs.get_mut(parent.parent()) else {
        return;
    };
    let scene = subtree(ready.entity, &children);
    let named: HashMap<&str, Entity> = scene
        .iter()
        .filter_map(|&e| names.get(e).ok().map(|n| (n.as_str(), e)))
        .collect();
    rig.joints = resolve_joints(|name| {
        let &entity = named.get(name)?;
        let transform = transforms.get(entity).ok()?;
        Some(HeroJoint {
            entity,
            rest_translation: transform.translation,
            rest_rotation: transform.rotation,
        })
    });
    if rig.joints.is_none() {
        eprintln!("hero model scene has no complete rig (pelvis, upper_leg_L etc.)");
    } else {
        // 관절이 준비되는 순간 같은 프레임에 도형을 숨긴다.
        set_visible(&mut visibility, rig.shape_root, false);
    }
    tune_scene_materials(&scene, &names, &mesh_materials, &mut materials);
}

fn set_visible(visibility: &mut Query<&mut Visibility>, entity: Entity, on: bool) {
    let target = if on {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    if let Ok(mut v) = visibility.get_mut(entity) {
        if *v != target {
            *v = target;
        }
    }
}

/// 시작할 때 기본 주캐릭터 씬을 읽는다. 예제가 미리 다른 씬을 넣었으면 그대로 둔다.
fn load_hero_assets(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    loaded: Option<Res<HeroAssets>>,
) {
    if let (Some(server), None) = (server, loaded) {
        commands.insert_resource(HeroAssets::load(&server));
    }
}

/// `HeroAssets`가 있으면 도보 캐릭터마다 주캐릭터 씬을 붙인다. 없으면 아무 일도 하지 않는다.
fn attach_hero_models(
    mut commands: Commands,
    assets: Option<Res<HeroAssets>>,
    server: Option<Res<AssetServer>>,
    feet: Query<(Entity, &FootRig, &Transform), Without<HeroRig>>,
    mut visibility: Query<&mut Visibility>,
) {
    let Some(assets) = assets else {
        return;
    };
    // 모델이 이미 읽혀 있으면 첫 프레임부터 도형을 숨긴다. 아직 읽는 중이면 도형을 예비로 보여 준다.
    let loaded = server
        .as_ref()
        .is_some_and(|server| server.is_loaded_with_dependencies(assets.scene.id()));
    for (entity, rig, transform) in &feet {
        commands
            .spawn((
                Name::new("hero-scene"),
                WorldAssetRoot(assets.scene.clone()),
                Transform::from_xyz(0., -FEET_BELOW_CENTER, 0.),
                Visibility::Inherited,
                ChildOf(entity),
            ))
            .observe(on_hero_ready);
        if loaded {
            set_visible(&mut visibility, rig.visual_root, false);
        }
        commands.entity(entity).insert((
            HeroRig {
                shape_root: rig.visual_root,
                joints: None,
            },
            HeroGait::new(transform.translation),
        ));
    }
}

/// 도보 캐릭터의 진폭과 공중 상태를 주캐릭터 입력으로 옮기고, 이동 거리로 걸음을 센다.
fn sync_local_hero_gait(mut feet: Query<(&FootAnimation, &Transform, &mut HeroGait)>) {
    for (anim, transform, mut gait) in &mut feet {
        gait.set_blend(anim.blend, anim.run_blend, anim.air_blend);
        gait.observe_motion(transform.translation, transform.rotation);
    }
}

/// 관절이 준비된 주캐릭터에 자세를 쓰고 도형을 숨긴다. 준비되지 않으면 도형이 그대로 보인다.
fn drive_hero_models(
    time: Res<Time>,
    heroes: Query<(&HeroRig, &HeroGait)>,
    mut transforms: Query<&mut Transform>,
    mut visibility: Query<&mut Visibility>,
) {
    let t = time.elapsed_secs();
    for (rig, gait) in &heroes {
        let Some(joints) = rig.joints else {
            continue;
        };
        let pose = hero_pose(gait, &joints.dims, t);
        joints.write_pose(&mut transforms, &pose);
        set_visible(&mut visibility, rig.shape_root, false);
    }
}

/// 미리 그리는 주인공 씬이 만들어지면 준비됐다고 표시한다.
fn on_prewarm_ready(ready: On<WorldInstanceReady>, mut scenes: Query<&mut HeroPrewarmScene>) {
    if let Ok(mut scene) = scenes.get_mut(ready.entity) {
        scene.ready = true;
    }
}

/// GLB가 읽히면 주인공 씬을 한 번 땅속에 만들어 메시마다 NoFrustumCulling을 붙이고 재질을 조정해
/// 그려 둔 뒤 지운다. 실제 캐릭터가 처음 보일 때 머리카락 등의 파이프라인이 이미 준비돼 있다.
#[allow(clippy::too_many_arguments)]
fn prewarm_hero_scene(
    mut commands: Commands,
    assets: Option<Res<HeroAssets>>,
    server: Option<Res<AssetServer>>,
    mut prewarm: ResMut<HeroPrewarm>,
    mut scenes: Query<&mut HeroPrewarmScene>,
    children: Query<&Children>,
    names: Query<&Name>,
    meshes: Query<(), With<Mesh3d>>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if let Some(entity) = prewarm.scene {
        let Ok(mut scene) = scenes.get_mut(entity) else {
            prewarm.scene = None;
            prewarm.done = true;
            return;
        };
        if !scene.ready {
            return;
        }
        if !scene.prepared {
            let nodes = subtree(entity, &children);
            for &node in &nodes {
                if meshes.contains(node) {
                    commands.entity(node).insert(NoFrustumCulling);
                }
            }
            tune_scene_materials(&nodes, &names, &mesh_materials, &mut materials);
            scene.prepared = true;
            return;
        }
        scene.drawn_frames += 1;
        if scene.drawn_frames >= PREWARM_DRAW_FRAMES {
            commands.entity(entity).despawn();
            prewarm.scene = None;
            prewarm.done = true;
        }
        return;
    }
    if prewarm.done {
        return;
    }
    let (Some(assets), Some(server)) = (assets, server) else {
        return;
    };
    if !server.is_loaded_with_dependencies(assets.scene.id()) {
        return;
    }
    let entity = commands
        .spawn((
            Name::new("hero-prewarm"),
            WorldAssetRoot(assets.scene.clone()),
            Transform::from_xyz(0., PREWARM_DEPTH_Y, 0.),
            Visibility::Inherited,
            HeroPrewarmScene::default(),
        ))
        .observe(on_prewarm_ready)
        .id();
    prewarm.scene = Some(entity);
}

pub struct HeroPlugin;

impl Plugin for HeroPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HeroPrewarm>()
            .add_systems(Startup, load_hero_assets)
            .add_systems(
                Update,
                (
                    prewarm_hero_scene,
                    attach_hero_models.after(enter_exit_car_system),
                    sync_local_hero_gait.after(player_on_foot_system),
                    drive_hero_models
                        .after(attach_hero_models)
                        .after(sync_local_hero_gait),
                ),
            )
            // Update에서 attach보다 늦게 만들어진 캐릭터도 가시성 전파 전에 같은 프레임에 붙인다.
            // 명령은 before 의존성 때문에 전파 전에 반영된다. Without<HeroRig>라 두 번 붙지 않는다.
            .add_systems(
                PostUpdate,
                attach_hero_models.before(VisibilitySystems::VisibilityPropagate),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::spawn_foot_character_visual;
    use bevy::ecs::system::RunSystemOnce;

    /// 시험용 보행 속도와 달리기 속도 (m/s)와 프레임 간격 (s).
    const TEST_WALK_SPEED: f32 = 4.0;
    const TEST_RUN_SPEED: f32 = 8.0;
    const TEST_DT: f32 = 1.0 / 120.0;
    /// 디딘 발의 허용 미끄러짐 (m/s).
    const SLIP_LIMIT: f32 = 0.01;

    fn gait_at(phase: f32, run_blend: f32) -> HeroGait {
        let mut gait = HeroGait::new(Vec3::ZERO);
        gait.set_gait(phase, 1., run_blend, 0.);
        gait
    }

    /// 어깨에서 손까지 아래 거리 (m). 위팔과 아래팔은 GLB에서 0.26 m씩이다.
    fn hand_drop(upper: f32, lower: f32) -> f32 {
        const ARM: f32 = 0.26;
        ARM * upper.cos() + ARM * (upper + lower).cos()
    }

    /// 한 주기 동안 두 넓적다리(엉덩이→무릎) 벡터 사이 각의 최대값 (도).
    fn thigh_spread(run_blend: f32, d: &HeroDims) -> f32 {
        let mut most = 0_f32;
        for step in 0..720 {
            let legs = gait_legs(&gait_at(step as f32 * TAU / 720., run_blend), d);
            most = most.max((legs.left.hip - legs.right.hip).abs());
        }
        most.to_degrees()
    }

    /// 한 주기 동안 골반 높이의 최대 최소 차 (m).
    fn pelvis_swing(run_blend: f32, d: &HeroDims) -> f32 {
        let cycle = cycle_for(run_blend);
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for step in 0..720 {
            let h = pelvis_height(step as f32 / 720., &cycle, 1., d);
            low = low.min(h);
            high = high.max(h);
        }
        high - low
    }

    #[test]
    fn standing_pose_is_rest_pose() {
        let pose = hero_pose(&HeroGait::new(Vec3::ZERO), &HeroDims::default(), 0.);
        assert!(pose.pelvis_dy.abs() < 1e-6);
        // 팔꿈치는 가만히 있을 때도 살짝 굽는다.
        assert!((pose.lower_arm_l + ELBOW_IDLE).abs() < 1e-6);
        assert!((pose.lower_arm_r + ELBOW_IDLE).abs() < 1e-6);
        for angle in [
            pose.upper_arm_l,
            pose.upper_arm_r,
            pose.upper_leg_l,
            pose.lower_leg_l,
            pose.foot_l,
            pose.upper_leg_r,
            pose.lower_leg_r,
            pose.foot_r,
        ] {
            assert!(angle.abs() < 1e-6, "angle {angle}");
        }
        assert!(pose.pelvis.angle_between(Quat::IDENTITY) < 1e-6);
        assert!(pose.spine.angle_between(Quat::IDENTITY) < 1e-6);
        assert!(pose.head.angle_between(Quat::IDENTITY) < 1e-6);
    }

    #[test]
    fn planted_sole_stays_on_the_ground_and_swing_sole_never_sinks() {
        let d = HeroDims::default();
        for run in [0., 1.] {
            for step in 0..720 {
                let legs = gait_legs(&gait_at(step as f32 * TAU / 720., run), &d);
                for leg in [legs.left, legs.right] {
                    if leg.stance {
                        assert!(
                            leg.sole.abs() < 1e-5,
                            "stance sole floats {} at {step}",
                            leg.sole
                        );
                    } else {
                        assert!(leg.sole > -1e-5, "swing foot sinks {} at {step}", leg.sole);
                    }
                }
            }
        }
    }

    #[test]
    fn stance_contact_point_does_not_slide() {
        // 몸은 일정 속도로 가고, 위상은 이동 거리에 따라 돈다. 디딘 접촉점은 땅에서 움직이지 않아야 한다.
        let d = HeroDims::default();
        for (speed, run) in [(TEST_WALK_SPEED, 0.), (TEST_RUN_SPEED, 1.)] {
            let cycle = cycle_for(run);
            let contact = |t: f32, right: bool| -> (bool, f32) {
                let travelled = speed * t;
                let mut p = (travelled / cycle.stride).rem_euclid(1.);
                if right {
                    p = (p + 0.5).fract();
                }
                let ankle = ankle_at(p, &cycle, 1., &d);
                // 발끝은 발목에서 들린 만큼 빼고 본다. 몸 기준 발끝 위치는 발목에서 TOE 오프셋을 뺀 값이다.
                let toe = ankle.z - toe_pivot(ankle.lift, &d).0;
                (ankle.stance, travelled + toe)
            };
            for right in [false, true] {
                let mut worst: f32 = 0.;
                for i in 0..600 {
                    let t0 = i as f32 * TEST_DT;
                    let (s0, c0) = contact(t0, right);
                    let (s1, c1) = contact(t0 + TEST_DT, right);
                    if s0 && s1 {
                        worst = worst.max(((c1 - c0) / TEST_DT).abs());
                    }
                }
                assert!(
                    worst < SLIP_LIMIT,
                    "slip {worst} m/s at {speed} m/s, right {right}"
                );
            }
        }
    }

    #[test]
    fn stance_and_flight_follow_the_duty_factor() {
        // 걷기는 디딤 0.27, 뛰기는 0.20이다. 디딤이 겹치지 않고 두 발이 모두 뜬 구간이 남아야 한다.
        let d = HeroDims::default();
        for (run, duty) in [(0., DUTY_WALK), (1., DUTY_RUN)] {
            let n = 720;
            let (mut stance, mut airborne) = (0_usize, 0_usize);
            for step in 0..n {
                let legs = gait_legs(&gait_at(step as f32 * TAU / n as f32, run), &d);
                assert!(
                    !(legs.left.stance && legs.right.stance),
                    "double support at {step}"
                );
                stance += usize::from(legs.left.stance);
                airborne += usize::from(!legs.left.stance && !legs.right.stance);
            }
            let stance = stance as f32 / n as f32;
            let airborne = airborne as f32 / n as f32;
            assert!(
                (stance - duty).abs() < 0.01,
                "stance share {stance} want {duty}"
            );
            assert!(
                (airborne - (1. - 2. * duty)).abs() < 0.01,
                "airborne share {airborne} want {}",
                1. - 2. * duty
            );
        }
    }

    #[test]
    fn pelvis_peaks_in_flight_and_dips_in_stance() {
        // 두 발이 모두 뜬 가운데에서 골반이 가장 높고, 디딤 가운데에서 가장 낮다.
        let d = HeroDims::default();
        for run in [0., 1.] {
            let cycle = cycle_for(run);
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for step in 0..720 {
                let h = pelvis_height(step as f32 / 720., &cycle, 1., &d);
                low = low.min(h);
                high = high.max(h);
            }
            let flight = pelvis_height(0.5 * (cycle.duty + 0.5), &cycle, 1., &d);
            let stance = pelvis_height(0.5 * cycle.duty, &cycle, 1., &d);
            assert!(
                (flight - high).abs() < 1e-5,
                "flight {flight} vs peak {high}"
            );
            assert!((stance - low).abs() < 1e-5, "stance {stance} vs dip {low}");
        }
    }

    #[test]
    fn step_rate_fits_jog_and_run_at_their_speeds() {
        // 한 주기에 두 걸음이다. 4 m/s는 초당 약 3.1걸음, 8 m/s는 약 3.8걸음이다.
        for (speed, stride) in [
            (TEST_WALK_SPEED, HERO_STRIDE_WALK),
            (TEST_RUN_SPEED, HERO_STRIDE_RUN),
        ] {
            let steps = 2. * speed / stride;
            assert!(
                (2.8..=4.2).contains(&steps),
                "{steps} steps/s at {speed} m/s"
            );
        }
    }

    #[test]
    fn run_kick_back_knee_bends_past_a_right_angle() {
        let d = HeroDims::default();
        let mut most = 0_f32;
        for step in 0..720 {
            let legs = gait_legs(&gait_at(step as f32 * TAU / 720., 1.), &d);
            for leg in [legs.left, legs.right] {
                if !leg.stance {
                    most = most.max(leg.knee);
                }
            }
        }
        assert!(
            most > PI / 2.,
            "swing knee bends only {} degrees",
            most.to_degrees()
        );
    }

    #[test]
    fn swing_foot_lifts_clear_of_the_ground() {
        // 흔드는 발의 가운데에서 발바닥이 땅에서 들린 높이를 본다.
        let d = HeroDims::default();
        for (run, min) in [(0., 0.10), (1., 0.15)] {
            let cycle = cycle_for(run);
            let p = TAU * cycle.duty + 0.5 * (TAU - TAU * cycle.duty);
            let legs = gait_legs(&gait_at(p, run), &d);
            assert!(!legs.left.stance);
            assert!(
                legs.left.sole > min,
                "run {run}: swing foot only {} m up",
                legs.left.sole
            );
        }
    }

    #[test]
    fn thighs_spread_and_pelvis_swing_stay_within_limits() {
        let d = HeroDims::default();
        let (walk, run) = (thigh_spread(0., &d), thigh_spread(1., &d));
        assert!(walk <= 70., "walk thigh spread {walk} degrees");
        assert!(run <= 90., "run thigh spread {run} degrees");
        for run_blend in [0., 1.] {
            let swing = pelvis_swing(run_blend, &d);
            assert!(swing <= 0.08, "pelvis swing {swing} m at run {run_blend}");
        }
    }

    #[test]
    fn legs_reach_without_cutting_more_than_five_millimetres() {
        // 발목이 닿지 않는 만큼 다리가 잘린다. 잘리는 양은 5 mm 이하다.
        let d = HeroDims::default();
        let leg = d.thigh + d.shin;
        for run in [0., 1.] {
            let cycle = cycle_for(run);
            for step in 0..720 {
                let p = step as f32 / 720.;
                let pelvis = pelvis_height(p, &cycle, 1., &d);
                for leg_p in [p, (p + 0.5).fract()] {
                    let ankle = ankle_at(leg_p, &cycle, 1., &d);
                    let depth = pelvis - d.ankle_height - ankle.lift;
                    let reach = (ankle.z * ankle.z + depth * depth).sqrt();
                    assert!(reach <= leg + 0.005, "reach {reach} m at {p}, run {run}");
                }
            }
        }
    }

    #[test]
    fn knees_never_bend_backwards() {
        let d = HeroDims::default();
        for run in [0., 1.] {
            for step in 0..720 {
                let legs = gait_legs(&gait_at(step as f32 * TAU / 720., run), &d);
                for leg in [legs.left, legs.right] {
                    assert!(leg.knee >= 0., "knee {} at {step}", leg.knee);
                }
            }
        }
    }

    #[test]
    fn arms_swing_opposite_their_own_leg() {
        let d = HeroDims::default();
        for step in 1..720 {
            let phase = step as f32 / 720. * TAU;
            let gait = gait_at(phase, 0.);
            let legs = gait_legs(&gait, &d);
            let pose = hero_pose(&gait, &d, 0.);
            if legs.left.ankle_fwd.abs() > 0.15 {
                assert!(
                    pose.upper_arm_l * legs.left.ankle_fwd >= 0.,
                    "left at {phase}"
                );
            }
            if legs.right.ankle_fwd.abs() > 0.15 {
                assert!(
                    pose.upper_arm_r * legs.right.ankle_fwd >= 0.,
                    "right at {phase}"
                );
            }
        }
    }

    #[test]
    fn heel_lands_first_then_toe_pushes() {
        let d = HeroDims::default();
        let span = TAU * DUTY_WALK;
        let early = gait_legs(&gait_at(0.02 * span, 0.), &d).left;
        let late = gait_legs(&gait_at(0.98 * span, 0.), &d).left;
        assert!(early.pitch < 0., "heel should be lower at contact");
        assert!(late.pitch > 0., "toe should push at toe-off");
    }

    #[test]
    fn ankle_lands_where_the_ik_asks() {
        // 엉덩이 기준 발목 위치를 주면 엉덩이 각과 무릎 각이 그 위치를 정확히 재현해야 한다.
        let d = HeroDims::default();
        for step in 0..40 {
            let x = -0.3 + 0.6 * step as f32 / 39.;
            for depth in [0.62, 0.7, 0.8] {
                let (hip, knee) = leg_ik(x, depth, &d);
                let fwd = -(d.thigh * hip.sin() + d.shin * (hip + knee).sin());
                let down = d.thigh * hip.cos() + d.shin * (hip + knee).cos();
                assert!((fwd - x).abs() < 1e-4, "x {fwd} want {x}");
                assert!((down - depth).abs() < 1e-4, "depth {down} want {depth}");
            }
        }
    }

    #[test]
    fn running_hands_stay_below_the_chest() {
        // 뛸 때 손은 어깨에서 0.2 m 이상 아래에 머문다. 가슴 위로 올라오지 않는다는 뜻이다.
        let d = HeroDims::default();
        for step in 0..720 {
            let pose = hero_pose(&gait_at(step as f32 * TAU / 720., 1.), &d, 0.);
            for (upper, lower) in [
                (pose.upper_arm_l, pose.lower_arm_l),
                (pose.upper_arm_r, pose.lower_arm_r),
            ] {
                let drop = hand_drop(upper, lower);
                assert!(drop >= 0.2, "hand {drop} m below shoulder at step {step}");
            }
        }
    }

    #[test]
    fn running_leans_forward_and_bends_elbows_more() {
        let d = HeroDims::default();
        let walk = hero_pose(&gait_at(0., 0.), &d, 0.);
        let run = hero_pose(&gait_at(0., 1.), &d, 0.);
        assert!((run.spine * Vec3::Y).z > (walk.spine * Vec3::Y).z + 0.1);
        assert!(run.lower_arm_l < walk.lower_arm_l - 0.3);
        assert!(run.lower_arm_r < walk.lower_arm_r - 0.3);
    }

    #[test]
    fn pelvis_turns_against_upper_body() {
        let d = HeroDims::default();
        let pose = hero_pose(&gait_at(PI / 2., 0.), &d, 0.);
        let pelvis_turn = (pose.pelvis * Vec3::Z).x;
        let spine_turn = (pose.spine * Vec3::Z).x;
        assert!(pelvis_turn.abs() > 0.01);
        assert!(
            pelvis_turn * spine_turn < 0.,
            "pelvis {pelvis_turn} spine {spine_turn}"
        );
    }

    #[test]
    fn head_cancels_most_of_the_spine_motion() {
        let d = HeroDims::default();
        let pose = hero_pose(&gait_at(PI / 2., 1.), &d, 0.);
        let spine_angle = pose.spine.angle_between(Quat::IDENTITY);
        let head_angle = (pose.spine * pose.head).angle_between(Quat::IDENTITY);
        assert!(spine_angle > 0.05);
        assert!(
            head_angle < 0.3 * spine_angle,
            "head {head_angle} spine {spine_angle}"
        );
    }

    #[test]
    fn air_pose_tucks_legs_and_raises_arms() {
        let d = HeroDims::default();
        let mut gait = gait_at(1., 0.);
        gait.air_blend = 1.;
        let pose = hero_pose(&gait, &d, 0.);
        assert!((pose.upper_leg_l - AIR_HIP).abs() < 1e-6);
        assert!((pose.upper_arm_r - AIR_ARM).abs() < 1e-6);
        assert!(pose.pelvis_dy.abs() < 1e-6);
    }

    #[test]
    fn idle_breathing_is_small_and_changes_over_time() {
        let d = HeroDims::default();
        let gait = HeroGait::new(Vec3::ZERO);
        let a = hero_pose(&gait, &d, 0.);
        let b = hero_pose(&gait, &d, 1.);
        assert_ne!(a.spine, b.spine);
        assert!(b.spine.angle_between(Quat::IDENTITY) < 0.03);
        assert!(b.pelvis.angle_between(Quat::IDENTITY) < 0.03);
    }

    #[test]
    fn observed_motion_counts_steps_and_ignores_teleports() {
        let mut gait = HeroGait::new(Vec3::ZERO);
        gait.set_blend(1., 0., 0.);
        // 보폭의 절반(0.5 바퀴)을 다섯 번에 나눠 가면 위상이 반 바퀴 돈다.
        let mut z = 0.;
        for _ in 0..5 {
            z += 0.1 * HERO_STRIDE_WALK;
            gait.observe_motion(Vec3::new(0., 0., z), Quat::IDENTITY);
        }
        assert!((gait.phase - PI).abs() < 1e-4, "phase {}", gait.phase);
        assert_eq!(gait.dir, 1.);
        // 한 프레임에 1 m를 넘게 옮기면 순간이동이다. 위상은 그대로다.
        let before = gait.phase;
        gait.observe_motion(Vec3::new(0., 0., 50.), Quat::IDENTITY);
        assert_eq!(gait.phase, before, "teleport must not advance the stride");
        gait.observe_motion(Vec3::new(0., 0., 49.5), Quat::IDENTITY);
        assert_eq!(gait.dir, -1.);
    }

    fn joint(world: &mut World, translation: Vec3) -> HeroJoint {
        HeroJoint {
            entity: world.spawn(Transform::from_translation(translation)).id(),
            rest_translation: translation,
            rest_rotation: Quat::IDENTITY,
        }
    }

    /// 시험용 최소 골격: 골반과 두 다리만 있다. 치수는 GLB 측정값과 같다.
    fn legs_only(world: &mut World) -> HashMap<&'static str, HeroJoint> {
        let mut joints = HashMap::new();
        joints.insert("pelvis", joint(world, Vec3::new(0., 0.489, 0.)));
        joints.insert("upper_leg_L", joint(world, Vec3::new(0.106, 0.463, 0.)));
        joints.insert("lower_leg_L", joint(world, Vec3::new(0.106, -0.448, 0.)));
        joints.insert("upper_leg_R", joint(world, Vec3::new(-0.106, 0.463, 0.)));
        joints.insert("lower_leg_R", joint(world, Vec3::new(-0.106, -0.448, 0.)));
        joints
    }

    #[test]
    fn missing_optional_joints_do_not_break_the_rig() {
        let mut world = World::new();
        let map = legs_only(&mut world);
        let joints = resolve_joints(|name| map.get(name).copied()).expect("legs and pelvis exist");
        assert!(joints.spine.is_none());
        assert!(joints.head.is_none());
        assert!(joints.foot_l.is_none());
        assert!(joints.upper_arm_r.is_none());
        assert!((joints.dims.thigh - 0.448).abs() < 1e-5);
        assert!((joints.dims.shin - 0.417).abs() < 1e-3);

        // 골반이 없으면 만들 수 없다.
        let mut without_pelvis = map.clone();
        without_pelvis.remove("pelvis");
        assert!(resolve_joints(|name| without_pelvis.get(name).copied()).is_none());
    }

    /// 시험용 도보 캐릭터를 만든다. 주캐릭터 자원과 도형 자원을 넣은 월드를 돌려준다.
    fn foot_world(with_assets: bool) -> (World, Entity) {
        let mut world = World::new();
        world.init_resource::<Time>();
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(Assets::<StandardMaterial>::default());
        if with_assets {
            world.insert_resource(HeroAssets {
                scene: Handle::default(),
            });
        }
        let visual = world
            .run_system_once(
                |mut commands: Commands,
                 mut meshes: ResMut<Assets<Mesh>>,
                 mut materials: ResMut<Assets<StandardMaterial>>| {
                    spawn_foot_character_visual(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        Transform::IDENTITY,
                        None,
                    )
                },
            )
            .expect("spawn visual");
        (world, visual)
    }

    fn shape_visibility(world: &World, visual: Entity) -> Visibility {
        let shape = world.get::<FootRig>(visual).expect("rig").visual_root;
        *world.get::<Visibility>(shape).expect("shape visibility")
    }

    #[test]
    fn shape_stays_without_asset_and_hides_when_rig_is_ready() {
        // 주캐릭터 자원이 없으면 연결되지 않고 도형이 그대로 보인다.
        let (mut world, visual) = foot_world(false);
        world.run_system_once(attach_hero_models).expect("attach");
        assert!(world.get::<HeroRig>(visual).is_none());
        assert_eq!(shape_visibility(&world, visual), Visibility::Inherited);

        // 자원이 있어도 아직 읽는 중이면 관절이 준비되기 전까지 도형이 예비로 남는다.
        let (mut world, visual) = foot_world(true);
        world.run_system_once(attach_hero_models).expect("attach");
        world.run_system_once(drive_hero_models).expect("drive");
        assert!(world.get::<HeroRig>(visual).is_some());
        assert_eq!(shape_visibility(&world, visual), Visibility::Inherited);

        // 관절이 준비된 첫 갱신에서 바로 도형이 숨고 주캐릭터 자세가 쓰인다.
        let map = legs_only(&mut world);
        let joints = resolve_joints(|name| map.get(name).copied()).expect("rig");
        world.get_mut::<HeroRig>(visual).expect("rig").joints = Some(joints);
        world
            .get_mut::<HeroGait>(visual)
            .expect("gait")
            .set_gait(0.5, 1., 0., 0.);
        world.run_system_once(drive_hero_models).expect("drive");
        assert_eq!(shape_visibility(&world, visual), Visibility::Hidden);
        let thigh = world.get::<Transform>(map["upper_leg_L"].entity).unwrap();
        assert!(thigh.rotation.angle_between(Quat::IDENTITY) > 0.01);
    }

    #[test]
    fn prewarm_scene_is_drawn_then_removed_once() {
        // HeroAssets나 AssetServer가 없으면 아무 일도 하지 않는다.
        for with_assets in [false, true] {
            let (mut world, _) = foot_world(with_assets);
            world.init_resource::<HeroPrewarm>();
            world.run_system_once(prewarm_hero_scene).expect("prewarm");
            assert_eq!(world.query::<&HeroPrewarmScene>().iter(&world).count(), 0);
            let state = world.resource::<HeroPrewarm>();
            assert!(state.scene.is_none());
            assert!(!state.done);
        }

        // 미리 그리는 씬이 준비되면 메시마다 NoFrustumCulling을 붙이고 재질을 조정한다.
        let (mut world, _) = foot_world(true);
        world.init_resource::<HeroPrewarm>();
        let hair = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let root = world
            .spawn((
                Name::new("hero-prewarm"),
                HeroPrewarmScene::default(),
                Transform::from_xyz(0., PREWARM_DEPTH_Y, 0.),
            ))
            .id();
        let mesh = world
            .spawn((
                Name::new("head.hair"),
                Mesh3d(Handle::default()),
                MeshMaterial3d(hair.clone()),
                ChildOf(root),
            ))
            .id();
        world.resource_mut::<HeroPrewarm>().scene = Some(root);
        world.get_mut::<HeroPrewarmScene>(root).unwrap().ready = true;

        world.run_system_once(prewarm_hero_scene).expect("prewarm");
        assert!(world.get::<NoFrustumCulling>(mesh).is_some());
        let material = world.resource::<Assets<StandardMaterial>>();
        let material = material.get(hair.id()).unwrap();
        assert_eq!(material.alpha_mode, HERO_MATERIAL_TUNING.hair_alpha);
        assert_eq!(
            material.perceptual_roughness,
            HERO_MATERIAL_TUNING.hair_roughness
        );
        assert!(world.get_mut::<HeroPrewarmScene>(root).unwrap().prepared);
        // 준비한 뒤에도 아직 지우지 않았고, 새로 만들지도 않는다.
        let prewarms = world
            .query::<&Name>()
            .iter(&world)
            .filter(|n| n.as_str() == "hero-prewarm")
            .count();
        assert_eq!(prewarms, 1);

        // 실제로 그린 프레임만큼 두었다가 지운다.
        for _ in 0..PREWARM_DRAW_FRAMES {
            world.run_system_once(prewarm_hero_scene).expect("prewarm");
        }
        assert!(world.get::<HeroPrewarmScene>(root).is_none());
        let state = world.resource::<HeroPrewarm>();
        assert!(state.done);
        assert!(state.scene.is_none());

        // 한 번 지운 뒤에는 다시 돌려도 만들지 않는다.
        world.run_system_once(prewarm_hero_scene).expect("prewarm");
        let prewarms = world
            .query::<&Name>()
            .iter(&world)
            .filter(|n| n.as_str() == "hero-prewarm")
            .count();
        assert_eq!(prewarms, 0);
    }

    #[test]
    fn despawning_the_character_leaves_no_hero_entities() {
        let (mut world, visual) = foot_world(true);
        world.run_system_once(attach_hero_models).expect("attach");
        assert_eq!(world.query::<&HeroRig>().iter(&world).count(), 1);
        world.despawn(visual);
        assert_eq!(world.query::<&HeroRig>().iter(&world).count(), 0);
        let scenes = world
            .query::<&Name>()
            .iter(&world)
            .filter(|n| n.as_str() == "hero-scene")
            .count();
        assert_eq!(scenes, 0);
    }

    #[test]
    fn character_spawned_after_update_attach_hides_shape_in_post_update() {
        use bevy::asset::{handle_internal_asset_events, AssetPlugin};
        use bevy::camera::visibility::VisibilityPlugin;
        use bevy::mesh::skinning::SkinnedMeshInverseBindposes;
        use bevy::world_serialization::WorldAsset;
        use bevy::MinimalPlugins;

        // PostUpdate의 attach와 VisibilityPropagate가 실제 플러그인 구성으로 도는 앱을 만든다.
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            VisibilityPlugin,
            HeroPlugin,
        ))
        .init_asset::<WorldAsset>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<SkinnedMeshInverseBindposes>>();
        app.finish();

        // GLB를 이미 읽은 상태를 만든다. 빈 월드 에셋을 넣고 자산 이벤트를 처리하면 읽힘 상태가 된다.
        let server = app.world().resource::<AssetServer>().clone();
        let scene = server.add(WorldAsset::new(World::new()));
        app.world_mut()
            .run_system_once(handle_internal_asset_events)
            .expect("process loaded asset");
        assert!(server.is_loaded_with_dependencies(scene.id()));
        app.insert_resource(HeroAssets { scene });

        // Update의 attach_hero_models가 먼저 지나가고, 그때는 발 캐릭터가 없다.
        app.world_mut().run_schedule(Update);
        assert_eq!(
            app.world_mut()
                .query::<&HeroRig>()
                .iter(app.world())
                .count(),
            0
        );

        // attach가 지나간 뒤에 캐릭터가 만들어진다. 다른 Update 시스템이 만든 원격 캐릭터와 같다.
        let character = app
            .world_mut()
            .run_system_once(
                |mut commands: Commands,
                 mut meshes: ResMut<Assets<Mesh>>,
                 mut materials: ResMut<Assets<StandardMaterial>>| {
                    spawn_foot_character_visual(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        Transform::IDENTITY,
                        None,
                    )
                },
            )
            .expect("spawn character");
        assert!(app.world().get::<HeroRig>(character).is_none());

        // 같은 프레임의 PostUpdate에서 가시성 전파 전에 붙어 도형이 숨는다.
        app.world_mut().run_schedule(PostUpdate);
        let world = app.world_mut();
        let rig = *world
            .get::<HeroRig>(character)
            .expect("rig attached in PostUpdate");
        assert!(!rig.is_ready());
        let shape = rig.shape_root;
        assert_eq!(world.get::<Visibility>(shape), Some(&Visibility::Hidden));
        assert!(
            !world
                .get::<InheritedVisibility>(shape)
                .expect("shape inherited visibility")
                .get(),
            "visibility propagation must see the hidden shape in the same frame"
        );
        assert_eq!(world.query::<&HeroRig>().iter(world).count(), 1);
        let scenes = world
            .query::<&Name>()
            .iter(world)
            .filter(|name| name.as_str() == "hero-scene")
            .count();
        assert_eq!(scenes, 1);

        // 다음 프레임에 Update와 PostUpdate의 두 등록이 다시 돌아도 Without<HeroRig>라 하나만 남는다.
        world.run_schedule(Update);
        world.run_schedule(PostUpdate);
        assert_eq!(world.query::<&HeroRig>().iter(world).count(), 1);
        let scenes = world
            .query::<&Name>()
            .iter(world)
            .filter(|name| name.as_str() == "hero-scene")
            .count();
        assert_eq!(scenes, 1);
    }
}
