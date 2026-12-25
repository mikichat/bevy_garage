// 실사 주캐릭터 GLB를 도보 플레이어 도형 자리에 붙이고, 걸음 상태로 관절 자세를 계산하는 모듈
use bevy::{prelude::*, world_serialization::WorldInstanceReady};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use crate::npc_models::subtree;
use crate::player::{player_on_foot_system, FootAnimation, FootRig, STRIDE_RUN, STRIDE_WALK};

/// 주캐릭터 GLB 경로. 파일이 없거나 아직 읽는 중이면 도형 모델이 그대로 보인다.
pub const HERO_SCENE: &str = "hero/hero.glb#Scene0";
/// 캡슐 중심에서 발바닥까지 거리 (m). GLB 원점은 두 발바닥 가운데다.
const FEET_BELOW_CENTER: f32 = 0.9;
/// 발바닥에서 발목 관절까지 높이 (m). 발 모양을 따로 읽지 않는 기본값.
const ANKLE_HEIGHT: f32 = 0.08;
/// 발목 앞쪽(발끝)과 뒤쪽(뒤꿈치)까지 길이 (m).
const TOE_LENGTH: f32 = 0.12;
const HEEL_LENGTH: f32 = 0.05;
/// 디딜 때의 발 각도(뒤꿈치 먼저, 발끝이 들림)와 뗄 때의 각도(발끝으로 밂). 양수는 발끝이 내려감 (rad).
const HEEL_STRIKE_PITCH: f32 = -0.15;
const TOE_OFF_PITCH: f32 = 0.15;
/// 흔드는 다리의 무릎 굽힘 (rad). 뛸 때 더 굽는다.
const KNEE_BEND_WALK: f32 = 1.0;
const KNEE_BEND_RUN_EXTRA: f32 = 0.6;
/// 팔 흔들림 진폭 (rad). 걷기와 뛰기.
const ARM_SWING_WALK: f32 = 0.30;
const ARM_SWING_RUN: f32 = 0.80;
/// 팔꿈치 굽힘 (rad). 가만히, 걸을 때, 뛸 때 순서.
const ELBOW_IDLE: f32 = 0.12;
const ELBOW_WALK: f32 = 0.30;
const ELBOW_RUN: f32 = 1.40;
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

/// 주캐릭터 자세 입력. 도보 캐릭터는 `FootAnimation`에서, 원격 플레이어는 `RemoteFootAnim`에서 값을 옮긴다.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct HeroGait {
    /// 걸음 위상 (rad). 한 걸음이 한 바퀴다.
    pub phase: f32,
    /// 걸음 진폭 (0은 가만히, 1은 걷기 전체).
    pub blend: f32,
    /// 걷기(0)에서 뛰기(1)까지.
    pub run_blend: f32,
    /// 공중 자세 (0은 땅, 1은 점프 자세).
    pub air_blend: f32,
    /// 걸음 방향. 앞으로 +1, 뒤로 -1.
    pub dir: f32,
    /// 마지막으로 관측한 위치. 걸음 방향을 정할 때 쓴다.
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

    pub fn set_gait(&mut self, phase: f32, blend: f32, run_blend: f32, air_blend: f32) {
        self.phase = phase;
        self.blend = blend;
        self.run_blend = run_blend;
        self.air_blend = air_blend;
    }

    /// 위치 변화로 걸음 방향을 정한다. 멈추거나 옆으로만 움직이면 이전 방향을 둔다.
    pub fn observe_motion(&mut self, position: Vec3, rotation: Quat) {
        let delta = Vec2::new(
            position.x - self.last_position.x,
            position.z - self.last_position.z,
        );
        self.last_position = position;
        let forward = rotation * Vec3::Z;
        let along = delta.dot(Vec2::new(forward.x, forward.z));
        if along.abs() > 1e-5 {
            self.dir = along.signum();
        }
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
    pub toe: f32,
    pub heel: f32,
}

impl HeroDims {
    /// 허벅지 길이와 엉덩이 높이에서 정강이 길이를 구한다.
    pub fn new(thigh: f32, hip_height: f32) -> Self {
        Self {
            thigh,
            shin: hip_height - thigh - ANKLE_HEIGHT,
            hip_height,
            ankle_height: ANKLE_HEIGHT,
            toe: TOE_LENGTH,
            heel: HEEL_LENGTH,
        }
    }
}

impl Default for HeroDims {
    fn default() -> Self {
        Self::new(0.44, 0.96)
    }
}

/// 발목에서 가장 낮은 발바닥 점까지 아래 거리 (m). 발 각도 `pitch`에서.
fn sole_drop(d: &HeroDims, pitch: f32) -> f32 {
    d.ankle_height * pitch.cos() + (d.toe * pitch.sin()).max(-d.heel * pitch.sin())
}

/// 같은 점의 앞뒤 위치 (m, 발목 기준, 양수는 앞).
fn sole_fwd(d: &HeroDims, pitch: f32) -> f32 {
    if pitch >= 0. {
        -d.ankle_height * pitch.sin() + d.toe * pitch.cos()
    } else {
        -d.ankle_height * pitch.sin() - d.heel * pitch.cos()
    }
}

/// 한 다리의 걸음 상태. 값은 blend를 적용한 뒤의 것이다.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LegStep {
    /// 발목의 앞뒤 위치 (골반 기준, m, 양수는 앞).
    ankle_fwd: f32,
    /// 발 각도 (rad, 발끝이 내려가면 양수).
    pitch: f32,
    /// 무릎 굽힘 (rad).
    knee: f32,
}

/// 다리 한쪽의 걸음 상태. `p`는 이 다리의 위상이다. 0..PI는 디딤이고 PI..TAU는 흔들기다.
/// 디딤 동안 발끝 접지점은 땅에 고정된다. 몸이 `stride / 2`만큼 나아가는 동안 발목이 같은 거리만큼 뒤로 간다.
fn leg_step(p: f32, stride: f32, dir: f32, run_blend: f32, d: &HeroDims) -> LegStep {
    let p = p.rem_euclid(TAU);
    let quarter = stride * 0.25;
    let heel_contact = sole_fwd(d, HEEL_STRIKE_PITCH);
    let toe_contact = sole_fwd(d, TOE_OFF_PITCH);
    // 발끝 접지점 위치를 발목 기준으로 뺀 값. 앞뒤 한계가 발목 위치에 대해 대칭이 되도록 가운데 값을 쓴다.
    let mid = 0.5 * (heel_contact + toe_contact);
    if p < PI {
        let u = p / PI;
        let pitch = HEEL_STRIKE_PITCH + (TOE_OFF_PITCH - HEEL_STRIKE_PITCH) * u;
        let ankle_fwd = dir * (quarter - stride * p / TAU) + mid - sole_fwd(d, pitch);
        LegStep {
            ankle_fwd,
            pitch,
            knee: 0.,
        }
    } else {
        let q = (p - PI) / PI;
        let back = dir * (quarter - stride * 0.5) + mid - toe_contact;
        let front = dir * quarter + mid - heel_contact;
        let ease = 0.5 - 0.5 * (PI * q).cos();
        LegStep {
            ankle_fwd: back + (front - back) * ease,
            pitch: TOE_OFF_PITCH + (HEEL_STRIKE_PITCH - TOE_OFF_PITCH) * ease,
            // 무릎은 흔들기 초반에 빨리 굽어야 뒤꿈치가 닿는 쪽 다리와 높이가 맞는다.
            knee: (KNEE_BEND_WALK + KNEE_BEND_RUN_EXTRA * run_blend) * (PI * q).sin().sqrt(),
        }
    }
}

/// 엉덩이 굽힘 각 (rad). 발목이 앞이면 음수다. 무릎이 굽으면 허벅지를 조금 더 앞으로 든다.
fn hip_angle(step: &LegStep, d: &HeroDims) -> f32 {
    let reach = (step.ankle_fwd / (d.thigh + d.shin)).clamp(-1., 1.);
    -reach.asin() - 0.5 * step.knee
}

/// 다리 한쪽이 바닥에 닿을 때 엉덩이 관절의 높이 (m). 허벅지, 정강이, 발바닥 아래 거리의 합이다.
fn leg_support(step: &LegStep, hip: f32, d: &HeroDims) -> f32 {
    d.thigh * hip.cos() + d.shin * (hip + step.knee).cos() + sole_drop(d, step.pitch)
}

/// 두 다리의 걸음 상태, 엉덩이 각, 디딘 높이에 맞춘 골반 높이 변화.
#[derive(Clone, Copy, Debug)]
struct GaitLegs {
    left: LegStep,
    right: LegStep,
    hip_l: f32,
    hip_r: f32,
    /// 가장 낮은 발바닥이 땅에 닿도록 하는 골반 높이 변화 (m, 음수는 내려감).
    ground_dy: f32,
}

fn gait_legs(gait: &HeroGait, d: &HeroDims) -> GaitLegs {
    let blend = gait.blend.clamp(0., 1.);
    let run = gait.run_blend.clamp(0., 1.);
    let stride = STRIDE_WALK + (STRIDE_RUN - STRIDE_WALK) * run;
    let scale = |s: LegStep| LegStep {
        ankle_fwd: s.ankle_fwd * blend,
        pitch: s.pitch * blend,
        knee: s.knee * blend,
    };
    let left = scale(leg_step(gait.phase, stride, gait.dir, run, d));
    let right = scale(leg_step(gait.phase + PI, stride, gait.dir, run, d));
    let hip_l = hip_angle(&left, d);
    let hip_r = hip_angle(&right, d);
    // 두 발 중 더 낮은 쪽이 땅에 닿아야 하므로, 지지 높이의 큰 값으로 골반을 정한다.
    let support = leg_support(&left, hip_l, d).max(leg_support(&right, hip_r, d));
    GaitLegs {
        left,
        right,
        hip_l,
        hip_r,
        ground_dy: support - d.hip_height,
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
    pub upper_arm_r: f32,
    pub lower_arm_r: f32,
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
    let stride = STRIDE_WALK + (STRIDE_RUN - STRIDE_WALK) * run;
    let quarter = stride * 0.25;
    // 공중에서는 골반이 떨어져도 된다. 땅 기준 높이를 공중 비율만큼 푼다.
    let pelvis_dy = legs.ground_dy * (1. - air);
    let mix = |walk: f32, air_value: f32| walk + (air_value - walk) * air;

    let arm_amp = ARM_SWING_WALK + (ARM_SWING_RUN - ARM_SWING_WALK) * run;
    let elbow =
        -(ELBOW_IDLE + (ELBOW_WALK - ELBOW_IDLE) * blend + (ELBOW_RUN - ELBOW_WALK) * run * blend);
    // 팔은 같은 쪽 다리와 반대로 흔든다. 양수 X 회전이 팔을 뒤로 민다.
    let arm_l = arm_amp * legs.left.ankle_fwd / quarter;
    let arm_r = arm_amp * legs.right.ankle_fwd / quarter;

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

    let ankle_l = legs.left.pitch - (legs.hip_l + legs.left.knee);
    let ankle_r = legs.right.pitch - (legs.hip_r + legs.right.knee);
    let air_ankle = AIR_FOOT_PITCH - (AIR_HIP + AIR_KNEE);
    HeroPose {
        pelvis_dy,
        pelvis,
        spine,
        head,
        upper_arm_l: mix(arm_l, AIR_ARM),
        lower_arm_l: mix(elbow, AIR_ELBOW),
        upper_arm_r: mix(arm_r, AIR_ARM),
        lower_arm_r: mix(elbow, AIR_ELBOW),
        upper_leg_l: mix(legs.hip_l, AIR_HIP),
        lower_leg_l: mix(legs.left.knee, AIR_KNEE),
        foot_l: mix(ankle_l, air_ankle),
        upper_leg_r: mix(legs.hip_r, AIR_HIP),
        lower_leg_r: mix(legs.right.knee, AIR_KNEE),
        foot_r: mix(ankle_r, air_ankle),
    }
}

/// 씬 안의 관절 하나. 엔티티와 기본 로컬 변환을 담는다.
#[derive(Clone, Copy, Debug)]
pub struct HeroJoint {
    entity: Entity,
    rest_translation: Vec3,
    rest_rotation: Quat,
}

/// 주캐릭터 관절 묶음. 골반과 두 다리(위, 아래)가 있어야 만들어진다.
/// 목, 척추, 머리, 팔, 발이 없으면 그 관절만 움직이지 않는다.
#[derive(Clone, Copy, Debug)]
pub struct HeroJoints {
    dims: HeroDims,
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
    foot_l: Option<HeroJoint>,
    foot_r: Option<HeroJoint>,
}

/// 관절 이름으로 묶음을 만든다. 골반이나 다리가 없거나 치수가 맞지 않으면 None.
fn resolve_joints(find: impl Fn(&str) -> Option<HeroJoint>) -> Option<HeroJoints> {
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

impl HeroJoints {
    fn write_pose(&self, transforms: &mut Query<&mut Transform>, pose: &HeroPose) {
        write_joint(transforms, &self.pelvis, pose.pelvis, pose.pelvis_dy);
        let optional = [(self.spine, pose.spine), (self.head, pose.head)];
        for (joint, rotation) in optional {
            if let Some(joint) = joint {
                write_joint(transforms, &joint, rotation, 0.);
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

/// 주캐릭터 재질 조정값. GLB 재질은 그대로 쓰고, 알파 방식과 피부 반사는 여기서만 고친다.
#[derive(Clone, Copy, Debug)]
pub struct HeroMaterialTuning {
    /// 머리카락 알파 방식. 카드 가장자리를 자르는 MASK가 기본이다.
    pub hair_alpha: AlphaMode,
    /// 속눈썹 알파 방식.
    pub eyelash_alpha: AlphaMode,
    /// 피부 반사 값 (0..1). 기본 재질은 0.5다.
    pub skin_reflectance: f32,
}

pub const HERO_MATERIAL_TUNING: HeroMaterialTuning = HeroMaterialTuning {
    hair_alpha: AlphaMode::Mask(0.5),
    eyelash_alpha: AlphaMode::Mask(0.5),
    skin_reflectance: 0.35,
};

fn tune_material(tuning: &HeroMaterialTuning, name: &str, material: &mut StandardMaterial) {
    match name {
        "hair" => material.alpha_mode = tuning.hair_alpha,
        "eyelashes" => material.alpha_mode = tuning.eyelash_alpha,
        "skin" => material.reflectance = tuning.skin_reflectance,
        _ => {}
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
    }
    for &entity in &scene {
        let (Ok(name), Ok(handle)) = (names.get(entity), mesh_materials.get(entity)) else {
            continue;
        };
        if let Some(mut material) = materials.get_mut(handle.0.id()) {
            tune_material(&HERO_MATERIAL_TUNING, name.as_str(), &mut material);
        }
    }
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
    feet: Query<(Entity, &FootRig, &Transform), Without<HeroRig>>,
) {
    let Some(assets) = assets else {
        return;
    };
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
        commands.entity(entity).insert((
            HeroRig {
                shape_root: rig.visual_root,
                joints: None,
            },
            HeroGait::new(transform.translation),
        ));
    }
}

/// 도보 캐릭터의 `FootAnimation` 값을 주캐릭터 입력으로 옮긴다.
fn sync_local_hero_gait(mut feet: Query<(&FootAnimation, &Transform, &mut HeroGait)>) {
    for (anim, transform, mut gait) in &mut feet {
        gait.set_gait(anim.phase, anim.blend, anim.run_blend, anim.air_blend);
        gait.observe_motion(transform.translation, transform.rotation);
    }
}

/// 관절이 준비된 주캐릭터에 자세를 쓰고 도형을 숨긴다. 준비되지 않으면 도형이 그대로 보인다.
fn drive_hero_models(
    time: Res<Time>,
    mut heroes: Query<(&mut HeroRig, &HeroGait)>,
    mut transforms: Query<&mut Transform>,
    mut visibility: Query<&mut Visibility>,
) {
    let t = time.elapsed_secs();
    for (rig, gait) in &mut heroes {
        let Some(joints) = rig.joints else {
            continue;
        };
        let pose = hero_pose(gait, &joints.dims, t);
        joints.write_pose(&mut transforms, &pose);
        set_visible(&mut visibility, rig.shape_root, false);
    }
}

pub struct HeroPlugin;

impl Plugin for HeroPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, load_hero_assets).add_systems(
            Update,
            (
                attach_hero_models,
                sync_local_hero_gait.after(player_on_foot_system),
                drive_hero_models
                    .after(attach_hero_models)
                    .after(sync_local_hero_gait),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::spawn_foot_character_visual;
    use bevy::ecs::system::RunSystemOnce;

    /// 시험용 보행 속도 (m/s)와 프레임 간격 (s).
    const TEST_SPEED: f32 = 4.0;
    const TEST_DT: f32 = 1.0 / 120.0;
    /// 디딤 중 발끝 접지점의 허용 미끄러짐 (m/s).
    const SLIP_LIMIT: f32 = 0.01;

    fn walking(phase: f32) -> HeroGait {
        let mut gait = HeroGait::new(Vec3::ZERO);
        gait.set_gait(phase, 1., 0., 0.);
        gait
    }

    /// 발바닥 높이 (땅 기준). 엉덩이 관절 높이에서 지지 거리를 뺀다.
    fn sole_height(leg: &LegStep, hip: f32, dy: f32, d: &HeroDims) -> f32 {
        (d.hip_height + dy) - leg_support(leg, hip, d)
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
    fn planted_sole_never_sinks_and_one_sole_touches() {
        let d = HeroDims::default();
        for run in [0., 1.] {
            for step in 0..720 {
                let mut gait = walking(step as f32 * TAU / 720.);
                gait.run_blend = run;
                let legs = gait_legs(&gait, &d);
                let hl = sole_height(&legs.left, legs.hip_l, legs.ground_dy, &d);
                let hr = sole_height(&legs.right, legs.hip_r, legs.ground_dy, &d);
                assert!(
                    hl >= -1e-5 && hr >= -1e-5,
                    "sinks: {hl} {hr} at step {step}"
                );
                assert!(hl.min(hr) <= 1e-5, "both feet float at step {step}");
            }
        }
    }

    #[test]
    fn stance_foot_stays_on_ground() {
        let d = HeroDims::default();
        // 두 발이 함께 닿는 양 끝 구간은 발끝과 뒤꿈치 높이 차만큼 떠도 된다.
        for step in 1..99 {
            let u = step as f32 / 100.;
            let legs = gait_legs(&walking(u * PI), &d);
            let h = sole_height(&legs.left, legs.hip_l, legs.ground_dy, &d);
            let limit = if (0.15..=0.85).contains(&u) {
                0.015
            } else {
                0.025
            };
            assert!(h.abs() < limit, "stance sole floats {h} at u {u}");
        }
    }

    #[test]
    fn stance_contact_point_does_not_slide() {
        let d = HeroDims::default();
        let stride = STRIDE_WALK;
        // 몸은 일정 속도로 가고, 위상은 이동 거리에 따라 늘어난다.
        let contact = |t: f32, phase_offset: f32| {
            let travelled = TEST_SPEED * t;
            let phase = (travelled * TAU / stride + phase_offset).rem_euclid(TAU);
            let leg = leg_step(phase, stride, 1., 0., &d);
            (phase, travelled + leg.ankle_fwd + sole_fwd(&d, leg.pitch))
        };
        for phase_offset in [0., PI] {
            let mut worst: f32 = 0.;
            for i in 0..600 {
                let t0 = i as f32 * TEST_DT;
                let (p0, c0) = contact(t0, phase_offset);
                let (p1, c1) = contact(t0 + TEST_DT, phase_offset);
                if p0 < PI && p1 < PI && p1 > p0 {
                    worst = worst.max(((c1 - c0) / TEST_DT).abs());
                }
            }
            assert!(
                worst < SLIP_LIMIT,
                "slip {worst} m/s with offset {phase_offset}"
            );
        }
    }

    #[test]
    fn heel_lands_first_then_toe_pushes() {
        let d = HeroDims::default();
        let early = leg_step(0.02 * PI, STRIDE_WALK, 1., 0., &d);
        let late = leg_step(0.98 * PI, STRIDE_WALK, 1., 0., &d);
        assert!(early.pitch < 0., "heel should be lower at contact");
        assert!(late.pitch > 0., "toe should push at toe-off");
    }

    #[test]
    fn arms_swing_opposite_their_own_leg() {
        let d = HeroDims::default();
        for step in 1..99 {
            let phase = step as f32 / 100. * TAU;
            let gait = walking(phase);
            let legs = gait_legs(&gait, &d);
            let pose = hero_pose(&gait, &d, 0.);
            if legs.left.knee == 0. && legs.left.ankle_fwd.abs() > 0.05 {
                assert!(pose.upper_arm_l * pose.upper_leg_l <= 0., "left at {phase}");
            }
            if legs.right.knee == 0. && legs.right.ankle_fwd.abs() > 0.05 {
                assert!(
                    pose.upper_arm_r * pose.upper_leg_r <= 0.,
                    "right at {phase}"
                );
            }
        }
    }

    #[test]
    fn running_leans_forward_and_bends_elbows_more() {
        let d = HeroDims::default();
        let walk = hero_pose(&walking(0.), &d, 0.);
        let mut run_gait = walking(0.);
        run_gait.run_blend = 1.;
        let run = hero_pose(&run_gait, &d, 0.);
        assert!((run.spine * Vec3::Y).z > (walk.spine * Vec3::Y).z + 0.1);
        assert!(run.lower_arm_l < walk.lower_arm_l - 0.5);
        assert!(run.lower_arm_r < walk.lower_arm_r - 0.5);
    }

    #[test]
    fn pelvis_turns_against_upper_body() {
        let d = HeroDims::default();
        let pose = hero_pose(&walking(PI / 2.), &d, 0.);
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
        let mut gait = walking(PI / 2.);
        gait.run_blend = 1.;
        let pose = hero_pose(&gait, &d, 0.);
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
        let mut gait = walking(1.);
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

    fn joint(world: &mut World, translation: Vec3) -> HeroJoint {
        HeroJoint {
            entity: world.spawn(Transform::from_translation(translation)).id(),
            rest_translation: translation,
            rest_rotation: Quat::IDENTITY,
        }
    }

    /// 시험용 최소 골격: 골반과 두 다리만 있다.
    fn legs_only(world: &mut World) -> HashMap<&'static str, HeroJoint> {
        let mut joints = HashMap::new();
        joints.insert("pelvis", joint(world, Vec3::new(0., 1.0, 0.)));
        joints.insert("upper_leg_L", joint(world, Vec3::new(0.1, -0.04, 0.)));
        joints.insert("lower_leg_L", joint(world, Vec3::new(0.1, -0.44, 0.)));
        joints.insert("upper_leg_R", joint(world, Vec3::new(-0.1, -0.04, 0.)));
        joints.insert("lower_leg_R", joint(world, Vec3::new(-0.1, -0.44, 0.)));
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
        assert!((joints.dims.thigh - 0.44).abs() < 1e-5);
        assert!((joints.dims.shin - 0.44).abs() < 1e-5);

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

        // 자원이 있어도 아직 읽는 중이면 도형이 남는다.
        let (mut world, visual) = foot_world(true);
        world.run_system_once(attach_hero_models).expect("attach");
        world.run_system_once(drive_hero_models).expect("drive");
        assert!(world.get::<HeroRig>(visual).is_some());
        assert_eq!(shape_visibility(&world, visual), Visibility::Inherited);

        // 관절이 준비되면 도형이 숨고 주캐릭터 자세가 쓰인다.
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
}
