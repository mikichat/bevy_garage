// 세단 실내 노드·등화·운전대·캘리퍼와 앉은 운전자를 플레이어 및 원격 세단에 적용하는 모듈
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_4, PI};

use bevy::prelude::*;
use bevy::world_serialization::WorldInstanceReady;
use bevy_garage_car::{Car, CarSpec, Player};
use bevy_rapier3d::prelude::Velocity;

use crate::car_lights::{
    light_channel, set_channel, signal_blink_on, CarMaterialCache, LightChannel, LightVariant,
    MotionTracker, TurnSignal,
};
use crate::driver_pose::{seated_pose, write_seated_pose, SeatedRig};
use crate::hero::{resolve_joints, HeroJoint, HeroJoints};
use crate::npc_models::subtree;

/// 운전자 GLB 계약 경로.
const DRIVER_SCENE_PATH: &str = "hero/hero.glb#Scene0";

/// 앞바퀴 조향각에 대한 운전대 배율.
pub const STEERING_WHEEL_RATIO: f32 = 12.0;
/// 운전대가 멈추는 최대 각도 (450°).
pub const STEERING_WHEEL_MAX_ANGLE: f32 = 2.5 * PI;
/// 손이 운전대를 따라가는 각도 한계 (±45°). 더 돌면 팔 길이가 모자라 손이 림에서 떨어진다.
pub const HAND_FOLLOW_LIMIT: f32 = PI / 4.0;
/// 브레이등을 켜는 입력 문턱.
const BRAKE_THRESHOLD: f32 = 0.05;
/// 원격 차가 운전 중으로 보이는 최저 속도 (m/s).
const REMOTE_DRIVER_SPEED: f32 = 0.20;
/// 원격 차가 멈춘 뒤 운전자를 남겨 두는 시간 (s).
const REMOTE_DRIVER_HOLD: f32 = 0.25;

/// 읽어 둔 앉은 운전자 씬 핸들.
#[derive(Resource, Clone)]
pub struct SedanAssets {
    pub driver: Handle<WorldAsset>,
}

impl SedanAssets {
    pub fn load(server: &AssetServer) -> Self {
        Self {
            driver: server.load(DRIVER_SCENE_PATH.to_string()),
        }
    }
}

/// 세단으로 그려야 하는 차 루트.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct SedanCabinRoot;

/// 네트워크에서 온 세단 루트 표식. 원격 상태는 속도와 자세 변화로만 추정한다.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct SedanRemote;

/// 세단 GLB 안에서 상태를 바꾸는 노드와 등화 채널.
#[derive(Component, Clone, Debug, Default)]
pub struct SedanCabin {
    pub steering: Option<SedanNode>,
    pub caliper_fl: Option<SedanNode>,
    pub caliper_fr: Option<SedanNode>,
    pub brake: Option<LightChannel>,
    pub signal_l: Option<LightChannel>,
    pub signal_r: Option<LightChannel>,
}

/// 실내 노드와 회전을 덮어쓰기 전의 rest 회전.
#[derive(Clone, Copy, Debug)]
pub struct SedanNode {
    pub entity: Entity,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
}

/// 차 하나의 운전자 씬과 관절.
#[derive(Component, Clone, Copy, Debug)]
pub struct SedanDriver {
    pub scene: Entity,
    pub joints: Option<HeroJoints>,
}

/// 운전자 씬 자체. 원격 바퀴 교체에서 제외하기 위한 표식.
#[derive(Component, Clone, Copy, Debug)]
pub struct SedanDriverScene;

/// 세단 등화·운전대 상태와 원격 움직임 추정값.
#[derive(Component, Clone, Debug)]
pub struct SedanMotion {
    motion: MotionTracker,
    wheel_input: f32,
    last_speed: f32,
    driver_hold: f32,
    applied_brake: bool,
    applied_signal_l: bool,
    applied_signal_r: bool,
}

impl Default for SedanMotion {
    fn default() -> Self {
        Self {
            motion: MotionTracker::default(),
            wheel_input: 0.,
            last_speed: 0.,
            driver_hold: 0.,
            applied_brake: false,
            applied_signal_l: false,
            applied_signal_r: false,
        }
    }
}

/// 정규 조향 입력(-1 왼쪽, +1 오른쪽)에 대한 앞바퀴 각도.
pub fn front_wheel_angle(input: f32, max_angle: f32) -> f32 {
    input.clamp(-1., 1.) * max_angle
}

/// 운전대 각도. 앞바퀴 각도의 약 12배이고 절댓값 450°를 넘지 않는다.
pub fn steering_wheel_angle(front_angle: f32) -> f32 {
    (front_angle * STEERING_WHEEL_RATIO).clamp(-STEERING_WHEEL_MAX_ANGLE, STEERING_WHEEL_MAX_ANGLE)
}

/// 운전대와 앞 캘리퍼 회전. 운전자가 볼 때 오른쪽 입력은 시계 방향이다.
pub fn cabin_rotations(input: f32, wheel_max_angle: f32) -> (Quat, Quat) {
    let front = front_wheel_angle(input, wheel_max_angle);
    let wheel = steering_wheel_angle(front);
    (Quat::from_rotation_z(wheel), Quat::from_rotation_y(-front))
}

pub struct PlayerCarPlugin;

impl Plugin for PlayerCarPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, load_sedan_assets_system)
            .add_systems(
                Update,
                (
                    install_sedan_roots_system,
                    attach_sedan_driver_system.after(install_sedan_roots_system),
                    drive_sedan_cabin_system.after(attach_sedan_driver_system),
                    drive_sedan_driver_system.after(drive_sedan_cabin_system),
                ),
            );
    }
}

fn load_sedan_assets_system(mut commands: Commands, server: Option<Res<AssetServer>>) {
    if let Some(server) = server {
        commands.insert_resource(SedanAssets::load(&server));
    }
}

/// 네트워크가 만든 원격 경주차 루트에 세단 표식을 둔다.
#[allow(clippy::type_complexity)]
fn install_sedan_roots_system(
    mut commands: Commands,
    local: Query<Entity, (Added<Player>, With<Car>, Without<SedanCabinRoot>)>,
    remote: Query<Entity, (With<SedanRemote>, Without<SedanCabinRoot>)>,
) {
    for entity in local.into_iter().chain(remote) {
        commands
            .entity(entity)
            .insert((
                SedanCabinRoot,
                SedanCabin::default(),
                SedanMotion::default(),
            ))
            .observe(on_sedan_ready);
    }
}

/// 세단 GLB가 준비되면 노드와 등화 재질을 찾아 나눠 쓰는 핸들로 바꾼다.
#[allow(clippy::too_many_arguments)]
fn on_sedan_ready(
    ready: On<WorldInstanceReady>,
    children: Query<&Children>,
    names: Query<&Name>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    transforms: Query<&Transform>,
    mut cabins: Query<&mut SedanCabin>,
    mut detail: ResMut<CarMaterialCache>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let Ok(mut cabin) = cabins.get_mut(ready.entity) else {
        return;
    };
    let mut parts: HashMap<&str, (Entity, Handle<StandardMaterial>)> = HashMap::new();
    let mut named: HashMap<&str, Entity> = HashMap::new();
    for entity in subtree(ready.entity, &children) {
        if let (Ok(name), Ok(transform)) = (names.get(entity), transforms.get(entity)) {
            named.insert(name.as_str(), entity);
            if matches!(
                name.as_str(),
                "steering_wheel" | "caliper_FL" | "caliper_FR"
            ) {
                let node = SedanNode {
                    entity,
                    rest_translation: transform.translation,
                    rest_rotation: transform.rotation,
                };
                match name.as_str() {
                    "steering_wheel" => cabin.steering = Some(node),
                    "caliper_FL" => cabin.caliper_fl = Some(node),
                    "caliper_FR" => cabin.caliper_fr = Some(node),
                    _ => {}
                }
            }
        }
        let (Ok(handle), Ok(name)) = (mesh_materials.get(entity), names.get(entity)) else {
            continue;
        };
        let material_name = name
            .as_str()
            .rsplit_once('.')
            .map(|(_, material)| material)
            .unwrap_or(name.as_str());
        if matches!(
            material_name,
            "sedan_head"
                | "sedan_tail"
                | "sedan_brake"
                | "sedan_lens_red"
                | "sedan_signal_l"
                | "sedan_signal_r"
        ) {
            parts.insert(material_name, (entity, handle.0.clone()));
        }
    }

    if let Some((entity, base)) = parts.get("sedan_head") {
        let lit = detail.variant(&mut materials, base, LightVariant::FrontDim);
        commands.entity(*entity).insert(MeshMaterial3d(lit));
    }

    let make_channel = |channel: &[&str],
                        off: LightVariant,
                        on: LightVariant,
                        detail: &mut CarMaterialCache,
                        materials: &mut Assets<StandardMaterial>,
                        commands: &mut Commands| {
        let found: Vec<_> = channel
            .iter()
            .filter_map(|name| parts.get(name).cloned())
            .collect();
        light_channel(&found, off, on, detail, materials, commands)
    };
    // 브레이크를 밟으면 후미등과 그 앞의 붉은 렌즈가 함께 밝아진다.
    cabin.brake = make_channel(
        &["sedan_brake", "sedan_tail", "sedan_lens_red"],
        LightVariant::RearDim,
        LightVariant::SedanBrake,
        &mut detail,
        &mut materials,
        &mut commands,
    );
    cabin.signal_l = make_channel(
        &["sedan_signal_l"],
        LightVariant::SignalOff,
        LightVariant::SignalOn,
        &mut detail,
        &mut materials,
        &mut commands,
    );
    cabin.signal_r = make_channel(
        &["sedan_signal_r"],
        LightVariant::SignalOff,
        LightVariant::SignalOn,
        &mut detail,
        &mut materials,
        &mut commands,
    );
}

/// 차마다 운전자 씬을 한 번만 붙인다. 내린 뒤에는 숨기고 다시 탈 때 같은 씬을 쓴다.
fn attach_sedan_driver_system(
    mut commands: Commands,
    assets: Option<Res<SedanAssets>>,
    server: Option<Res<AssetServer>>,
    roots: Query<(Entity, Option<&SedanDriver>), With<SedanCabinRoot>>,
) {
    let Some(assets) = assets else {
        return;
    };
    let loaded = server
        .as_ref()
        .is_some_and(|server| server.is_loaded_with_dependencies(assets.driver.id()));
    if !loaded {
        return;
    }
    for (root, driver) in roots {
        if driver.is_some() {
            continue;
        }
        let scene = commands
            .spawn((
                Name::new("sedan-driver"),
                WorldAssetRoot(assets.driver.clone()),
                Transform::default(),
                Visibility::Hidden,
                SedanDriverScene,
                ChildOf(root),
            ))
            .observe(on_driver_ready)
            .id();
        commands.entity(root).insert(SedanDriver {
            scene,
            joints: None,
        });
    }
}

fn on_driver_ready(
    ready: On<WorldInstanceReady>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    mut drivers: Query<&mut SedanDriver>,
) {
    let Ok(parent) = parents.get(ready.entity) else {
        return;
    };
    let Ok(mut driver) = drivers.get_mut(parent.parent()) else {
        return;
    };
    let scene = subtree(ready.entity, &children);
    let named: HashMap<&str, Entity> = scene
        .iter()
        .filter_map(|&entity| names.get(entity).ok().map(|name| (name.as_str(), entity)))
        .collect();
    driver.joints = resolve_joints(|name| {
        let &entity = named.get(name)?;
        let transform = transforms.get(entity).ok()?;
        Some(HeroJoint {
            entity,
            rest_translation: transform.translation,
            rest_rotation: transform.rotation,
        })
    });
}

/// 조향·브레이크·방향지시등 상태를 계산해 적용한다. 원격 차는 움직임만 쓴다.
#[allow(clippy::type_complexity)]
fn drive_sedan_cabin_system(
    time: Res<Time>,
    cars: Query<
        (
            &Transform,
            Option<&Car>,
            Option<&CarSpec>,
            Option<&Velocity>,
            Option<&Player>,
            Option<&SedanRemote>,
            &mut SedanCabin,
            &mut SedanMotion,
        ),
        With<SedanCabinRoot>,
    >,
    mut node_transforms: Query<&mut Transform, Without<SedanCabinRoot>>,
    mut mesh_materials: Query<&mut MeshMaterial3d<StandardMaterial>>,
) {
    let dt = time.delta_secs().min(0.1);
    if dt <= 0. {
        return;
    }
    let blink = signal_blink_on(time.elapsed_secs());
    for (transform, car, spec, velocity, player, remote, cabin, mut state) in cars {
        let (braking, turn, target_input) = if let Some(car) = car {
            (
                car.brake > BRAKE_THRESHOLD,
                if car.steering > 0.1 {
                    TurnSignal::Right
                } else if car.steering < -0.1 {
                    TurnSignal::Left
                } else {
                    TurnSignal::None
                },
                car.steering,
            )
        } else if remote.is_some() {
            let yaw = forward_yaw(&transform.rotation);
            let position = Vec2::new(transform.translation.x, transform.translation.z);
            let (braking, turn) = state.motion.observe_remote(position, yaw, dt);
            let target = match turn {
                TurnSignal::Left => -1.,
                TurnSignal::Right => 1.,
                TurnSignal::None => 0.,
            };
            (braking, turn, target)
        } else {
            (false, TurnSignal::None, 0.)
        };
        state.last_speed = if remote.is_some() {
            state.motion.speed
        } else {
            velocity
                .map(|velocity| Vec2::new(velocity.linear.x, velocity.linear.z).length())
                .unwrap_or(state.last_speed)
        };
        state.driver_hold = if state.last_speed > REMOTE_DRIVER_SPEED {
            REMOTE_DRIVER_HOLD
        } else {
            (state.driver_hold - dt).max(0.)
        };
        let ease = (dt * 8.).min(1.);
        state.wheel_input += (target_input - state.wheel_input) * ease;
        if target_input.abs() < 1e-4 && state.wheel_input.abs() < 1e-4 {
            state.wheel_input = 0.;
        }

        if braking != state.applied_brake {
            if let Some(brake) = cabin.brake.as_ref() {
                set_channel(brake, braking, &mut mesh_materials);
            }
            state.applied_brake = braking;
        }
        let signal_l = turn == TurnSignal::Left && blink;
        if signal_l != state.applied_signal_l {
            if let Some(signal) = cabin.signal_l.as_ref() {
                set_channel(signal, signal_l, &mut mesh_materials);
            }
            state.applied_signal_l = signal_l;
        }
        let signal_r = turn == TurnSignal::Right && blink;
        if signal_r != state.applied_signal_r {
            if let Some(signal) = cabin.signal_r.as_ref() {
                set_channel(signal, signal_r, &mut mesh_materials);
            }
            state.applied_signal_r = signal_r;
        }

        let max_angle = spec.map_or(FRAC_PI_4, |spec| spec.wheel_max_angle);
        let (wheel_rotation, caliper_rotation) = cabin_rotations(state.wheel_input, max_angle);
        if let Some(node) = cabin.steering.as_ref() {
            if let Ok(mut transform) = node_transforms.get_mut(node.entity) {
                transform.rotation = node.rest_rotation * wheel_rotation;
            }
        }
        for node in [cabin.caliper_fl.as_ref(), cabin.caliper_fr.as_ref()]
            .into_iter()
            .flatten()
        {
            if let Ok(mut transform) = node_transforms.get_mut(node.entity) {
                transform.rotation = node.rest_rotation * caliper_rotation;
            }
        }

        let _occupied = player.is_some() || (remote.is_some() && state.driver_hold > 0.);
        if player.is_none() && !remote.is_some() {
            state.driver_hold = 0.;
        }
    }
}

fn forward_yaw(rotation: &Quat) -> f32 {
    let forward = *rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

/// 앉은 운전자 자세를 쓰고, 타고 있거나 최근에 움직인 원격 차에서만 보인다.
#[allow(clippy::type_complexity)]
fn drive_sedan_driver_system(
    roots: Query<
        (
            Option<&Player>,
            Option<&SedanRemote>,
            &SedanCabin,
            &SedanMotion,
            &SedanDriver,
        ),
        With<SedanCabinRoot>,
    >,
    mut scene_visibility: Query<&mut Visibility>,
    mut transforms: Query<&mut Transform>,
) {
    for (player, remote, cabin, state, driver) in &roots {
        let occupied = player.is_some() || (remote.is_some() && state.driver_hold > 0.);
        let target = if occupied {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if let Ok(mut visibility) = scene_visibility.get_mut(driver.scene) {
            if *visibility != target {
                *visibility = target;
            }
        }
        if let Some(joints) = driver.joints {
            let Some(steering) = cabin.steering.as_ref() else {
                continue;
            };
            let Some(rig) = SeatedRig::from_joints(&joints) else {
                continue;
            };
            let turn = steering_wheel_angle(front_wheel_angle(state.wheel_input, FRAC_PI_4))
                .clamp(-HAND_FOLLOW_LIMIT, HAND_FOLLOW_LIMIT);
            let wheel = Transform::from_translation(steering.rest_translation)
                .with_rotation(steering.rest_rotation);
            let pose = seated_pose(&rig, &wheel, turn);
            if let Ok(mut root) = transforms.get_mut(driver.scene) {
                *root = pose.root;
            }
            write_seated_pose(&joints, &mut transforms, &pose);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car_lights::LightPart;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    #[test]
    fn steering_wheel_turns_clockwise_to_the_right_and_clamps() {
        let (wheel, _) = cabin_rotations(1., FRAC_PI_4);
        let rim = wheel * Vec3::X;
        // 운전자 기준 +X는 왼쪽이므로 왼쪽 림이 위로 올라가면 시계 방향이다.
        assert!(rim.y > 0., "right must turn clockwise: {rim:?}");
        assert!((steering_wheel_angle(FRAC_PI_4) - STEERING_WHEEL_MAX_ANGLE).abs() < 1e-4);
        assert!((steering_wheel_angle(-FRAC_PI_4) + STEERING_WHEEL_MAX_ANGLE).abs() < 1e-4);
    }

    #[test]
    fn calipers_yaw_with_the_front_wheel_without_roll() {
        let (_, caliper) = cabin_rotations(-1., FRAC_PI_4);
        let (yaw, pitch, roll) = caliper.to_euler(EulerRot::YXZ);
        assert!(yaw > 0.5, "left steering yaw {yaw}");
        assert!(pitch.abs() < 1e-6 && roll.abs() < 1e-6);
        assert!((caliper * Vec3::Z).x > 0.);
    }

    #[test]
    fn hands_stay_within_the_follow_limit() {
        for input in [-1., -0.5, 0., 0.5, 1.] {
            let followed = steering_wheel_angle(front_wheel_angle(input, FRAC_PI_4))
                .clamp(-HAND_FOLLOW_LIMIT, HAND_FOLLOW_LIMIT);
            assert!(followed.abs() <= HAND_FOLLOW_LIMIT + 1e-5);
        }
    }

    fn material(app: &mut App, color: &str) -> Handle<StandardMaterial> {
        app.world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Srgba::hex(color).expect("test colour is valid").into(),
                ..default()
            })
    }

    fn cabin_app(
        brake: f32,
        steering: f32,
    ) -> (App, Entity, Entity, Entity, Handle<StandardMaterial>) {
        let mut app = App::new();
        app.add_plugins(bevy::time::TimePlugin)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
                1. / 60.,
            )))
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Update, drive_sedan_cabin_system);
        let base = material(&mut app, "808080");
        let mut cache = CarMaterialCache::default();
        let (rear_dim, rear_bright, signal_off, signal_on) = {
            let mut assets = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
            (
                cache.variant(&mut assets, &base, LightVariant::RearDim),
                cache.variant(&mut assets, &base, LightVariant::RearBright),
                cache.variant(&mut assets, &base, LightVariant::SignalOff),
                cache.variant(&mut assets, &base, LightVariant::SignalOn),
            )
        };
        let brake_entity = app.world_mut().spawn(MeshMaterial3d(rear_dim.clone())).id();
        let signal_entity = app
            .world_mut()
            .spawn(MeshMaterial3d(signal_off.clone()))
            .id();
        let wheel = app.world_mut().spawn(Transform::IDENTITY).id();
        let caliper = app.world_mut().spawn(Transform::IDENTITY).id();
        let brake_light = LightChannel {
            parts: vec![LightPart {
                entity: brake_entity,
                off: rear_dim,
                on: rear_bright,
            }],
        };
        let signal_l = LightChannel {
            parts: vec![LightPart {
                entity: signal_entity,
                off: signal_off,
                on: signal_on,
            }],
        };
        let root = app
            .world_mut()
            .spawn((
                Transform::IDENTITY,
                SedanCabinRoot,
                Player,
                Car {
                    brake,
                    steering,
                    ..default()
                },
                CarSpec::default(),
                Velocity::linear(Vec3::Z),
                SedanCabin {
                    steering: Some(SedanNode {
                        entity: wheel,
                        rest_translation: Vec3::new(0.370, 0.420, 0.160),
                        rest_rotation: Quat::IDENTITY,
                    }),
                    caliper_fl: Some(SedanNode {
                        entity: caliper,
                        rest_translation: Vec3::ZERO,
                        rest_rotation: Quat::IDENTITY,
                    }),
                    brake: Some(brake_light),
                    signal_l: Some(signal_l),
                    ..default()
                },
                SedanMotion::default(),
            ))
            .id();
        (app, root, brake_entity, signal_entity, base)
    }

    #[test]
    fn brake_and_signal_materials_follow_the_pedal_and_blink() {
        let (mut app, root, brake_mesh, signal_mesh, _base) = cabin_app(1., -1.);
        // 첫 update는 TimePlugin 초기화 프레임일 수 있다. 입력 프레임부터 검사한다.
        app.update();
        app.world_mut()
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
                2. / 60.,
            )));
        app.update();

        let cabin = app.world().get::<SedanCabin>(root).unwrap();
        let brake_on = cabin.brake.as_ref().unwrap().parts[0].on.clone();
        let signal_on = cabin.signal_l.as_ref().unwrap().parts[0].on.clone();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(brake_mesh)
                .unwrap()
                .0
                .id(),
            brake_on.id()
        );
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(signal_mesh)
                .unwrap()
                .0
                .id(),
            signal_on.id()
        );

        app.world_mut()
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
                0.36,
            )));
        {
            let mut car = app.world_mut().get_mut::<Car>(root).unwrap();
            car.brake = 0.;
            car.steering = 0.;
        }
        app.update();

        let cabin = app.world().get::<SedanCabin>(root).unwrap();
        let brake_off = cabin.brake.as_ref().unwrap().parts[0].off.clone();
        let signal_off = cabin.signal_l.as_ref().unwrap().parts[0].off.clone();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(signal_mesh)
                .unwrap()
                .0
                .id(),
            signal_off.id()
        );
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(brake_mesh)
                .unwrap()
                .0
                .id(),
            brake_off.id()
        );
    }

    #[test]
    fn driver_visibility_follows_local_occupancy() {
        let mut app = App::new();
        app.add_systems(Update, drive_sedan_driver_system);
        let scene = app.world_mut().spawn(Visibility::Hidden).id();
        let root = app
            .world_mut()
            .spawn((
                SedanCabinRoot,
                SedanCabin::default(),
                SedanMotion::default(),
                SedanDriver {
                    scene,
                    joints: None,
                },
            ))
            .id();
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(scene).unwrap(),
            Visibility::Hidden
        );
        app.world_mut().entity_mut(root).insert(Player);
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(scene).unwrap(),
            Visibility::Inherited
        );
        app.world_mut().entity_mut(root).remove::<Player>();
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(scene).unwrap(),
            Visibility::Hidden
        );
    }
}
