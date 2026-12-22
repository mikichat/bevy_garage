// 자동차 GLB 재질 이름별(도색·유리·트림·등화) 재질 처리와 브레이크등·방향지시등 상태 갱신을 담당하는 모듈
use bevy::asset::AssetId;
use bevy::prelude::*;
use bevy_garage_car::Car;
use std::collections::HashMap;

use crate::npc_models::{subtree, CarPaintCache};
use crate::{NpcCar, NpcCarPose, VehicleKind, BODY_COLORS};

/// Material names the car GLB splits its parts into (contract with the model builder).
pub const CAR_PAINT_MATERIAL: &str = "car_paint";
pub const CAR_GLASS_MATERIAL: &str = "car_glass";
pub const CAR_TRIM_MATERIAL: &str = "car_trim";
pub const CAR_LIGHT_FRONT_MATERIAL: &str = "car_light_front";
pub const CAR_LIGHT_REAR_MATERIAL: &str = "car_light_rear";
pub const CAR_SIGNAL_L_MATERIAL: &str = "car_signal_l";
pub const CAR_SIGNAL_R_MATERIAL: &str = "car_signal_r";
pub const WHEEL_MATERIAL: &str = "wheel";

/// Cars farther than this horizontal distance from every camera skip light updates.
pub const LIGHT_UPDATE_RANGE: f32 = 90.0;

/// Seconds one half of a turn-signal blink lasts (~1.4 Hz full cycle).
pub const SIGNAL_HALF_PERIOD: f32 = 0.35;

/// Light glass tint (sRGB hex): the photo texture shows through, dimmed.
const GLASS_COLOR: &str = "b4b4b4";
const GLASS_ROUGHNESS: f32 = 0.4;
const GLASS_METALLIC: f32 = 0.0;
const GLASS_REFLECTANCE: f32 = 1.0;

/// Near-white trim tint (sRGB hex): the photo texture shows through, plate stays bright.
const TRIM_COLOR: &str = "f2f2f2";
const TRIM_ROUGHNESS: f32 = 0.7;
const TRIM_METALLIC: f32 = 0.0;
const TRIM_REFLECTANCE: f32 = 0.25;

/// Emissive values (linear RGB, HDR; no light sources are added).
const FRONT_EMISSIVE: LinearRgba = LinearRgba::rgb(0.35, 0.32, 0.26);
const REAR_DIM_EMISSIVE: LinearRgba = LinearRgba::rgb(0.12, 0.012, 0.008);
const REAR_BRIGHT_EMISSIVE: LinearRgba = LinearRgba::rgb(3.2, 0.16, 0.08);
const SIGNAL_ON_EMISSIVE: LinearRgba = LinearRgba::rgb(3.0, 1.15, 0.06);
/// Lit turn-signal lens colour (sRGB hex). Off keeps the photo pattern of the lens.
const SIGNAL_ON_COLOR: &str = "ff8c1f";
const SIGNAL_OFF_EMISSIVE: LinearRgba = LinearRgba::BLACK;

/// Physical player pedal thresholds.
const BRAKE_PEDAL_THRESHOLD: f32 = 0.05;
const STEER_THRESHOLD: f32 = 0.1;

/// Inferred-braking thresholds for NPCs, puppets and remote vehicles.
const SPEED_SMOOTH_TAU: f32 = 0.05;
const SPEED_WINDOW_SECS: f32 = 0.18;
const BRAKE_DROP: f32 = 0.2;
const STOPPED_SPEED: f32 = 0.4;
const BRAKE_HOLD_SECS: f32 = 0.22;
const MAX_REMOTE_SPEED: f32 = 80.0;

/// Inferred turn-signal thresholds from yaw rate (rad/s).
const YAW_SMOOTH_TAU: f32 = 0.06;
const TURN_YAW_RATE: f32 = 0.08;
const MAX_YAW_RATE: f32 = 6.0;
const TURN_ANGLE_MIN: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LightVariant {
    FrontDim,
    RearDim,
    RearBright,
    SignalOn,
    SignalOff,
}

impl LightVariant {
    fn emissive(self) -> LinearRgba {
        match self {
            LightVariant::FrontDim => FRONT_EMISSIVE,
            LightVariant::RearDim => REAR_DIM_EMISSIVE,
            LightVariant::RearBright => REAR_BRIGHT_EMISSIVE,
            LightVariant::SignalOn => SIGNAL_ON_EMISSIVE,
            LightVariant::SignalOff => SIGNAL_OFF_EMISSIVE,
        }
    }
}

/// Shared material handles created for car parts. Every car reuses the same handle
/// per (source GLB material, state), so no material is cloned per car.
#[derive(Resource, Default)]
pub(crate) struct CarMaterialCache {
    glass: Option<Handle<StandardMaterial>>,
    trim: Option<Handle<StandardMaterial>>,
    variants: HashMap<(AssetId<StandardMaterial>, LightVariant), Handle<StandardMaterial>>,
}

impl CarMaterialCache {
    fn glass(
        &mut self,
        materials: &mut Assets<StandardMaterial>,
        base: &Handle<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        if let Some(handle) = &self.glass {
            return handle.clone();
        }
        let mut material = materials.get(base).cloned().unwrap_or_default();
        material.base_color = Srgba::hex(GLASS_COLOR).expect("glass hex is valid").into();
        material.perceptual_roughness = GLASS_ROUGHNESS;
        material.metallic = GLASS_METALLIC;
        material.reflectance = GLASS_REFLECTANCE;
        material.emissive = LinearRgba::BLACK;
        material.emissive_texture = None;
        let handle = materials.add(material);
        self.glass = Some(handle.clone());
        handle
    }

    fn trim(
        &mut self,
        materials: &mut Assets<StandardMaterial>,
        base: &Handle<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        if let Some(handle) = &self.trim {
            return handle.clone();
        }
        let mut material = materials.get(base).cloned().unwrap_or_default();
        material.base_color = Srgba::hex(TRIM_COLOR).expect("trim hex is valid").into();
        material.perceptual_roughness = TRIM_ROUGHNESS;
        material.metallic = TRIM_METALLIC;
        material.reflectance = TRIM_REFLECTANCE;
        material.emissive = LinearRgba::BLACK;
        material.emissive_texture = None;
        let handle = materials.add(material);
        self.trim = Some(handle.clone());
        handle
    }

    fn variant(
        &mut self,
        materials: &mut Assets<StandardMaterial>,
        base: &Handle<StandardMaterial>,
        variant: LightVariant,
    ) -> Handle<StandardMaterial> {
        let key = (base.id(), variant);
        if let Some(handle) = self.variants.get(&key) {
            return handle.clone();
        }
        let mut material = materials.get(base).cloned().unwrap_or_default();
        material.emissive = variant.emissive();
        if variant == LightVariant::SignalOn {
            material.base_color = Srgba::hex(SIGNAL_ON_COLOR).expect("signal hex is valid").into();
        }
        // The emissive factor must read directly as the state color, without a source map.
        material.emissive_texture = None;
        let handle = materials.add(material);
        self.variants.insert(key, handle.clone());
        handle
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaterialKind {
    Paint,
    Glass,
    Trim,
    Front,
    Rear,
    SignalL,
    SignalR,
    Wheel,
}

/// Material name of a glTF mesh entity. Bevy names each mesh primitive
/// `{mesh_name}.{material_name}`, so the part after the last dot is the GLB
/// material name.
fn material_kind(entity_name: &str) -> Option<MaterialKind> {
    let (_, material) = entity_name.rsplit_once('.')?;
    match material {
        CAR_PAINT_MATERIAL => Some(MaterialKind::Paint),
        CAR_GLASS_MATERIAL => Some(MaterialKind::Glass),
        CAR_TRIM_MATERIAL => Some(MaterialKind::Trim),
        CAR_LIGHT_FRONT_MATERIAL => Some(MaterialKind::Front),
        CAR_LIGHT_REAR_MATERIAL => Some(MaterialKind::Rear),
        CAR_SIGNAL_L_MATERIAL => Some(MaterialKind::SignalL),
        CAR_SIGNAL_R_MATERIAL => Some(MaterialKind::SignalR),
        WHEEL_MATERIAL => Some(MaterialKind::Wheel),
        _ => None,
    }
}

#[derive(Clone, Debug)]
struct LightChannel {
    entities: Vec<Entity>,
    off: Handle<StandardMaterial>,
    on: Handle<StandardMaterial>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnSignal {
    None,
    Left,
    Right,
}

/// Per-car light state and the material handles for each side.
#[derive(Component, Debug)]
pub(crate) struct CarLights {
    rear: Option<LightChannel>,
    signal_l: Option<LightChannel>,
    signal_r: Option<LightChannel>,
    applied_brake: bool,
    applied_signal_l: bool,
    applied_signal_r: bool,
    motion: MotionTracker,
    culled: bool,
}

/// Speed/yaw history used to infer braking and turning from motion only.
#[derive(Clone, Copy, Debug, Default)]
struct MotionTracker {
    initialized: bool,
    speed: f32,
    delayed_speed: f32,
    sample_timer: f32,
    brake_hold: f32,
    prev_pos: Option<Vec2>,
    prev_yaw: Option<f32>,
    yaw_rate: f32,
}

impl MotionTracker {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn observe_speed(&mut self, raw_speed: f32, dt: f32) -> bool {
        let raw_speed = raw_speed.max(0.0);
        if !self.initialized {
            self.initialized = true;
            self.speed = raw_speed;
            self.delayed_speed = raw_speed;
            self.sample_timer = 0.0;
            if raw_speed <= STOPPED_SPEED {
                self.brake_hold = BRAKE_HOLD_SECS;
            }
            return self.brake_hold > 0.0;
        }
        let alpha = 1.0 - (-dt / SPEED_SMOOTH_TAU).exp();
        self.speed += (raw_speed - self.speed) * alpha;
        self.sample_timer += dt;
        if self.sample_timer >= SPEED_WINDOW_SECS {
            self.delayed_speed = self.speed;
            self.sample_timer = 0.0;
        }
        let slowing = self.delayed_speed - self.speed > BRAKE_DROP;
        let stopped = self.speed <= STOPPED_SPEED;
        if slowing || stopped {
            self.brake_hold = BRAKE_HOLD_SECS;
        } else {
            self.brake_hold = (self.brake_hold - dt).max(0.0);
        }
        self.brake_hold > 0.0
    }

    fn observe_yaw(&mut self, yaw: f32, dt: f32) -> TurnSignal {
        let mut turn = TurnSignal::None;
        if let Some(prev) = self.prev_yaw {
            let rate = (wrap_angle(yaw - prev) / dt).clamp(-MAX_YAW_RATE, MAX_YAW_RATE);
            if self.yaw_rate.signum() != rate.signum() && rate.abs() > TURN_YAW_RATE {
                // Turning the other way: switch the side at once instead of waiting
                // for the smoothing filter to cross zero.
                self.yaw_rate = rate;
            } else {
                let alpha = 1.0 - (-dt / YAW_SMOOTH_TAU).exp();
                self.yaw_rate += (rate - self.yaw_rate) * alpha;
            }
            if self.yaw_rate > TURN_YAW_RATE {
                turn = TurnSignal::Right;
            } else if self.yaw_rate < -TURN_YAW_RATE {
                turn = TurnSignal::Left;
            }
        }
        self.prev_yaw = Some(yaw);
        turn
    }

    fn observe_pose(&mut self, speed: f32, yaw: f32, dt: f32) -> (bool, TurnSignal) {
        let braking = self.observe_speed(speed, dt);
        let turn = self.observe_yaw(yaw, dt);
        (braking, turn)
    }

    fn observe_remote(&mut self, pos: Vec2, yaw: f32, dt: f32) -> (bool, TurnSignal) {
        let Some(prev) = self.prev_pos else {
            self.prev_pos = Some(pos);
            self.prev_yaw = Some(yaw);
            return (false, TurnSignal::None);
        };
        let speed = (pos.distance(prev) / dt).min(MAX_REMOTE_SPEED);
        self.prev_pos = Some(pos);
        let braking = self.observe_speed(speed, dt);
        let turn = self.observe_yaw(yaw, dt);
        (braking, turn)
    }
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

fn yaw_of_dir(dir: Vec3) -> f32 {
    dir.x.atan2(dir.z)
}

/// Left/right direction of an NPC's active intersection curve, from its tangents.
fn npc_turn_signal(car: &NpcCar) -> TurnSignal {
    let Some(turn) = &car.turn else {
        return TurnSignal::None;
    };
    let delta = wrap_angle(
        yaw_of_dir(turn.curve.tangent(1.0)) - yaw_of_dir(turn.curve.tangent(0.0)),
    );
    if delta > TURN_ANGLE_MIN {
        TurnSignal::Right
    } else if delta < -TURN_ANGLE_MIN {
        TurnSignal::Left
    } else {
        TurnSignal::None
    }
}

/// True while the blink cycle is in its lit half.
pub fn signal_blink_on(elapsed_secs: f32) -> bool {
    let half_cycles = (elapsed_secs.max(0.0) / SIGNAL_HALF_PERIOD).floor() as u64;
    half_cycles % 2 == 0
}

/// Finds the car's parts by GLB material name, applies paint/glass/trim and assigns
/// the dim/off light materials. Falls back to the old `car_body` paint path for a GLB
/// whose materials have no contract names.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_car_materials(
    root: Entity,
    kind: VehicleKind,
    paint: usize,
    children: &Query<&Children>,
    names: &Query<&Name>,
    mesh_materials: &Query<&MeshMaterial3d<StandardMaterial>>,
    paint_cache: &mut CarPaintCache,
    detail: &mut CarMaterialCache,
    materials: &mut Assets<StandardMaterial>,
    commands: &mut Commands,
) {
    let mut paint_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut glass_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut trim_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut front_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut rear_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut signal_l_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut signal_r_parts: Vec<(Entity, Handle<StandardMaterial>)> = Vec::new();
    let mut has_contract = false;

    for entity in subtree(root, children) {
        let Ok(mesh) = mesh_materials.get(entity) else {
            continue;
        };
        let Ok(name) = names.get(entity) else {
            continue;
        };
        let Some(kind_name) = material_kind(name.as_str()) else {
            continue;
        };
        let part = (entity, mesh.0.clone());
        match kind_name {
            MaterialKind::Paint => {
                paint_parts.push(part);
                has_contract = true;
            }
            MaterialKind::Glass => {
                glass_parts.push(part);
                has_contract = true;
            }
            MaterialKind::Trim => {
                trim_parts.push(part);
                has_contract = true;
            }
            MaterialKind::Front => {
                front_parts.push(part);
                has_contract = true;
            }
            MaterialKind::Rear => {
                rear_parts.push(part);
                has_contract = true;
            }
            MaterialKind::SignalL => {
                signal_l_parts.push(part);
                has_contract = true;
            }
            MaterialKind::SignalR => {
                signal_r_parts.push(part);
                has_contract = true;
            }
            MaterialKind::Wheel => {}
        }
    }

    if !has_contract {
        legacy_paint_car_body(
            root,
            kind,
            paint,
            children,
            names,
            mesh_materials,
            paint_cache,
            materials,
            commands,
        );
        return;
    }

    if let Some((_, base)) = paint_parts.first() {
        let key = (kind, paint);
        let handle = match paint_cache.0.get(&key) {
            Some(handle) => Some(handle.clone()),
            None => materials.get(base).cloned().map(|mut material| {
                material.base_color = Srgba::hex(BODY_COLORS[paint])
                    .expect("paint hex is valid")
                    .into();
                let handle = materials.add(material);
                paint_cache.0.insert(key, handle.clone());
                handle
            }),
        };
        if let Some(handle) = handle {
            for &(entity, _) in &paint_parts {
                commands
                    .entity(entity)
                    .insert(MeshMaterial3d(handle.clone()));
            }
        }
    }

    if let Some((_, base)) = glass_parts.first() {
        let handle = detail.glass(materials, base);
        for &(entity, _) in &glass_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(handle.clone()));
        }
    }

    if let Some((_, base)) = trim_parts.first() {
        let handle = detail.trim(materials, base);
        for &(entity, _) in &trim_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(handle.clone()));
        }
    }

    if let Some((_, base)) = front_parts.first() {
        let handle = detail.variant(materials, base, LightVariant::FrontDim);
        for &(entity, _) in &front_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(handle.clone()));
        }
    }

    let rear = if let Some((_, base)) = rear_parts.first() {
        let off = detail.variant(materials, base, LightVariant::RearDim);
        let on = detail.variant(materials, base, LightVariant::RearBright);
        for &(entity, _) in &rear_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(off.clone()));
        }
        Some(LightChannel {
            entities: rear_parts.iter().map(|&(entity, _)| entity).collect(),
            off,
            on,
        })
    } else {
        None
    };
    let signal_l = if let Some((_, base)) = signal_l_parts.first() {
        let off = detail.variant(materials, base, LightVariant::SignalOff);
        let on = detail.variant(materials, base, LightVariant::SignalOn);
        for &(entity, _) in &signal_l_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(off.clone()));
        }
        Some(LightChannel {
            entities: signal_l_parts
                .iter()
                .map(|&(entity, _)| entity)
                .collect(),
            off,
            on,
        })
    } else {
        None
    };
    let signal_r = if let Some((_, base)) = signal_r_parts.first() {
        let off = detail.variant(materials, base, LightVariant::SignalOff);
        let on = detail.variant(materials, base, LightVariant::SignalOn);
        for &(entity, _) in &signal_r_parts {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(off.clone()));
        }
        Some(LightChannel {
            entities: signal_r_parts
                .iter()
                .map(|&(entity, _)| entity)
                .collect(),
            off,
            on,
        })
    } else {
        None
    };

    if rear.is_some() || signal_l.is_some() || signal_r.is_some() {
        commands.entity(root).insert(CarLights {
            rear,
            signal_l,
            signal_r,
            applied_brake: false,
            applied_signal_l: false,
            applied_signal_r: false,
            motion: MotionTracker::default(),
            culled: false,
        });
    }
}

/// Old paint path for a GLB whose materials carry no contract names: tints the
/// meshes under the `car_body` node and leaves everything else untouched.
#[allow(clippy::too_many_arguments)]
fn legacy_paint_car_body(
    root: Entity,
    kind: VehicleKind,
    paint: usize,
    children: &Query<&Children>,
    names: &Query<&Name>,
    mesh_materials: &Query<&MeshMaterial3d<StandardMaterial>>,
    paint_cache: &mut CarPaintCache,
    materials: &mut Assets<StandardMaterial>,
    commands: &mut Commands,
) {
    let named: HashMap<&str, Entity> = subtree(root, children)
        .into_iter()
        .filter_map(|e| names.get(e).ok().map(|n| (n.as_str(), e)))
        .collect();
    let Some(&body) = named.get("car_body") else {
        return;
    };
    let body_parts = subtree(body, children);
    let base = body_parts
        .iter()
        .find_map(|&e| mesh_materials.get(e).ok())
        .map(|m| m.0.clone());
    let Some(base) = base else {
        return;
    };
    let key = (kind, paint);
    let paint = match paint_cache.0.get(&key) {
        Some(handle) => Some(handle.clone()),
        None => materials.get(&base).cloned().map(|mut material| {
            material.base_color = Srgba::hex(BODY_COLORS[paint])
                .expect("paint hex is valid")
                .into();
            let handle = materials.add(material);
            paint_cache.0.insert(key, handle.clone());
            handle
        }),
    };
    if let Some(paint) = paint {
        for entity in body_parts {
            if mesh_materials.contains(entity) {
                commands.entity(entity).insert(MeshMaterial3d(paint.clone()));
            }
        }
    }
}

fn set_channel(
    channel: &LightChannel,
    on: bool,
    mesh_materials: &mut Query<&mut MeshMaterial3d<StandardMaterial>>,
) {
    let target = if on { &channel.on } else { &channel.off };
    for &entity in &channel.entities {
        if let Ok(mut material) = mesh_materials.get_mut(entity) {
            if material.0 != *target {
                material.0 = target.clone();
            }
        }
    }
}

type ParentQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Transform,
        Option<&'static NpcCar>,
        Option<&'static NpcCarPose>,
        Option<&'static Car>,
    ),
>;

/// Updates brake lights and turn signals. Physical cars use their pedals; local NPCs
/// use their speed and turn curve; puppet and remote cars infer braking and turning
/// from their existing speed/pose values only. Cars beyond `LIGHT_UPDATE_RANGE`
/// from every camera are skipped, and material handles are replaced only when the
/// desired state differs from the applied one.
fn car_lights_system(
    time: Res<Time>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cars: Query<(&mut CarLights, &ChildOf)>,
    parents: ParentQuery,
    mut mesh_materials: Query<&mut MeshMaterial3d<StandardMaterial>>,
) {
    if cars.is_empty() {
        return;
    }
    let dt = time.delta_secs().min(0.1);
    if dt <= 0.0 {
        return;
    }
    let blink_on = signal_blink_on(time.elapsed_secs());
    let range_sq = LIGHT_UPDATE_RANGE * LIGHT_UPDATE_RANGE;
    for (mut lights, child_of) in &mut cars {
        let Ok((transform, npc, pose, car)) = parents.get(child_of.parent()) else {
            continue;
        };
        let near = camera.iter().next().is_none()
            || camera.iter().any(|cam| {
                let eye = cam.translation();
                let car_pos = transform.translation;
                let dx = eye.x - car_pos.x;
                let dz = eye.z - car_pos.z;
                dx * dx + dz * dz <= range_sq
            });
        if !near {
            if !lights.culled {
                lights.culled = true;
                lights.motion.reset();
            }
            continue;
        }
        if lights.culled {
            lights.culled = false;
            lights.motion.reset();
        }
        let (braking, turn) = if let Some(car) = car {
            let braking = car.brake > BRAKE_PEDAL_THRESHOLD;
            let turn = if car.steering > STEER_THRESHOLD {
                TurnSignal::Right
            } else if car.steering < -STEER_THRESHOLD {
                TurnSignal::Left
            } else {
                TurnSignal::None
            };
            (braking, turn)
        } else if let Some(pose) = pose {
            lights.motion.observe_pose(pose.speed, pose.yaw, dt)
        } else if let Some(npc) = npc {
            let braking = lights.motion.observe_speed(npc.speed, dt);
            (braking, npc_turn_signal(npc))
        } else {
            let forward = transform.rotation * Vec3::Z;
            let yaw = yaw_of_dir(forward);
            let pos = Vec2::new(transform.translation.x, transform.translation.z);
            lights.motion.observe_remote(pos, yaw, dt)
        };

        if lights.rear.is_some() && braking != lights.applied_brake {
            if let Some(rear) = lights.rear.as_ref() {
                set_channel(rear, braking, &mut mesh_materials);
            }
            lights.applied_brake = braking;
        }
        let signal_l = turn == TurnSignal::Left && blink_on;
        if lights.signal_l.is_some() && signal_l != lights.applied_signal_l {
            if let Some(signal) = lights.signal_l.as_ref() {
                set_channel(signal, signal_l, &mut mesh_materials);
            }
            lights.applied_signal_l = signal_l;
        }
        let signal_r = turn == TurnSignal::Right && blink_on;
        if lights.signal_r.is_some() && signal_r != lights.applied_signal_r {
            if let Some(signal) = lights.signal_r.as_ref() {
                set_channel(signal, signal_r, &mut mesh_materials);
            }
            lights.applied_signal_r = signal_r;
        }
    }
}

/// Registers the shared car material cache and the per-frame light system. Also
/// initialised by `NpcModelsPlugin`, so the material observer works even without it.
pub struct CarLightsPlugin;

impl Plugin for CarLightsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CarMaterialCache>()
            .add_systems(PostUpdate, car_lights_system);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::{NpcTurn, TurnCurve};
    use bevy::time::{TimePlugin, TimeUpdateStrategy};
    use bevy_garage_car::Player;
    use std::time::Duration;

    const DT: f32 = 1.0 / 60.0;

    const CONTRACT_MATERIALS: [&str; 8] = [
        CAR_PAINT_MATERIAL,
        CAR_GLASS_MATERIAL,
        CAR_TRIM_MATERIAL,
        CAR_LIGHT_FRONT_MATERIAL,
        CAR_LIGHT_REAR_MATERIAL,
        CAR_SIGNAL_L_MATERIAL,
        CAR_SIGNAL_R_MATERIAL,
        WHEEL_MATERIAL,
    ];

    #[derive(Resource)]
    struct SetupRequest {
        cars: Vec<(Entity, VehicleKind, usize)>,
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_system(
        mut commands: Commands,
        request: Option<Res<SetupRequest>>,
        children: Query<&Children>,
        names: Query<&Name>,
        mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
        mut paint_cache: ResMut<CarPaintCache>,
        mut detail: ResMut<CarMaterialCache>,
        mut materials: ResMut<Assets<StandardMaterial>>,
    ) {
        let Some(request) = request else {
            return;
        };
        for &(root, kind, paint) in &request.cars {
            apply_car_materials(
                root,
                kind,
                paint,
                &children,
                &names,
                &mesh_materials,
                &mut paint_cache,
                &mut detail,
                &mut materials,
                &mut commands,
            );
        }
    }

    fn test_app(camera_pos: Option<Vec3>) -> App {
        let mut app = App::new();
        app.add_plugins((TimePlugin, CarLightsPlugin))
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
                DT,
            )))
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<CarPaintCache>()
            .add_systems(Startup, setup_system);
        if let Some(pos) = camera_pos {
            app.world_mut().spawn((
                Camera3d::default(),
                Transform::from_translation(pos),
                GlobalTransform::from_translation(pos),
            ));
        }
        app
    }

    fn add_material(app: &mut App, color: &str) -> Handle<StandardMaterial> {
        app.world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Srgba::hex(color).expect("test hex").into(),
                ..default()
            })
    }

    fn contract_bases(app: &mut App) -> HashMap<&'static str, Handle<StandardMaterial>> {
        CONTRACT_MATERIALS
            .iter()
            .map(|&name| (name, add_material(app, "808080")))
            .collect()
    }

    /// Fake car visual with one mesh child per contract material, named the way the
    /// glTF loader names primitives (`{mesh}.{material}`).
    fn spawn_named_car(
        app: &mut App,
        parent: Entity,
        bases: &HashMap<&'static str, Handle<StandardMaterial>>,
    ) -> (Entity, HashMap<&'static str, Entity>) {
        let root = app
            .world_mut()
            .spawn((
                Name::new("vehicle-visual"),
                Transform::default(),
                ChildOf(parent),
            ))
            .id();
        let mut parts = HashMap::new();
        for &material in &CONTRACT_MATERIALS {
            let mesh_name = format!("body_{material}");
            let entity = app
                .world_mut()
                .spawn((
                    Name::new(format!("{mesh_name}.{material}")),
                    MeshMaterial3d(bases[material].clone()),
                    Transform::default(),
                    ChildOf(root),
                ))
                .id();
            parts.insert(material, entity);
        }
        (root, parts)
    }

    fn entity_handle(app: &App, entity: Entity) -> Handle<StandardMaterial> {
        app.world()
            .entity(entity)
            .get::<MeshMaterial3d<StandardMaterial>>()
            .expect("mesh material")
            .0
            .clone()
    }

    fn entity_material(app: &App, entity: Entity) -> StandardMaterial {
        let handle = entity_handle(app, entity);
        app.world()
            .resource::<Assets<StandardMaterial>>()
            .get(&handle)
            .expect("material asset")
            .clone()
    }

    fn npc_car(speed: f32, turn: Option<NpcTurn>) -> NpcCar {
        NpcCar {
            edge: 0,
            from: 0,
            progress: 0.0,
            speed,
            cruise: 12.0,
            next_edge: None,
            turn,
        }
    }

    type ChannelIds = [AssetId<StandardMaterial>; 2];

    fn turn_curve(out_dir: Vec3) -> TurnCurve {
        let start = Vec3::Z * 2.0 + Vec3::X * (out_dir.x * 2.0);
        TurnCurve::new(Vec3::ZERO, start, Vec3::Z, out_dir)
    }

    fn npc_turn(out_dir: Vec3) -> NpcTurn {
        NpcTurn {
            next_edge: 1,
            distance: 0.0,
            curve: turn_curve(out_dir),
        }
    }

    fn channel_handles(app: &App, root: Entity) -> (ChannelIds, ChannelIds, ChannelIds) {
        let lights = app.world().entity(root).get::<CarLights>().expect("CarLights");
        let rear = lights.rear.as_ref().expect("rear channel");
        let left = lights.signal_l.as_ref().expect("left signal channel");
        let right = lights.signal_r.as_ref().expect("right signal channel");
        (
            [rear.off.id(), rear.on.id()],
            [left.off.id(), left.on.id()],
            [right.off.id(), right.on.id()],
        )
    }

    #[test]
    fn named_materials_paint_glass_trim_and_share_state_handles() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let parent_a = app.world_mut().spawn(Transform::IDENTITY).id();
        let parent_b = app.world_mut().spawn(Transform::from_xyz(5., 0., 0.)).id();
        let parent_c = app.world_mut().spawn(Transform::from_xyz(10., 0., 0.)).id();
        let (root_a, parts_a) = spawn_named_car(&mut app, parent_a, &bases);
        let (root_b, parts_b) = spawn_named_car(&mut app, parent_b, &bases);
        let (root_c, parts_c) = spawn_named_car(&mut app, parent_c, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![
                (root_a, VehicleKind::Sedan, 2),
                (root_b, VehicleKind::Sedan, 2),
                (root_c, VehicleKind::Sedan, 5),
            ],
        });
        app.update();

        let expected_paint: Color = Srgba::hex(BODY_COLORS[2]).expect("paint").into();
        let paint_a = entity_material(&app, parts_a[CAR_PAINT_MATERIAL]);
        assert_eq!(paint_a.base_color, expected_paint);
        assert_ne!(
            entity_handle(&app, parts_a[CAR_PAINT_MATERIAL]),
            bases[CAR_PAINT_MATERIAL]
        );
        let paint_c = entity_material(&app, parts_c[CAR_PAINT_MATERIAL]);
        assert_eq!(
            paint_c.base_color,
            Color::from(Srgba::hex(BODY_COLORS[5]).expect("paint"))
        );

        let glass = entity_material(&app, parts_a[CAR_GLASS_MATERIAL]);
        assert!(glass.perceptual_roughness >= 0.35 && glass.perceptual_roughness <= 0.5);
        assert!(glass.reflectance >= 0.8);
        let g = glass.base_color.to_linear();
        assert!(g.red > 0.3 && g.green > 0.3 && g.blue > 0.3);

        let trim = entity_material(&app, parts_a[CAR_TRIM_MATERIAL]);
        assert!(trim.perceptual_roughness >= 0.6 && trim.perceptual_roughness <= 0.8);
        assert!(trim.metallic <= 0.1);
        let t = trim.base_color.to_linear();
        assert!(t.red > 0.8 && t.green > 0.8 && t.blue > 0.8);

        assert_eq!(
            entity_handle(&app, parts_a[WHEEL_MATERIAL]),
            bases[WHEEL_MATERIAL]
        );

        for material in [
            CAR_PAINT_MATERIAL,
            CAR_GLASS_MATERIAL,
            CAR_TRIM_MATERIAL,
            CAR_LIGHT_FRONT_MATERIAL,
            CAR_LIGHT_REAR_MATERIAL,
            CAR_SIGNAL_L_MATERIAL,
            CAR_SIGNAL_R_MATERIAL,
        ] {
            assert_eq!(
                entity_handle(&app, parts_a[material]),
                entity_handle(&app, parts_b[material]),
                "{material} must be shared between cars"
            );
        }
        let lights_a = app.world().entity(root_a).get::<CarLights>().expect("lights");
        let lights_b = app.world().entity(root_b).get::<CarLights>().expect("lights");
        assert_eq!(
            lights_a.rear.as_ref().expect("rear").on,
            lights_b.rear.as_ref().expect("rear").on
        );
        assert_eq!(
            lights_a.signal_l.as_ref().expect("left").on,
            lights_b.signal_l.as_ref().expect("left").on
        );
        assert_eq!(
            lights_a.signal_r.as_ref().expect("right").on,
            lights_b.signal_r.as_ref().expect("right").on
        );

        let front = entity_material(&app, parts_a[CAR_LIGHT_FRONT_MATERIAL]);
        assert_eq!(front.emissive, FRONT_EMISSIVE);
        let rear_dim = entity_material(&app, parts_a[CAR_LIGHT_REAR_MATERIAL]);
        assert_eq!(rear_dim.emissive, REAR_DIM_EMISSIVE);
        // Bright and blink-on variants exist in the shared cache before any use.
        let bright = app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(&lights_a.rear.as_ref().expect("rear").on)
            .expect("bright material");
        assert_eq!(bright.emissive, REAR_BRIGHT_EMISSIVE);
        let blink_on = app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(&lights_a.signal_l.as_ref().expect("left").on)
            .expect("blink material");
        assert_eq!(blink_on.emissive, SIGNAL_ON_EMISSIVE);
    }

    #[test]
    fn unnamed_legacy_glb_paints_body_and_leaves_wheel_untouched() {
        let mut app = test_app(None);
        let base_body = add_material(&mut app, "ffffff");
        let base_wheel = add_material(&mut app, "222222");
        let parent = app.world_mut().spawn(Transform::IDENTITY).id();
        let root = app
            .world_mut()
            .spawn((
                Name::new("vehicle-visual"),
                Transform::default(),
                ChildOf(parent),
            ))
            .id();
        let body_node = app
            .world_mut()
            .spawn((
                Name::new("car_body"),
                Transform::default(),
                ChildOf(root),
            ))
            .id();
        let body_mesh = app
            .world_mut()
            .spawn((
                Name::new("car_body_mesh"),
                MeshMaterial3d(base_body.clone()),
                ChildOf(body_node),
            ))
            .id();
        let wheel_node = app
            .world_mut()
            .spawn((
                Name::new("wheel_FL"),
                Transform::default(),
                ChildOf(root),
            ))
            .id();
        let wheel_mesh = app
            .world_mut()
            .spawn((
                Name::new("wheel_L_mesh"),
                MeshMaterial3d(base_wheel.clone()),
                ChildOf(wheel_node),
            ))
            .id();
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 0)],
        });
        app.update();

        assert_eq!(
            entity_material(&app, body_mesh).base_color,
            Color::from(Srgba::hex(BODY_COLORS[0]).expect("paint"))
        );
        assert_ne!(entity_handle(&app, body_mesh), base_body);
        assert_eq!(entity_handle(&app, wheel_mesh), base_wheel);
        assert!(app.world().entity(root).get::<CarLights>().is_none());
    }

    #[test]
    fn current_glb_with_only_paint_and_wheel_names_has_no_lights() {
        let mut app = test_app(None);
        let base_paint = add_material(&mut app, "ffffff");
        let base_wheel = add_material(&mut app, "222222");
        let parent = app.world_mut().spawn(Transform::IDENTITY).id();
        let root = app
            .world_mut()
            .spawn((
                Name::new("vehicle-visual"),
                Transform::default(),
                ChildOf(parent),
            ))
            .id();
        let body_mesh = app
            .world_mut()
            .spawn((
                Name::new("car_body_mesh.car_paint"),
                MeshMaterial3d(base_paint.clone()),
                ChildOf(root),
            ))
            .id();
        let wheel_mesh = app
            .world_mut()
            .spawn((
                Name::new("wheel_L_mesh.wheel"),
                MeshMaterial3d(base_wheel.clone()),
                ChildOf(root),
            ))
            .id();
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 1)],
        });
        app.update();

        assert_eq!(
            entity_material(&app, body_mesh).base_color,
            Color::from(Srgba::hex(BODY_COLORS[1]).expect("paint"))
        );
        assert_eq!(entity_handle(&app, wheel_mesh), base_wheel);
        assert!(app.world().entity(root).get::<CarLights>().is_none());
    }

    #[test]
    fn player_brake_brightens_rear_and_steering_blinks_only_that_side() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let parent = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0., 1., 0.),
                Car::default(),
                Player,
            ))
            .id();
        let (root, parts) = spawn_named_car(&mut app, parent, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 1)],
        });
        app.update();

        let front_before = entity_handle(&app, parts[CAR_LIGHT_FRONT_MATERIAL]);
        let dim = entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]);
        assert_eq!(entity_material(&app, parts[CAR_LIGHT_REAR_MATERIAL]).emissive, REAR_DIM_EMISSIVE);
        assert_eq!(entity_material(&app, parts[CAR_LIGHT_FRONT_MATERIAL]).emissive, FRONT_EMISSIVE);

        app.world_mut().entity_mut(parent).get_mut::<Car>().expect("Car").brake = 1.0;
        app.update();
        let bright = entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]);
        assert_eq!(entity_material(&app, parts[CAR_LIGHT_REAR_MATERIAL]).emissive, REAR_BRIGHT_EMISSIVE);
        assert_ne!(bright, dim);
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_FRONT_MATERIAL]), front_before);

        app.world_mut().entity_mut(parent).get_mut::<Car>().expect("Car").brake = 0.0;
        app.update();
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]), dim);

        let (_, [left_off, _left_on], [right_off, right_on]) = channel_handles(&app, root);
        let dim = entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]);
        app.world_mut().entity_mut(parent).get_mut::<Car>().expect("Car").steering = 1.0;
        let (mut right_seen_on, mut right_seen_off) = (false, false);
        for _ in 0..60 {
            app.update();
            let right = entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id();
            if right == right_on {
                right_seen_on = true;
            } else if right == right_off {
                right_seen_off = true;
            } else {
                panic!("right signal uses an unexpected material");
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id(), left_off);
            assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]), dim);
        }
        assert!(right_seen_on && right_seen_off, "right signal must blink");

        app.world_mut().entity_mut(parent).get_mut::<Car>().expect("Car").steering = -1.0;
        let (_, [left_off, left_on], [right_off, _right_on]) = channel_handles(&app, root);
        let (mut left_seen_on, mut left_seen_off) = (false, false);
        for _ in 0..60 {
            app.update();
            let left = entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id();
            if left == left_on {
                left_seen_on = true;
            } else if left == left_off {
                left_seen_off = true;
            } else {
                panic!("left signal uses an unexpected material");
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id(), right_off);
        }
        assert!(left_seen_on && left_seen_off, "left signal must blink");
    }

    #[test]
    fn npc_rear_light_brightens_on_deceleration_and_stop() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let parent = app
            .world_mut()
            .spawn((Transform::from_xyz(0., 0.8, 0.), npc_car(12.0, None)))
            .id();
        let (root, parts) = spawn_named_car(&mut app, parent, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 0)],
        });
        app.update();
        let ([dim, bright], _, _) = channel_handles(&app, root);
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        for _ in 0..5 {
            app.update();
            assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);
        }

        app.world_mut()
            .entity_mut(parent)
            .get_mut::<NpcCar>()
            .expect("NpcCar")
            .speed = 10.0;
        app.update();
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), bright);

        for _ in 0..45 {
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        app.world_mut()
            .entity_mut(parent)
            .get_mut::<NpcCar>()
            .expect("NpcCar")
            .speed = 0.0;
        for _ in 0..20 {
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), bright);
    }

    #[test]
    fn npc_turn_signals_blink_on_the_turning_side() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let parent = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0., 0.8, 0.),
                npc_car(10.0, Some(npc_turn(Vec3::X))),
            ))
            .id();
        let (root, parts) = spawn_named_car(&mut app, parent, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 0)],
        });
        app.update();
        let (_, [left_off, left_on], [right_off, right_on]) = channel_handles(&app, root);

        let mut right_seen_on = false;
        for _ in 0..90 {
            app.update();
            let right = entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id();
            if right == right_on {
                right_seen_on = true;
            } else {
                assert_eq!(right, right_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id(), left_off);
        }
        assert!(right_seen_on, "right turn must blink the right signal");

        app.world_mut()
            .entity_mut(parent)
            .get_mut::<NpcCar>()
            .expect("NpcCar")
            .turn = Some(npc_turn(Vec3::NEG_X));
        let mut left_seen_on = false;
        for _ in 0..90 {
            app.update();
            let left = entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id();
            if left == left_on {
                left_seen_on = true;
            } else {
                assert_eq!(left, left_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id(), right_off);
        }
        assert!(left_seen_on, "left turn must blink the left signal");

        app.world_mut()
            .entity_mut(parent)
            .get_mut::<NpcCar>()
            .expect("NpcCar")
            .turn = Some(npc_turn(Vec3::Z));
        for _ in 0..90 {
            app.update();
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id(), left_off);
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id(), right_off);
        }
    }

    #[test]
    fn puppet_car_brake_and_turn_are_inferred_from_pose() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let pose = NpcCarPose {
            kind: VehicleKind::Sedan,
            color_index: 0,
            ground: Vec3::ZERO,
            yaw: 0.0,
            speed: 12.0,
        };
        let parent = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0., 0.8, 0.),
                npc_car(12.0, None),
                pose,
            ))
            .id();
        let (root, parts) = spawn_named_car(&mut app, parent, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 0)],
        });
        app.update();
        let ([dim, bright], [left_off, left_on], [right_off, right_on]) = channel_handles(&app, root);
        for _ in 0..5 {
            app.update();
            assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);
        }

        app.world_mut()
            .entity_mut(parent)
            .get_mut::<NpcCarPose>()
            .expect("pose")
            .speed = 8.0;
        app.update();
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), bright);
        for _ in 0..45 {
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        let mut right_seen_on = false;
        for _ in 0..90 {
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<NpcCarPose>()
                .expect("pose")
                .yaw += 0.02;
            app.update();
            let right = entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id();
            if right == right_on {
                right_seen_on = true;
            } else {
                assert_eq!(right, right_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id(), left_off);
        }
        assert!(right_seen_on);

        let mut left_seen_on = false;
        for _ in 0..90 {
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<NpcCarPose>()
                .expect("pose")
                .yaw -= 0.02;
            app.update();
            let left = entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id();
            if left == left_on {
                left_seen_on = true;
            } else {
                assert_eq!(left, left_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id(), right_off);
        }
        assert!(left_seen_on);
    }

    #[test]
    fn remote_vehicle_infers_deceleration_and_turn_from_transform() {
        let mut app = test_app(None);
        let bases = contract_bases(&mut app);
        let parent = app
            .world_mut()
            .spawn(Transform::from_xyz(0., 0.8, 0.))
            .id();
        let (root, parts) = spawn_named_car(&mut app, parent, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![(root, VehicleKind::Sedan, 0)],
        });
        app.update();
        let ([dim, bright], [left_off, left_on], [right_off, right_on]) = channel_handles(&app, root);

        let mut pos = Vec3::new(0., 0.8, 0.);
        for _ in 0..24 {
            pos += Vec3::Z * 12.0 * DT;
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<Transform>()
                .expect("transform")
                .translation = pos;
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        for _ in 0..6 {
            pos += Vec3::Z * 4.0 * DT;
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<Transform>()
                .expect("transform")
                .translation = pos;
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), bright);
        for _ in 0..45 {
            pos += Vec3::Z * 4.0 * DT;
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<Transform>()
                .expect("transform")
                .translation = pos;
            app.update();
        }
        assert_eq!(entity_handle(&app, parts[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        let mut right_seen_on = false;
        let mut yaw = 0.0f32;
        for _ in 0..90 {
            yaw += 0.02;
            let forward = Quat::from_rotation_y(yaw) * Vec3::Z;
            pos += forward * 8.0 * DT;
            let mut entity = app.world_mut().entity_mut(parent);
            let mut transform = entity.get_mut::<Transform>().expect("transform");
            transform.translation = pos;
            transform.rotation = Quat::from_rotation_y(yaw);
            app.update();
            let right = entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id();
            if right == right_on {
                right_seen_on = true;
            } else {
                assert_eq!(right, right_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id(), left_off);
        }
        assert!(right_seen_on);

        let mut left_seen_on = false;
        for _ in 0..90 {
            yaw -= 0.02;
            let forward = Quat::from_rotation_y(yaw) * Vec3::Z;
            pos += forward * 8.0 * DT;
            let mut entity = app.world_mut().entity_mut(parent);
            let mut transform = entity.get_mut::<Transform>().expect("transform");
            transform.translation = pos;
            transform.rotation = Quat::from_rotation_y(yaw);
            app.update();
            let left = entity_handle(&app, parts[CAR_SIGNAL_L_MATERIAL]).id();
            if left == left_on {
                left_seen_on = true;
            } else {
                assert_eq!(left, left_off);
            }
            assert_eq!(entity_handle(&app, parts[CAR_SIGNAL_R_MATERIAL]).id(), right_off);
        }
        assert!(left_seen_on);
    }

    #[test]
    fn cars_beyond_ninety_metres_skip_light_updates() {
        let mut app = test_app(Some(Vec3::ZERO));
        let bases = contract_bases(&mut app);
        let far = app
            .world_mut()
            .spawn((Transform::from_xyz(95., 1., 0.), Car::default()))
            .id();
        let near = app
            .world_mut()
            .spawn((Transform::from_xyz(30., 1., 0.), Car::default()))
            .id();
        let (root_far, parts_far) = spawn_named_car(&mut app, far, &bases);
        let (root_near, parts_near) = spawn_named_car(&mut app, near, &bases);
        app.insert_resource(SetupRequest {
            cars: vec![
                (root_far, VehicleKind::Sedan, 0),
                (root_near, VehicleKind::Sedan, 0),
            ],
        });
        app.update();
        let ([dim, bright], _, _) = channel_handles(&app, root_far);
        assert_eq!(entity_handle(&app, parts_far[CAR_LIGHT_REAR_MATERIAL]).id(), dim);

        for parent in [far, near] {
            app.world_mut()
                .entity_mut(parent)
                .get_mut::<Car>()
                .expect("Car")
                .brake = 1.0;
        }
        app.update();
        assert_eq!(entity_handle(&app, parts_far[CAR_LIGHT_REAR_MATERIAL]).id(), dim);
        assert_eq!(entity_handle(&app, parts_near[CAR_LIGHT_REAR_MATERIAL]).id(), bright);

        app.world_mut()
            .entity_mut(far)
            .get_mut::<Transform>()
            .expect("transform")
            .translation = Vec3::new(80., 1., 0.);
        app.update();
        assert_eq!(entity_handle(&app, parts_far[CAR_LIGHT_REAR_MATERIAL]).id(), bright);

        // Leaving range keeps the last applied state; coming back re-evaluates it.
        app.world_mut()
            .entity_mut(far)
            .get_mut::<Transform>()
            .expect("transform")
            .translation = Vec3::new(150., 1., 0.);
        app.world_mut()
            .entity_mut(far)
            .get_mut::<Car>()
            .expect("Car")
            .brake = 0.0;
        app.update();
        assert_eq!(entity_handle(&app, parts_far[CAR_LIGHT_REAR_MATERIAL]).id(), bright);
        app.world_mut()
            .entity_mut(far)
            .get_mut::<Transform>()
            .expect("transform")
            .translation = Vec3::new(70., 1., 0.);
        app.update();
        assert_eq!(entity_handle(&app, parts_far[CAR_LIGHT_REAR_MATERIAL]).id(), dim);
    }
}
