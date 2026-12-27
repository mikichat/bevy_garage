// 원격 플레이어의 스냅샷 보간 버퍼와 외형 스폰·제거를 담당하는 모듈
use std::collections::{HashMap, HashSet, VecDeque};

use bevy::prelude::*;
use bevy_garage_car::{CarRes, CarSpec};
use bevy_garage_net::{Body, PlayerId, PlayerState};
use bevy_garage_world::{
    spawn_foot_character_visual, spawn_vehicle_visual, SedanRemote, SignalClockOffset, VehicleKind,
    VehicleModels,
};

use crate::remote_anim::{
    car_anim_for_body, RemoteFootAnim, RemoteGlbWheels, RemoteWheel,
};

/// Delay between the newest received snapshot and the pose shown on screen.
pub(crate) const INTERPOLATION_DELAY_SECS: f64 = 0.1;
/// Position jumps larger than this are treated as teleports instead of interpolation.
pub(crate) const TELEPORT_DISTANCE: f32 = 10.0;
/// Maximum samples kept per remote player (about one second at TICK_HZ).
const MAX_SAMPLES: usize = 32;

/// Marker and network identity of a rendered remote player root.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct RemotePlayer {
    pub id: PlayerId,
    pub body: Body,
}

/// One received pose on the snapshot timeline (server world_time seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PoseSample {
    pub time: f64,
    pub position: Vec3,
    pub rotation: Quat,
}

impl PoseSample {
    pub(crate) fn from_state(time: f64, state: &PlayerState) -> Self {
        let (position, rotation) = sanitized_pose(state);
        Self {
            time,
            position,
            rotation,
        }
    }
}

fn sanitized_pose(state: &PlayerState) -> (Vec3, Quat) {
    let position = Vec3::from_array(state.position);
    let position = if position.is_finite() {
        position
    } else {
        Vec3::ZERO
    };
    let [x, y, z, w] = state.rotation;
    let rotation = Quat::from_xyzw(x, y, z, w);
    let rotation = if rotation.is_finite() && rotation.length_squared() > 1e-12 {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    (position, rotation)
}

/// Short snapshot history used to interpolate remote poses on a delayed timeline.
#[derive(Clone, Debug, Default)]
pub(crate) struct PoseBuffer {
    samples: VecDeque<PoseSample>,
}

impl PoseBuffer {
    pub(crate) fn push(&mut self, sample: PoseSample) {
        if let Some(last) = self.samples.back() {
            if sample.time < last.time {
                return;
            }
            if sample.position.distance(last.position) > TELEPORT_DISTANCE {
                // Teleport: drop the old path so the next render snaps to the new pose.
                self.samples.clear();
            } else if sample.time == last.time {
                self.samples.pop_back();
            }
        }
        self.samples.push_back(sample);
        while self.samples.len() > MAX_SAMPLES {
            self.samples.pop_front();
        }
    }

    /// Pose at `render_time`, clamping outside the buffered range and snapping on
    /// pairs further apart than `TELEPORT_DISTANCE`.
    pub(crate) fn sample(&self, render_time: f64) -> Option<PoseSample> {
        let first = *self.samples.front()?;
        if self.samples.len() == 1 || render_time <= first.time {
            return Some(first);
        }
        let last = *self.samples.back()?;
        if render_time >= last.time {
            return Some(last);
        }
        let mut previous = first;
        for &next in self.samples.iter().skip(1) {
            if next.time >= render_time {
                let span = next.time - previous.time;
                if span <= f64::EPSILON {
                    return Some(next);
                }
                let t = ((render_time - previous.time) / span).clamp(0.0, 1.0) as f32;
                return Some(interpolate_pair(previous, next, t));
            }
            previous = next;
        }
        Some(last)
    }
}

pub(crate) fn interpolate_pair(a: PoseSample, b: PoseSample, t: f32) -> PoseSample {
    if a.position.distance(b.position) > TELEPORT_DISTANCE {
        return PoseSample {
            time: b.time,
            position: b.position,
            rotation: b.rotation,
        };
    }
    PoseSample {
        time: b.time,
        position: a.position.lerp(b.position, t),
        rotation: a.rotation.slerp(b.rotation, t),
    }
}

pub(crate) struct RemoteEntry {
    pub(crate) entity: Entity,
    pub(crate) body: Body,
    pub(crate) buffer: PoseBuffer,
}

/// Remote players currently spawned and their latest snapshot history.
#[derive(Resource, Default)]
pub(crate) struct RemotePlayers {
    pub(crate) map: HashMap<PlayerId, RemoteEntry>,
}

pub(crate) fn despawn_remote(commands: &mut Commands, entity: Entity) {
    if let Ok(mut entity_commands) = commands.get_entity(entity) {
        entity_commands.try_despawn();
    }
}

/// Applies one accepted snapshot: spawns new players, rebuilds changed bodies,
/// pushes poses into existing buffers and removes players missing from it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_snapshot(
    commands: &mut Commands,
    my_id: Option<PlayerId>,
    world_time: f64,
    players: &[(PlayerId, PlayerState)],
    remotes: &mut RemotePlayers,
    car_res: Option<&CarRes>,
    models: Option<&VehicleModels>,
    meshes: &mut Option<ResMut<Assets<Mesh>>>,
    materials: &mut Option<ResMut<Assets<StandardMaterial>>>,
) {
    let mut seen = HashSet::new();
    for (id, state) in players {
        if Some(*id) == my_id {
            continue;
        }
        seen.insert(*id);
        let sample = PoseSample::from_state(world_time, state);
        if let Some(entry) = remotes.map.get_mut(id) {
            if entry.body != state.body {
                despawn_remote(commands, entry.entity);
                let entity = spawn_remote_root(commands, *id, state);
                attach_remote_visual(
                    commands,
                    entity,
                    state.body,
                    car_res,
                    models,
                    meshes,
                    materials,
                );
                entry.entity = entity;
                entry.body = state.body;
                entry.buffer = PoseBuffer::default();
            }
            entry.buffer.push(sample);
        } else {
            let entity = spawn_remote_root(commands, *id, state);
            attach_remote_visual(
                commands,
                entity,
                state.body,
                car_res,
                models,
                meshes,
                materials,
            );
            let mut buffer = PoseBuffer::default();
            buffer.push(sample);
            remotes.map.insert(
                *id,
                RemoteEntry {
                    entity,
                    body: state.body,
                    buffer,
                },
            );
        }
    }

    let stale: Vec<PlayerId> = remotes
        .map
        .keys()
        .filter(|id| !seen.contains(id))
        .copied()
        .collect();
    for id in stale {
        if let Some(entry) = remotes.map.remove(&id) {
            despawn_remote(commands, entry.entity);
        }
    }
}

fn spawn_remote_root(commands: &mut Commands, id: PlayerId, state: &PlayerState) -> Entity {
    let (position, rotation) = sanitized_pose(state);
    let mut root = commands.spawn((
        Name::new(format!("remote-player-{id}")),
        RemotePlayer {
            id,
            body: state.body,
        },
        Transform::from_translation(position).with_rotation(rotation),
        Visibility::Inherited,
    ));
    if let Some(anim) = car_anim_for_body(state.body) {
        root.insert(anim);
    }
    if state.body == Body::Foot {
        root.insert(RemoteFootAnim::new());
    }
    root.id()
}

fn attach_remote_visual(
    commands: &mut Commands,
    root: Entity,
    body: Body,
    car_res: Option<&CarRes>,
    models: Option<&VehicleModels>,
    meshes: &mut Option<ResMut<Assets<Mesh>>>,
    materials: &mut Option<ResMut<Assets<StandardMaterial>>>,
) {
    match body {
        Body::Foot => {
            if let (Some(mesh_assets), Some(material_assets)) =
                (meshes.as_deref_mut(), materials.as_deref_mut())
            {
                // The remote walk state (`RemoteFootAnim`) drives both the primitive limbs
                // and the real model (`HeroGait`) on this visual.
                let visual = spawn_foot_character_visual(
                    commands,
                    mesh_assets,
                    material_assets,
                    Transform::IDENTITY,
                    None,
                );
                commands.entity(visual).insert(ChildOf(root));
            } else {
                eprintln!(
                    "net_client: mesh assets unavailable; remote foot visual has no mesh"
                );
            }
        }
        // The wire keeps Body::RaceCar for compatibility; it now draws the default sedan.
        Body::RaceCar => attach_default_sedan_visual(commands, root, car_res),
        Body::Vehicle { kind, color } => {
            let kind = VehicleKind::ALL
                .get(kind as usize)
                .copied()
                .unwrap_or(VehicleKind::Sedan);
            if let Some(models) = models {
                spawn_vehicle_visual(
                    commands,
                    root,
                    models,
                    kind,
                    color as usize,
                    vehicle_ground_offset(kind),
                    true,
                );
                // The real car GLB wheels appear after the scene is instanced.
                commands.entity(root).insert(RemoteGlbWheels::default());
            } else {
                eprintln!(
                    "net_client: vehicle models unavailable; remote vehicle visual has no mesh"
                );
            }
        }
    }
}

fn attach_default_sedan_visual(commands: &mut Commands, root: Entity, car_res: Option<&CarRes>) {
    let Some(car_res) = car_res else {
        eprintln!("net_client: CarRes unavailable; remote default sedan has no visual");
        return;
    };
    match &car_res.car_scene {
        Some(scene) => {
            commands
                .entity(root)
                .insert((WorldAssetRoot(scene.clone()), SedanRemote));
        }
        None => eprintln!("net_client: sedan scene not loaded; remote body is invisible"),
    }
    let Some(wheel_scene) = &car_res.wheel_scene else {
        eprintln!("net_client: wheel scene not loaded; remote sedan wheels are invisible");
        return;
    };
    // Same mount layout and wheel scene scale as the physical default sedan.
    let spec = CarSpec::default();
    let diameter = spec.wheel_radius * 2.;
    for mount in &spec.wheel_mount {
        let rest_rotation = remote_wheel_rotation(mount.left);
        let transform = Transform::from_translation(mount.anchor)
            .with_rotation(rest_rotation)
            .with_scale(Vec3::new(diameter, spec.wheel_width, diameter));
        commands.spawn((
            Name::new("remote-wheel"),
            WorldAssetRoot(wheel_scene.clone()),
            transform,
            Visibility::Inherited,
            ChildOf(root),
            RemoteWheel {
                owner: root,
                steerable: mount.front,
                rest_rotation,
            },
        ));
    }
}

/// Rotation that puts a remote wheel's local Y axle along the car's X axis,
/// mirroring the joint axes in `car/src/joint.rs`: the left wheel's -Y and the
/// right wheel's +Y both point along car +X (the wheel mesh spins around Y).
pub(crate) fn remote_wheel_rotation(is_left: bool) -> Quat {
    let align = if is_left {
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)
    } else {
        Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2)
    };
    align * Quat::from_axis_angle(Vec3::Y, std::f32::consts::PI)
}

/// Height of a kind's visual parent origin above the ground, matching the
/// physical car spec used by `world/src/hijack.rs`.
pub(crate) fn vehicle_ground_offset(kind: VehicleKind) -> f32 {
    let dims = kind.dims();
    let wheels = kind.wheel_layout();
    let body_half_height = 0.35 * dims.height / VehicleKind::Sedan.dims().height;
    CarSpec::with_body(
        dims.width * 0.5,
        body_half_height,
        dims.length * 0.5,
        wheels.radius,
        wheels.width,
        1.,
        1.,
    )
    .ground_offset()
}

/// Moves remote roots to interpolated poses on the delayed server timeline.
pub(crate) fn interpolate_remote_players_system(
    time: Res<Time>,
    clock: Res<SignalClockOffset>,
    remotes: Res<RemotePlayers>,
    mut transforms: Query<&mut Transform, With<RemotePlayer>>,
) {
    let render_time =
        time.elapsed_secs_f64() + clock.0 - INTERPOLATION_DELAY_SECS;
    for entry in remotes.map.values() {
        let Some(sample) = entry.buffer.sample(render_time) else {
            continue;
        };
        if let Ok(mut transform) = transforms.get_mut(entry.entity) {
            transform.translation = sample.position;
            transform.rotation = sample.rotation;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn sample(time: f64, position: Vec3, rotation: Quat) -> PoseSample {
        PoseSample {
            time,
            position,
            rotation,
        }
    }

    #[test]
    fn interpolation_lerps_position_and_slerps_rotation() {
        let mut buffer = PoseBuffer::default();
        buffer.push(sample(1.0, Vec3::ZERO, Quat::IDENTITY));
        buffer.push(sample(
            2.0,
            Vec3::new(4.0, 2.0, 0.0),
            Quat::from_rotation_y(FRAC_PI_2),
        ));

        let mid = buffer.sample(1.5).expect("mid pose");
        assert!(mid.position.abs_diff_eq(Vec3::new(2.0, 1.0, 0.0), 1e-5));
        let expected = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        assert!(mid.rotation.dot(expected).abs() > 0.9999);
        assert!(mid.rotation.is_normalized());
    }

    #[test]
    fn sample_clamps_before_first_and_after_last() {
        let mut buffer = PoseBuffer::default();
        buffer.push(sample(5.0, Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY));
        buffer.push(sample(6.0, Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY));

        let early = buffer.sample(0.0).expect("early");
        assert_eq!(early.position, Vec3::new(1.0, 0.0, 0.0));
        let late = buffer.sample(99.0).expect("late");
        assert_eq!(late.position, Vec3::new(2.0, 0.0, 0.0));
        assert!(PoseBuffer::default().sample(1.0).is_none());
    }

    #[test]
    fn large_jump_clears_history_and_snaps() {
        let mut buffer = PoseBuffer::default();
        buffer.push(sample(1.0, Vec3::ZERO, Quat::IDENTITY));
        buffer.push(sample(2.0, Vec3::new(25.0, 0.0, 0.0), Quat::IDENTITY));

        // The old path is discarded and even an earlier render time snaps to the jump.
        let snapped = buffer.sample(1.0).expect("snapped");
        assert_eq!(snapped.position, Vec3::new(25.0, 0.0, 0.0));

        let a = sample(0.0, Vec3::ZERO, Quat::IDENTITY);
        let b = sample(1.0, Vec3::new(11.0, 0.0, 0.0), Quat::IDENTITY);
        let direct = interpolate_pair(a, b, 0.5);
        assert_eq!(direct.position, b.position);
    }

    #[test]
    fn duplicate_and_older_times_keep_latest_pose() {
        let mut buffer = PoseBuffer::default();
        buffer.push(sample(1.0, Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY));
        buffer.push(sample(1.5, Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY));
        // Older sample is ignored.
        buffer.push(sample(1.2, Vec3::new(99.0, 0.0, 0.0), Quat::IDENTITY));
        let pose = buffer.sample(2.0).expect("latest");
        assert_eq!(pose.position, Vec3::new(2.0, 0.0, 0.0));
        // Equal time replaces the last sample.
        buffer.push(sample(1.5, Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY));
        let pose = buffer.sample(2.0).expect("replaced");
        assert_eq!(pose.position, Vec3::new(3.0, 0.0, 0.0));
    }

    #[test]
    fn vehicle_ground_offset_matches_hijack_spec() {
        for kind in VehicleKind::ALL {
            let dims = kind.dims();
            let wheels = kind.wheel_layout();
            let hh = 0.35 * dims.height / VehicleKind::Sedan.dims().height;
            let expected = CarSpec::with_body(
                dims.width * 0.5,
                hh,
                dims.length * 0.5,
                wheels.radius,
                wheels.width,
                45.,
                1560.,
            )
            .with_axles(wheels.half_track, wheels.front_z, wheels.physical_rear_z())
            .ground_offset();
            assert!((vehicle_ground_offset(kind) - expected).abs() < 1e-6);
            assert!(vehicle_ground_offset(kind) > 0.0);
        }
    }
}
