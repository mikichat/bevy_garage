// 서버가 계산한 NPC 자세를 받아 퍼펫으로 표시하고, 만료·제거·탈취·권한 전환을 처리하는 모듈
use std::collections::{HashMap, HashSet, VecDeque};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_garage_net::{
    encode, ClientMessage, NpcCarState, NpcId, NpcPedState, NPC_HZ, NPC_TIMEOUT_SECS, RELIABLE,
};
use bevy_garage_world::{
    spawn_car_puppet, spawn_ped_puppet, HijackRequest, NpcAuthority, NpcCar, NpcCarPose, NpcPedPose,
    Pedestrian, PedestrianAssets, SignalClockOffset, VehicleKind, VehicleModels, PED_LOOKS,
};
use renet::DefaultChannel;

use crate::NetConnection;

/// Delay between the newest received NPC pose and the pose shown on screen.
/// NPCs arrive at NPC_HZ (15 Hz), so one lost message doubles the gap to
/// 2 / NPC_HZ = 0.133 s. The remote player delay of 0.1 s would run past the
/// newest sample and freeze during that gap, so NPCs use two intervals plus a
/// small 1/60 s margin.
pub(crate) const NPC_INTERPOLATION_DELAY_SECS: f64 = 2.0 / NPC_HZ as f64 + 1.0 / 60.0;
/// Position jumps larger than this are teleports and snap instead of blending.
const NPC_TELEPORT_DISTANCE: f32 = 10.0;
/// Maximum samples kept per NPC (about two seconds at NPC_HZ).
const MAX_SAMPLES: usize = 32;
/// Maximum number of removed NPC ids remembered to reject late messages.
pub(crate) const MAX_REMOVED_IDS: usize = 4096;
/// Channel used for client-to-server hijack notices.
pub(crate) const HIJACK_CHANNEL: DefaultChannel = RELIABLE;

/// Spawns puppet entities. Production points at the world crate functions;
/// tests replace it with a version that creates real test entities.
#[derive(Resource, Clone, Copy)]
pub(crate) struct NpcPuppetSpawner {
    pub car: fn(&mut Commands, &VehicleModels, NpcCarPose) -> Entity,
    pub ped: fn(&mut Commands, &PedestrianAssets, NpcPedPose) -> Entity,
}

impl Default for NpcPuppetSpawner {
    fn default() -> Self {
        Self {
            car: spawn_car_puppet,
            ped: spawn_ped_puppet,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CarSample {
    time: f64,
    kind: u8,
    color: u8,
    ground: Vec3,
    yaw: f32,
    speed: f32,
}

impl CarSample {
    fn from_state(world_time: f64, state: &NpcCarState) -> Self {
        Self {
            time: world_time,
            kind: state.kind,
            color: state.color,
            ground: Vec3::new(
                state.xz_cm[0] as f32 / 100.0,
                0.0,
                state.xz_cm[1] as f32 / 100.0,
            ),
            yaw: yaw_from_units(state.yaw),
            speed: state.speed_cm as f32 / 100.0,
        }
    }

    fn pose(&self, color_count: usize) -> NpcCarPose {
        let kind = VehicleKind::ALL
            .get(self.kind as usize)
            .copied()
            .unwrap_or(VehicleKind::Sedan);
        NpcCarPose {
            kind,
            color_index: (self.color as usize) % color_count.max(1),
            ground: self.ground,
            yaw: self.yaw,
            speed: self.speed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PedSample {
    time: f64,
    look: u8,
    position: Vec3,
    yaw: f32,
    swing: f32,
    roll: f32,
}

impl PedSample {
    fn from_state(world_time: f64, state: &NpcPedState) -> Self {
        Self {
            time: world_time,
            look: state.look % PED_LOOKS.max(1),
            position: Vec3::new(
                state.pos_cm[0] as f32 / 100.0,
                state.pos_cm[1] as f32 / 100.0,
                state.pos_cm[2] as f32 / 100.0,
            ),
            yaw: yaw_from_units(state.yaw),
            swing: (state.swing as f32 / 127.0).clamp(-1.0, 1.0),
            roll: (state.roll as f32 / 127.0).clamp(-1.0, 1.0),
        }
    }

    fn pose(&self) -> NpcPedPose {
        NpcPedPose {
            look: self.look % PED_LOOKS.max(1),
            position: self.position,
            yaw: self.yaw,
            swing: self.swing,
            roll: self.roll,
        }
    }
}

fn yaw_from_units(units: u16) -> f32 {
    (units as f32 / 65536.0) * std::f32::consts::TAU
}

fn wrap_signed(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    a + wrap_signed(b - a) * t
}

trait NpcSample: Copy {
    fn time(&self) -> f64;
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self;
    fn is_teleport(a: &Self, b: &Self) -> bool;
}

impl NpcSample for CarSample {
    fn time(&self) -> f64 {
        self.time
    }

    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        Self {
            time: b.time,
            kind: b.kind,
            color: b.color,
            ground: a.ground.lerp(b.ground, t),
            yaw: lerp_angle(a.yaw, b.yaw, t),
            speed: a.speed + (b.speed - a.speed) * t,
        }
    }

    fn is_teleport(a: &Self, b: &Self) -> bool {
        a.ground.distance(b.ground) > NPC_TELEPORT_DISTANCE
    }
}

impl NpcSample for PedSample {
    fn time(&self) -> f64 {
        self.time
    }

    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        Self {
            time: b.time,
            look: b.look,
            position: a.position.lerp(b.position, t),
            yaw: lerp_angle(a.yaw, b.yaw, t),
            swing: a.swing + (b.swing - a.swing) * t,
            roll: a.roll + (b.roll - a.roll) * t,
        }
    }

    fn is_teleport(a: &Self, b: &Self) -> bool {
        a.position.distance(b.position) > NPC_TELEPORT_DISTANCE
    }
}

/// Pose history for one NPC. Samples must be pushed in server time order;
/// older samples are ignored and equal-time samples replace the last one.
#[derive(Clone, Debug)]
struct NpcPoseBuffer<T: NpcSample> {
    samples: VecDeque<T>,
}

impl<T: NpcSample> Default for NpcPoseBuffer<T> {
    fn default() -> Self {
        Self {
            samples: VecDeque::new(),
        }
    }
}

impl<T: NpcSample> NpcPoseBuffer<T> {
    fn push(&mut self, sample: T) {
        if let Some(last) = self.samples.back().copied() {
            if sample.time() < last.time() {
                return;
            }
            if T::is_teleport(&last, &sample) {
                // Teleport: forget the old path so the next sample snaps.
                self.samples.clear();
            } else if sample.time() == last.time() {
                self.samples.pop_back();
            }
        }
        self.samples.push_back(sample);
        while self.samples.len() > MAX_SAMPLES {
            self.samples.pop_front();
        }
    }

    fn sample(&self, render_time: f64) -> Option<T> {
        let first = *self.samples.front()?;
        if self.samples.len() == 1 || render_time <= first.time() {
            return Some(first);
        }
        let last = *self.samples.back()?;
        if render_time >= last.time() {
            return Some(last);
        }
        let mut previous = first;
        for &next in self.samples.iter().skip(1) {
            if next.time() >= render_time {
                let span = next.time() - previous.time();
                if span <= f64::EPSILON {
                    return Some(next);
                }
                if T::is_teleport(&previous, &next) {
                    return Some(next);
                }
                let t = ((render_time - previous.time()) / span).clamp(0.0, 1.0) as f32;
                return Some(T::interpolate(&previous, &next, t));
            }
            previous = next;
        }
        Some(last)
    }
}

#[derive(Clone, Debug)]
struct NpcEntry<T: NpcSample> {
    entity: Option<Entity>,
    buffer: NpcPoseBuffer<T>,
    last_seen: f64,
}

impl<T: NpcSample> NpcEntry<T> {
    fn new(sample: T, now: f64) -> Self {
        let mut buffer = NpcPoseBuffer::default();
        buffer.push(sample);
        Self {
            entity: None,
            buffer,
            last_seen: now,
        }
    }
}

/// Server NPCs currently displayed, their pose history and removed-id memory.
#[derive(Resource, Default)]
pub(crate) struct ServerNpcs {
    cars: HashMap<NpcId, NpcEntry<CarSample>>,
    peds: HashMap<NpcId, NpcEntry<PedSample>>,
    removed_ids: HashSet<NpcId>,
    removed_order: VecDeque<NpcId>,
}

impl ServerNpcs {
    pub(crate) fn tracks(&self, entity: Entity) -> bool {
        self.cars
            .values()
            .any(|entry| entry.entity == Some(entity))
            || self
                .peds
                .values()
                .any(|entry| entry.entity == Some(entity))
    }

    fn remember_removed(&mut self, id: NpcId) {
        if !self.removed_ids.insert(id) {
            return;
        }
        self.removed_order.push_back(id);
        while self.removed_order.len() > MAX_REMOVED_IDS {
            if let Some(old) = self.removed_order.pop_front() {
                self.removed_ids.remove(&old);
            }
        }
    }

    fn clear_removed(&mut self) {
        self.removed_ids.clear();
        self.removed_order.clear();
    }

    fn take_hijacked_car(&mut self, entity: Entity) -> Option<NpcId> {
        let id = self
            .cars
            .iter()
            .find_map(|(id, entry)| (entry.entity == Some(entity)).then_some(*id))?;
        self.cars.remove(&id);
        self.remember_removed(id);
        Some(id)
    }

    /// Applies one independent Npcs message: refreshes mentioned NPCs,
    /// ignoring tombstoned ids and keeping newest samples on out-of-order data.
    pub(crate) fn apply_message(
        &mut self,
        commands: &mut Commands,
        world_time: f64,
        cars: &[NpcCarState],
        peds: &[NpcPedState],
        now_local: f64,
    ) {
        if !world_time.is_finite() {
            return;
        }
        for car in cars {
            if self.removed_ids.contains(&car.id) {
                continue;
            }
            if let Some(old) = self.peds.remove(&car.id) {
                despawn_if_present(commands, old.entity);
            }
            let sample = CarSample::from_state(world_time, car);
            if let Some(entry) = self.cars.get_mut(&car.id) {
                entry.buffer.push(sample);
                entry.last_seen = now_local;
            } else {
                self.cars.insert(car.id, NpcEntry::new(sample, now_local));
            }
        }
        for ped in peds {
            if self.removed_ids.contains(&ped.id) {
                continue;
            }
            if let Some(old) = self.cars.remove(&ped.id) {
                despawn_if_present(commands, old.entity);
            }
            let sample = PedSample::from_state(world_time, ped);
            if let Some(entry) = self.peds.get_mut(&ped.id) {
                entry.buffer.push(sample);
                entry.last_seen = now_local;
            } else {
                self.peds.insert(ped.id, NpcEntry::new(sample, now_local));
            }
        }
    }

    /// Removes an NPC immediately and remembers its id so late Npcs cannot revive it.
    pub(crate) fn remove_and_tombstone(&mut self, commands: &mut Commands, id: NpcId) {
        if let Some(entry) = self.cars.remove(&id) {
            despawn_if_present(commands, entry.entity);
        }
        if let Some(entry) = self.peds.remove(&id) {
            despawn_if_present(commands, entry.entity);
        }
        self.remember_removed(id);
    }

    fn expire(&mut self, commands: &mut Commands, now: f64) {
        let stale_cars: Vec<NpcId> = self
            .cars
            .iter()
            .filter(|(_, entry)| now - entry.last_seen > NPC_TIMEOUT_SECS)
            .map(|(id, _)| *id)
            .collect();
        for id in stale_cars {
            if let Some(entry) = self.cars.remove(&id) {
                despawn_if_present(commands, entry.entity);
            }
        }
        let stale_peds: Vec<NpcId> = self
            .peds
            .iter()
            .filter(|(_, entry)| now - entry.last_seen > NPC_TIMEOUT_SECS)
            .map(|(id, _)| *id)
            .collect();
        for id in stale_peds {
            if let Some(entry) = self.peds.remove(&id) {
                despawn_if_present(commands, entry.entity);
            }
        }
    }

    fn clear(&mut self, commands: &mut Commands) {
        for (_, entry) in self.cars.drain() {
            despawn_if_present(commands, entry.entity);
        }
        for (_, entry) in self.peds.drain() {
            despawn_if_present(commands, entry.entity);
        }
        self.clear_removed();
    }
}

pub(crate) fn despawn_if_present(commands: &mut Commands, entity: Option<Entity>) {
    let Some(entity) = entity else {
        return;
    };
    if entity == Entity::PLACEHOLDER {
        return;
    }
    if let Ok(mut entity_commands) = commands.get_entity(entity) {
        entity_commands.try_despawn();
    }
}

type LocalNpcQuery<'w, 's> = Query<'w, 's, Entity, Or<(With<NpcCar>, With<Pedestrian>)>>;

/// Authority, puppet registry and local NPC query bundled so a message system
/// stays within Bevy's system parameter limit.
#[derive(SystemParam)]
pub(crate) struct NpcWelcomeContext<'w, 's> {
    pub authority: ResMut<'w, NpcAuthority>,
    pub server_npcs: ResMut<'w, ServerNpcs>,
    pub local_npcs: LocalNpcQuery<'w, 's>,
}

/// Switches to server NPCs on Welcome: despawns local NPC cars and pedestrians,
/// keeping any already tracked server puppets if Welcome repeats.
pub(crate) fn on_welcome(
    commands: &mut Commands,
    authority: &mut NpcAuthority,
    npcs: &mut ServerNpcs,
    npc_entities: impl Iterator<Item = Entity>,
) {
    *authority = NpcAuthority::Remote;
    for entity in npc_entities {
        if !npcs.tracks(entity) {
            if let Ok(mut entity_commands) = commands.get_entity(entity) {
                entity_commands.try_despawn();
            }
        }
    }
}

/// Disconnect: despawns every server NPC, clears tombstones and returns to Local.
pub(crate) fn on_disconnect(
    commands: &mut Commands,
    authority: &mut NpcAuthority,
    npcs: &mut ServerNpcs,
) {
    npcs.clear(commands);
    *authority = NpcAuthority::Local;
}

/// Spawns pending puppets once assets exist and writes each interpolated pose.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_and_interpolate(
    commands: &mut Commands,
    render_time: f64,
    models: Option<&VehicleModels>,
    ped_assets: Option<&PedestrianAssets>,
    spawner: &NpcPuppetSpawner,
    npcs: &mut ServerNpcs,
    car_poses: &mut Query<&mut NpcCarPose>,
    ped_poses: &mut Query<&mut NpcPedPose>,
) {
    let color_count = models.map(|models| models.color_count().max(1)).unwrap_or(1);
    for entry in npcs.cars.values_mut() {
        let Some(sample) = entry.buffer.sample(render_time) else {
            continue;
        };
        let pose = sample.pose(color_count);
        if let Some(entity) = entry.entity {
            if let Ok(mut current) = car_poses.get_mut(entity) {
                *current = pose;
            }
        } else if let Some(models) = models {
            let entity = (spawner.car)(commands, models, pose);
            if entity != Entity::PLACEHOLDER {
                entry.entity = Some(entity);
            }
        }
    }
    for entry in npcs.peds.values_mut() {
        let Some(sample) = entry.buffer.sample(render_time) else {
            continue;
        };
        let pose = sample.pose();
        if let Some(entity) = entry.entity {
            if let Ok(mut current) = ped_poses.get_mut(entity) {
                *current = pose;
            }
        } else if let Some(assets) = ped_assets {
            let entity = (spawner.ped)(commands, assets, pose);
            if entity != Entity::PLACEHOLDER {
                entry.entity = Some(entity);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_server_npcs_system(
    mut commands: Commands,
    time: Res<Time>,
    clock: Res<SignalClockOffset>,
    models: Option<Res<VehicleModels>>,
    ped_assets: Option<Res<PedestrianAssets>>,
    spawner: Res<NpcPuppetSpawner>,
    mut npcs: ResMut<ServerNpcs>,
    mut car_poses: Query<&mut NpcCarPose>,
    mut ped_poses: Query<&mut NpcPedPose>,
) {
    let render_time = time.elapsed_secs_f64() + clock.0 - NPC_INTERPOLATION_DELAY_SECS;
    spawn_and_interpolate(
        &mut commands,
        render_time,
        models.as_deref(),
        ped_assets.as_deref(),
        &spawner,
        &mut npcs,
        &mut car_poses,
        &mut ped_poses,
    );
}

pub(crate) fn expire_server_npcs_system(
    mut commands: Commands,
    time: Res<Time>,
    mut npcs: ResMut<ServerNpcs>,
) {
    npcs.expire(&mut commands, time.elapsed_secs_f64());
}

pub(crate) fn hijack_npc_message(id: NpcId) -> ClientMessage {
    ClientMessage::HijackNpc { id }
}

/// Tells the server when the player hijacks a server NPC car. hijack_system
/// owns despawning the entity, so this system only updates NPC bookkeeping and
/// never touches the entity, which keeps any system order safe.
pub(crate) fn hijack_npc_system(
    mut requests: MessageReader<HijackRequest>,
    mut connection_res: Option<ResMut<NetConnection>>,
    mut npcs: ResMut<ServerNpcs>,
) {
    for request in requests.read() {
        let Some(id) = npcs.take_hijacked_car(request.npc) else {
            continue;
        };
        let Some(connection) = connection_res.as_deref_mut() else {
            continue;
        };
        if !connection.client.is_connected() {
            continue;
        }
        connection
            .client
            .send_message(HIJACK_CHANNEL, encode(&hijack_npc_message(id)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use bevy::time::TimeUpdateStrategy;
    use bevy_garage_car::CarRes;
    use bevy_garage_net::{decode, ServerMessage};
    use bevy_garage_world::{
        ActiveChunks, RoadGraph, BLOCK, GRID,
    };

    use crate::{
        cleanup_disconnected, net_message_system, ClockSync, NetConfig, NetInbox, NetSession,
        RemotePlayers,
    };

    const UPKEEP: f64 = 0.1;

    #[derive(Resource, Default)]
    struct DisconnectFlag(bool);

    #[allow(clippy::too_many_arguments)]
    fn disconnect_when_flagged(
        mut commands: Commands,
        mut flag: ResMut<DisconnectFlag>,
        mut session: ResMut<NetSession>,
        mut clock_sync: ResMut<ClockSync>,
        mut clock: ResMut<SignalClockOffset>,
        mut remotes: ResMut<RemotePlayers>,
        mut authority: ResMut<NpcAuthority>,
        mut server_npcs: ResMut<ServerNpcs>,
    ) {
        if !flag.0 {
            return;
        }
        flag.0 = false;
        cleanup_disconnected(
            &mut commands,
            &mut session,
            &mut clock_sync,
            &mut clock,
            &mut remotes,
            &mut authority,
            &mut server_npcs,
        );
    }

    fn test_spawn_car(commands: &mut Commands, _models: &VehicleModels, pose: NpcCarPose) -> Entity {
        let state = NpcCar {
            edge: 0,
            from: 0,
            progress: 0.0,
            speed: pose.speed,
            cruise: pose.speed,
            next_edge: None,
            turn: None,
        };
        commands
            .spawn((
                state,
                pose,
                Transform::from_translation(pose.ground)
                    .with_rotation(Quat::from_rotation_y(pose.yaw)),
                Visibility::Inherited,
            ))
            .id()
    }

    fn placeholder_car_spawner(
        _commands: &mut Commands,
        _models: &VehicleModels,
        _pose: NpcCarPose,
    ) -> Entity {
        Entity::PLACEHOLDER
    }

    fn placeholder_ped_spawner(
        _commands: &mut Commands,
        _assets: &PedestrianAssets,
        _pose: NpcPedPose,
    ) -> Entity {
        Entity::PLACEHOLDER
    }

    fn test_spawn_ped(commands: &mut Commands, _assets: &PedestrianAssets, pose: NpcPedPose) -> Entity {
        commands
            .spawn((
                Pedestrian,
                pose,
                Transform::from_translation(pose.position),
                Visibility::Inherited,
            ))
            .id()
    }

    fn base_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<NpcAuthority>()
            .init_resource::<ServerNpcs>()
            .init_resource::<DisconnectFlag>()
            .insert_resource(NpcPuppetSpawner {
                car: test_spawn_car,
                ped: test_spawn_ped,
            })
            .insert_resource(SignalClockOffset::default())
            .insert_resource(NetConfig {
                server: "127.0.0.1:5000".parse().expect("test server address"),
                name: "tester".to_string(),
            })
            .insert_resource(NetSession {
                connected: true,
                ..default()
            })
            .init_resource::<NetInbox>()
            .init_resource::<crate::NetStatus>()
            .init_resource::<ClockSync>()
            .init_resource::<RemotePlayers>()
            .insert_resource(CarRes {
                car_scene: Some(Handle::default()),
                wheel_scene: Some(Handle::default()),
                show_rays: false,
            })
            .add_message::<HijackRequest>()
            .add_systems(
                Update,
                (
                    hijack_npc_system,
                    net_message_system,
                    interpolate_server_npcs_system,
                    expire_server_npcs_system,
                    disconnect_when_flagged,
                )
                    .chain(),
            );
        app
    }

    fn build_models(app: &mut App) -> VehicleModels {
        app.world_mut()
            .resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
                VehicleModels::build(&mut meshes, &mut materials)
            })
    }

    fn insert_models(app: &mut App) {
        let models = build_models(app);
        app.insert_resource(models);
    }

    fn pedestrian_assets_for_test() -> PedestrianAssets {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(RoadGraph::grid(GRID, BLOCK))
            .insert_resource(ActiveChunks(HashSet::from([IVec2::new(0, 0)])))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Update, bevy_garage_world::pedestrian_spawn_system);
        app.update();
        app.world_mut()
            .remove_resource::<PedestrianAssets>()
            .expect("pedestrian assets built")
    }

    fn set_time_step(app: &mut App, seconds: f64) {
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            seconds,
        )));
    }

    fn deliver(app: &mut App, message: ServerMessage) {
        app.world_mut().resource_mut::<NetInbox>().0.push(message);
        app.update();
    }

    fn update_at_render_time(app: &mut App, dt: f64, render_time: f64) {
        let elapsed_now = app.world().resource::<Time>().elapsed_secs_f64();
        let next_elapsed = elapsed_now + dt;
        set_time_step(app, dt);
        app.world_mut().resource_mut::<SignalClockOffset>().0 =
            render_time - next_elapsed + NPC_INTERPOLATION_DELAY_SECS;
        app.update();
    }

    fn welcome_message() -> ServerMessage {
        ServerMessage::Welcome {
            id: 1,
            slot: 0,
            world_time: 0.0,
        }
    }

    fn car_state(id: NpcId, x_m: f32, z_m: f32, yaw_units: u16, speed_mps: f32) -> NpcCarState {
        NpcCarState {
            id,
            kind: 0,
            color: 0,
            xz_cm: [(x_m * 100.0).round() as i32, (z_m * 100.0).round() as i32],
            yaw: yaw_units,
            speed_cm: (speed_mps * 100.0).round() as u16,
        }
    }

    fn ped_state(id: NpcId, x_m: f32, y_m: f32, z_m: f32, yaw_units: u16, swing: i8, roll: i8) -> NpcPedState {
        NpcPedState {
            id,
            look: 0,
            pos_cm: [
                (x_m * 100.0).round() as i32,
                (y_m * 100.0).round() as i32,
                (z_m * 100.0).round() as i32,
            ],
            yaw: yaw_units,
            swing,
            roll,
        }
    }

    fn car_entity(app: &App, id: NpcId) -> Option<Entity> {
        app.world().resource::<ServerNpcs>().cars.get(&id).and_then(|e| e.entity)
    }

    fn ped_entity(app: &App, id: NpcId) -> Option<Entity> {
        app.world().resource::<ServerNpcs>().peds.get(&id).and_then(|e| e.entity)
    }

    fn test_connection() -> NetConnection {
        let mut connection = NetConnection::connect("127.0.0.1:9".parse().expect("test address"))
            .expect("local udp socket");
        connection.client.set_connected();
        connection
    }

    fn car_pose_of(app: &mut App, entity: Entity) -> NpcCarPose {
        *app.world().entity(entity).get::<NpcCarPose>().expect("car pose")
    }

    fn ped_pose_of(app: &mut App, entity: Entity) -> NpcPedPose {
        *app.world().entity(entity).get::<NpcPedPose>().expect("ped pose")
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    // --- pure interpolation and conversion tests ---

    #[test]
    fn npc_interpolation_delay_covers_one_lost_message() {
        let interval = 1.0 / NPC_HZ as f64;
        assert!(NPC_INTERPOLATION_DELAY_SECS >= 2.0 * interval);
        let t0 = 10.0;
        let newest = t0 + interval;
        let next_arrival = t0 + 3.0 * interval; // one message lost at t0 + 2 * interval
        let render_time = next_arrival - NPC_INTERPOLATION_DELAY_SECS;
        assert!(
            render_time <= newest + 1e-9,
            "render time {render_time} runs past newest sample {newest} during a lost message"
        );
        // The old remote-player delay would run past the newest sample.
        assert!(next_arrival - 0.1 > newest);

        // Once the delayed message arrives, the two-interval gap still blends smoothly.
        let mut buffer = NpcPoseBuffer::<CarSample>::default();
        let sample = |time: f64, x: f32| CarSample {
            time,
            kind: 0,
            color: 0,
            ground: Vec3::new(x, 0.0, 0.0),
            yaw: 0.0,
            speed: 0.0,
        };
        buffer.push(sample(t0, 0.0));
        buffer.push(sample(t0 + interval, 2.0));
        buffer.push(sample(t0 + 3.0 * interval, 8.0));
        let gap_mid = buffer.sample(t0 + 2.0 * interval).expect("gap mid");
        assert!(approx(gap_mid.ground.x, 5.0, 1e-4));
    }

    #[test]
    fn car_buffer_interpolates_position_yaw_shortest_and_speed() {
        let mut buffer = NpcPoseBuffer::<CarSample>::default();
        buffer.push(CarSample {
            time: 1.0,
            kind: 1,
            color: 2,
            ground: Vec3::new(0.0, 0.0, 0.0),
            yaw: 170_f32.to_radians(),
            speed: 2.0,
        });
        buffer.push(CarSample {
            time: 2.0,
            kind: 3,
            color: 4,
            ground: Vec3::new(4.0, 0.0, 0.0),
            yaw: (-170_f32).to_radians(),
            speed: 6.0,
        });
        let mid = buffer.sample(1.5).expect("mid pose");
        assert!(mid.ground.abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 1e-5));
        assert!(approx(mid.speed, 4.0, 1e-5));
        assert_eq!((mid.kind, mid.color), (3, 4));
        // Shortest path from 170 to -170 degrees crosses 180, not 0.
        assert!(mid.yaw.cos() < -0.9999, "yaw {} rad", mid.yaw);
        assert!(mid.yaw.sin().abs() < 1e-4);
    }

    #[test]
    fn ped_buffer_interpolates_position_yaw_swing_roll_and_look() {
        let mut buffer = NpcPoseBuffer::<PedSample>::default();
        buffer.push(PedSample {
            time: 1.0,
            look: 1,
            position: Vec3::new(0.0, 0.0, 0.0),
            yaw: (-10_f32).to_radians(),
            swing: -1.0,
            roll: 0.0,
        });
        buffer.push(PedSample {
            time: 3.0,
            look: 7,
            position: Vec3::new(8.0, 1.0, -2.0),
            yaw: 10_f32.to_radians(),
            swing: 1.0,
            roll: 1.0,
        });
        let mid = buffer.sample(2.0).expect("mid pose");
        assert!(mid.position.abs_diff_eq(Vec3::new(4.0, 0.5, -1.0), 1e-5));
        assert!(approx(mid.yaw, 0.0, 1e-4), "yaw {} rad", mid.yaw);
        assert!(approx(mid.swing, 0.0, 1e-5));
        assert!(approx(mid.roll, 0.5, 1e-5));
        assert_eq!(mid.look, 7);
    }

    #[test]
    fn large_teleport_snaps_without_blending() {
        let mut cars = NpcPoseBuffer::<CarSample>::default();
        cars.push(CarSample {
            time: 1.0,
            kind: 0,
            color: 0,
            ground: Vec3::ZERO,
            yaw: 0.0,
            speed: 0.0,
        });
        cars.push(CarSample {
            time: 2.0,
            kind: 0,
            color: 0,
            ground: Vec3::new(50.0, 0.0, 0.0),
            yaw: 0.0,
            speed: 0.0,
        });
        // Old path is dropped, so even an earlier render time snaps to the new pose.
        let snapped = cars.sample(1.0).expect("snapped");
        assert!(snapped.ground.abs_diff_eq(Vec3::new(50.0, 0.0, 0.0), 1e-5));

        let mut peds = NpcPoseBuffer::<PedSample>::default();
        peds.push(PedSample {
            time: 1.0,
            look: 0,
            position: Vec3::ZERO,
            yaw: 0.0,
            swing: 0.0,
            roll: 0.0,
        });
        peds.push(PedSample {
            time: 2.0,
            look: 0,
            position: Vec3::new(0.0, 0.0, 40.0),
            yaw: 0.0,
            swing: 0.0,
            roll: 0.0,
        });
        let snapped_ped = peds.sample(1.5).expect("snapped ped");
        assert!(snapped_ped
            .position
            .abs_diff_eq(Vec3::new(0.0, 0.0, 40.0), 1e-5));
    }

    #[test]
    fn out_of_order_older_samples_are_ignored_and_equal_time_replaces() {
        let mut buffer = NpcPoseBuffer::<CarSample>::default();
        let sample = |time, x| CarSample {
            time,
            kind: 0,
            color: 0,
            ground: Vec3::new(x, 0.0, 0.0),
            yaw: 0.0,
            speed: 0.0,
        };
        buffer.push(sample(1.0, 0.0));
        buffer.push(sample(2.0, 4.0));
        buffer.push(sample(1.5, 100.0));
        let mid = buffer.sample(1.5).expect("mid");
        assert!(approx(mid.ground.x, 2.0, 1e-5));
        buffer.push(sample(2.0, 6.0));
        let at_two = buffer.sample(2.0).expect("replaced");
        assert!(approx(at_two.ground.x, 6.0, 1e-5));
    }

    #[test]
    fn invalid_server_values_are_clamped_or_defaulted() {
        let car = NpcCarState {
            id: 1,
            kind: 255,
            color: 250,
            xz_cm: [i32::MAX, i32::MIN],
            yaw: u16::MAX,
            speed_cm: u16::MAX,
        };
        let car_pose = CarSample::from_state(1.0, &car).pose(6);
        assert_eq!(car_pose.kind, VehicleKind::Sedan);
        assert!(car_pose.color_index < 6);
        assert!(car_pose.ground.is_finite());
        assert!(car_pose.yaw.is_finite());
        assert!(car_pose.speed.is_finite());

        let ped = NpcPedState {
            id: 2,
            look: 255,
            pos_cm: [i32::MAX, i32::MIN, i32::MAX],
            yaw: u16::MAX,
            swing: i8::MIN,
            roll: i8::MAX,
        };
        let ped_pose = PedSample::from_state(1.0, &ped).pose();
        assert!(ped_pose.look < PED_LOOKS);
        assert!(ped_pose.position.is_finite());
        assert!(ped_pose.yaw.is_finite());
        assert!(ped_pose.swing >= -1.0 && ped_pose.swing <= 1.0);
        assert!(ped_pose.roll >= -1.0 && ped_pose.roll <= 1.0);

        // Normal conversion: centimetres, 1/65536 turns and speed.
        let valid_car = NpcCarState {
            id: 3,
            kind: 2,
            color: 1,
            xz_cm: [125, -250],
            yaw: 16384,
            speed_cm: 150,
        };
        let converted = CarSample::from_state(1.0, &valid_car).pose(6);
        assert_eq!(converted.kind, VehicleKind::ALL[2]);
        assert_eq!(converted.color_index, 1);
        assert!(converted.ground.abs_diff_eq(Vec3::new(1.25, 0.0, -2.5), 1e-5));
        assert!(approx(converted.yaw, std::f32::consts::FRAC_PI_2, 1e-5));
        assert!(approx(converted.speed, 1.5, 1e-5));
    }

    #[test]
    fn removed_id_memory_is_bounded() {
        let mut npcs = ServerNpcs::default();
        for id in 0..(MAX_REMOVED_IDS as u32 + 5) {
            npcs.remember_removed(id);
        }
        assert_eq!(npcs.removed_ids.len(), MAX_REMOVED_IDS);
        assert_eq!(npcs.removed_order.len(), MAX_REMOVED_IDS);
        assert!(!npcs.removed_ids.contains(&0));
        assert!(npcs.removed_ids.contains(&(MAX_REMOVED_IDS as u32 + 4)));
        npcs.clear_removed();
        assert!(npcs.removed_ids.is_empty());
        assert!(npcs.removed_order.is_empty());
    }

    // --- system and lifecycle tests ---

    #[test]
    fn welcome_switches_to_remote_and_despawns_local_npcs() {
        let mut app = base_app();
        let local_car = app
            .world_mut()
            .spawn((
                NpcCar {
                    edge: 0,
                    from: 0,
                    progress: 0.0,
                    speed: 0.0,
                    cruise: 0.0,
                    next_edge: None,
                    turn: None,
                },
                Transform::default(),
            ))
            .id();
        let local_ped = app
            .world_mut()
            .spawn((Pedestrian, Transform::default()))
            .id();
        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Local);

        deliver(&mut app, welcome_message());
        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Remote);
        assert!(app.world().get_entity(local_car).is_err());
        assert!(app.world().get_entity(local_ped).is_err());
    }

    #[test]
    fn connection_failure_without_welcome_stays_local_and_keeps_local_npcs() {
        let mut app = base_app();
        app.world_mut().resource_mut::<NetSession>().connected = false;
        let local_car = app
            .world_mut()
            .spawn((
                NpcCar {
                    edge: 0,
                    from: 0,
                    progress: 0.0,
                    speed: 0.0,
                    cruise: 0.0,
                    next_edge: None,
                    turn: None,
                },
                Transform::default(),
            ))
            .id();
        let local_ped = app
            .world_mut()
            .spawn((Pedestrian, Transform::default()))
            .id();
        set_time_step(&mut app, 0.1);
        app.update();
        app.update();
        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Local);
        assert!(app.world().get_entity(local_car).is_ok());
        assert!(app.world().get_entity(local_ped).is_ok());
    }

    #[test]
    fn repeated_welcome_keeps_tracked_server_puppets() {
        let mut app = base_app();
        insert_models(&mut app);
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(1, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        let puppet = car_entity(&app, 1).expect("puppet spawned");
        deliver(&mut app, welcome_message());
        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Remote);
        assert!(app.world().get_entity(puppet).is_ok());
        assert_eq!(car_entity(&app, 1), Some(puppet));
    }

    #[test]
    fn disconnect_clears_server_npcs_remembers_nothing_and_returns_local() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(test_connection());
        let ped_assets = pedestrian_assets_for_test();
        app.insert_resource(ped_assets);
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(7, 1.0, 2.0, 0, 3.0)],
                peds: vec![ped_state(8, 3.0, 0.0, 4.0, 0, 0, 0)],
            },
        );
        let car = car_entity(&app, 7).expect("car puppet");
        let ped = ped_entity(&app, 8).expect("ped puppet");
        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Remote);

        app.world_mut()
            .resource_mut::<DisconnectFlag>()
            .0 = true;
        set_time_step(&mut app, 0.1);
        app.update();

        assert_eq!(*app.world().resource::<NpcAuthority>(), NpcAuthority::Local);
        assert!(app.world().get_entity(car).is_err());
        assert!(app.world().get_entity(ped).is_err());
        let npcs = app.world().resource::<ServerNpcs>();
        assert!(npcs.cars.is_empty());
        assert!(npcs.peds.is_empty());
        assert!(npcs.removed_ids.is_empty());
        assert!(npcs.removed_order.is_empty());
        assert!(app.world().get_resource::<NetConnection>().is_none());
    }

    #[test]
    fn npcs_message_spawns_and_interpolates_car_and_ped_components() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        deliver(&mut app, welcome_message());

        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(10, 0.0, 0.0, 0, 0.0)],
                peds: vec![ped_state(11, 0.0, 0.0, 0.0, 0, 0, 0)],
            },
        );
        let car = car_entity(&app, 10).expect("car spawned");
        let ped = ped_entity(&app, 11).expect("ped spawned");
        assert!(app.world().get_entity(car).is_ok());
        assert!(app.world().get_entity(ped).is_ok());

        // Second pose: 90 degrees yaw, 4 m ahead, faster; ped changes look/swing/roll.
        let mut car_b = car_state(10, 4.0, 0.0, 16384, 4.0);
        car_b.kind = 2;
        car_b.color = 250;
        let mut ped_b = ped_state(11, 4.0, 0.0, 0.0, 16384, 127, 127);
        ped_b.look = 5;
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.2,
                cars: vec![car_b],
                peds: vec![ped_b],
            },
        );

        update_at_render_time(&mut app, 0.05, 10.1);
        let color_count = app
            .world()
            .resource::<VehicleModels>()
            .color_count()
            .max(1);
        let car_pose = car_pose_of(&mut app, car);
        assert_eq!(car_pose.kind, VehicleKind::ALL[2]);
        assert_eq!(car_pose.color_index, 250 % color_count);
        assert!(car_pose.ground.abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 0.05));
        assert!(approx(car_pose.yaw, std::f32::consts::FRAC_PI_4, 0.02));
        assert!(approx(car_pose.speed, 2.0, 0.05));

        let ped_pose = ped_pose_of(&mut app, ped);
        assert_eq!(ped_pose.look, 5);
        assert!(ped_pose.position.abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 0.05));
        assert!(approx(ped_pose.yaw, std::f32::consts::FRAC_PI_4, 0.02));
        assert!(approx(ped_pose.swing, 0.5, 0.02));
        assert!(approx(ped_pose.roll, 0.5, 0.02));
    }

    #[test]
    fn split_messages_are_independent_and_older_messages_do_not_regress_poses() {
        let mut app = base_app();
        insert_models(&mut app);
        deliver(&mut app, welcome_message());

        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(1, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(2, 10.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        let car1 = car_entity(&app, 1).expect("car 1");
        let car2 = car_entity(&app, 2).expect("car 2");
        assert_ne!(car1, car2);

        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.2,
                cars: vec![car_state(1, 4.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        // A late, older message mentions car 1 at an old spot and introduces car 3.
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![
                    car_state(1, -100.0, 0.0, 0, 0.0),
                    car_state(3, 20.0, 0.0, 0, 0.0),
                ],
                peds: vec![],
            },
        );
        let car3 = car_entity(&app, 3).expect("car 3 introduced by late message");

        update_at_render_time(&mut app, 0.05, 10.2);
        let pose1 = car_pose_of(&mut app, car1);
        assert!(
            pose1.ground.abs_diff_eq(Vec3::new(4.0, 0.0, 0.0), 0.05),
            "car 1 regressed to {:?}",
            pose1.ground
        );
        assert!(car_pose_of(&mut app, car2)
            .ground
            .abs_diff_eq(Vec3::new(10.0, 0.0, 0.0), 0.05));
        assert!(car_pose_of(&mut app, car3)
            .ground
            .abs_diff_eq(Vec3::new(20.0, 0.0, 0.0), 0.05));
    }

    #[test]
    fn timeout_uses_local_elapsed_time_and_removes_entities() {
        let mut app = base_app();
        insert_models(&mut app);
        set_time_step(&mut app, UPKEEP);
        deliver(&mut app, welcome_message()); // elapsed 0.1
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 0.0,
                cars: vec![
                    car_state(1, 0.0, 0.0, 0, 0.0),
                    car_state(2, 5.0, 0.0, 0, 0.0),
                ],
                peds: vec![],
            },
        ); // elapsed 0.2, both last seen here
        let car1 = car_entity(&app, 1).expect("car 1");
        let car2 = car_entity(&app, 2).expect("car 2");

        for _ in 0..7 {
            app.update(); // elapsed 0.9
        }
        // Mention only car 1 with a stale server world_time; timeout is local.
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 0.0,
                cars: vec![car_state(1, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        ); // elapsed 1.0; car 2 age 0.8
        assert!(app.world().resource::<ServerNpcs>().cars.contains_key(&2));

        for _ in 0..3 {
            app.update(); // elapsed 1.3; car 2 age 1.1, car 1 age 0.3
        }
        assert!(app.world().get_entity(car2).is_err());
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&2));
        assert!(app.world().get_entity(car1).is_ok());
        assert!(app.world().resource::<ServerNpcs>().cars.contains_key(&1));

        // Car 1 expires after its own timeout even with no further messages.
        for _ in 0..9 {
            app.update(); // elapsed 2.2; car 1 age 1.2
        }
        assert!(app.world().get_entity(car1).is_err());
        assert!(app.world().resource::<ServerNpcs>().cars.is_empty());
    }

    #[test]
    fn npc_removed_despawns_immediately_and_blocks_late_revival() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(5, 0.0, 0.0, 0, 0.0)],
                peds: vec![ped_state(6, 2.0, 0.0, 2.0, 0, 0, 0)],
            },
        );
        let car = car_entity(&app, 5).expect("car");
        let ped = ped_entity(&app, 6).expect("ped");

        deliver(&mut app, ServerMessage::NpcRemoved { id: 5 });
        assert!(app.world().get_entity(car).is_err());
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&5));
        assert!(app.world().resource::<ServerNpcs>().removed_ids.contains(&5));
        assert!(app.world().get_entity(ped).is_ok());

        // Late message still mentioning the removed id must not revive it.
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.1,
                cars: vec![car_state(5, 1.0, 0.0, 0, 0.0)],
                peds: vec![ped_state(6, 2.5, 0.0, 2.0, 0, 0, 0)],
            },
        );
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&5));
        assert!(car_entity(&app, 5).is_none());
        assert!(app.world().resource::<ServerNpcs>().peds.contains_key(&6));

        // NpcRemoved for an unseen id is remembered too.
        deliver(&mut app, ServerMessage::NpcRemoved { id: 77 });
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.2,
                cars: vec![car_state(77, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&77));
    }

    #[test]
    fn hijack_sends_reliable_notice_tombstones_and_survives_despawned_entity() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        app.insert_resource(test_connection());
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![
                    car_state(7, 1.0, 2.0, 0, 3.0),
                    car_state(9, 5.0, 6.0, 0, 0.0),
                ],
                peds: vec![ped_state(8, 3.0, 0.0, 4.0, 0, 0, 0)],
            },
        );
        let car = car_entity(&app, 7).expect("car 7");
        let car9 = car_entity(&app, 9).expect("car 9");
        let ped = ped_entity(&app, 8).expect("ped 8");
        // Clear any initial packets so only hijack notices are observed.
        let _ = app
            .world_mut()
            .resource_mut::<NetConnection>()
            .client
            .get_packets_to_send();

        let request = |npc: Entity| HijackRequest {
            npc,
            transform: Transform::from_xyz(1.0, 0.0, 2.0),
            speed: 3.0,
            kind: VehicleKind::Sedan,
            color_index: 0,
        };
        let _ = app.world_mut().write_message(request(car));
        set_time_step(&mut app, 0.1);
        app.update();

        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&7));
        assert!(app.world().resource::<ServerNpcs>().removed_ids.contains(&7));
        let packets = app
            .world_mut()
            .resource_mut::<NetConnection>()
            .client
            .get_packets_to_send();
        assert!(!packets.is_empty(), "hijack notice was not queued for sending");

        // Late Npcs cannot revive the hijacked car.
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.1,
                cars: vec![car_state(7, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&7));

        // Duplicate request for the removed id does nothing.
        let _ = app.world_mut().write_message(request(car));
        app.update();
        let packets = app
            .world_mut()
            .resource_mut::<NetConnection>()
            .client
            .get_packets_to_send();
        assert!(packets.is_empty());

        // A ped entity and a local (untracked) NPC car are ignored.
        let local_car = app
            .world_mut()
            .spawn((
                NpcCar {
                    edge: 0,
                    from: 0,
                    progress: 0.0,
                    speed: 0.0,
                    cruise: 0.0,
                    next_edge: None,
                    turn: None,
                },
                Transform::default(),
            ))
            .id();
        let _ = app.world_mut().write_message(request(ped));
        let _ = app.world_mut().write_message(request(local_car));
        app.update();
        let packets = app
            .world_mut()
            .resource_mut::<NetConnection>()
            .client
            .get_packets_to_send();
        assert!(packets.is_empty());
        assert!(app.world().resource::<ServerNpcs>().peds.contains_key(&8));

        // hijack_system may already have despawned the entity before our system runs.
        app.world_mut().entity_mut(car9).despawn();
        let _ = app.world_mut().write_message(request(car9));
        app.update();
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&9));
        assert!(app.world().resource::<ServerNpcs>().removed_ids.contains(&9));
        let packets = app
            .world_mut()
            .resource_mut::<NetConnection>()
            .client
            .get_packets_to_send();
        assert!(!packets.is_empty());

        let hijack_channel: u8 = HIJACK_CHANNEL.into();
        let reliable_channel: u8 = RELIABLE.into();
        assert_eq!(hijack_channel, reliable_channel);
        assert_eq!(
            hijack_npc_message(42),
            ClientMessage::HijackNpc { id: 42 }
        );
        assert_eq!(
            decode::<ClientMessage>(&encode(&hijack_npc_message(42))),
            Some(ClientMessage::HijackNpc { id: 42 })
        );
    }

    #[test]
    fn puppet_spawn_defers_until_models_and_pedestrian_assets_exist() {
        let mut app = base_app();
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(1, 2.0, 3.0, 0, 4.0)],
                peds: vec![ped_state(2, 4.0, 0.0, 5.0, 0, 0, 0)],
            },
        );
        assert!(car_entity(&app, 1).is_none());
        assert!(ped_entity(&app, 2).is_none());
        assert_eq!(app.world().resource::<ServerNpcs>().cars.len(), 1);
        assert_eq!(app.world().resource::<ServerNpcs>().peds.len(), 1);
        let mut car_query = app.world_mut().query::<&NpcCarPose>();
        assert_eq!(car_query.iter(app.world()).count(), 0);
        let mut ped_query = app.world_mut().query::<&NpcPedPose>();
        assert_eq!(ped_query.iter(app.world()).count(), 0);

        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        set_time_step(&mut app, 0.1);
        app.update();

        let car = car_entity(&app, 1).expect("car spawned after models arrived");
        let ped = ped_entity(&app, 2).expect("ped spawned after assets arrived");
        let car_pose = car_pose_of(&mut app, car);
        assert!(car_pose.ground.abs_diff_eq(Vec3::new(2.0, 0.0, 3.0), 0.05));
        assert!(approx(car_pose.speed, 4.0, 0.05));
        let ped_pose = ped_pose_of(&mut app, ped);
        assert!(ped_pose.position.abs_diff_eq(Vec3::new(4.0, 0.0, 5.0), 0.05));
    }

    #[test]
    fn placeholder_puppet_spawners_are_not_registered_as_entities() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        app.insert_resource(NpcPuppetSpawner {
            car: placeholder_car_spawner,
            ped: placeholder_ped_spawner,
        });
        deliver(&mut app, welcome_message());
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![car_state(1, 0.0, 0.0, 0, 0.0)],
                peds: vec![ped_state(2, 1.0, 0.0, 1.0, 0, 0, 0)],
            },
        );
        assert!(app.world().resource::<ServerNpcs>().cars.contains_key(&1));
        assert!(app.world().resource::<ServerNpcs>().peds.contains_key(&2));
        assert!(car_entity(&app, 1).is_none());
        assert!(ped_entity(&app, 2).is_none());
        // Retrying each frame with a placeholder stays safe.
        set_time_step(&mut app, 0.1);
        app.update();
        assert!(car_entity(&app, 1).is_none());
        assert!(ped_entity(&app, 2).is_none());
    }

    #[test]
    fn invalid_server_values_and_non_finite_time_do_not_panic_in_system() {
        let mut app = base_app();
        insert_models(&mut app);
        app.insert_resource(pedestrian_assets_for_test());
        deliver(&mut app, welcome_message());

        // Non-finite world_time is ignored.
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: f64::NAN,
                cars: vec![car_state(99, 0.0, 0.0, 0, 0.0)],
                peds: vec![],
            },
        );
        assert!(!app.world().resource::<ServerNpcs>().cars.contains_key(&99));

        let bad_car = NpcCarState {
            id: 1,
            kind: 255,
            color: 250,
            xz_cm: [i32::MAX, i32::MIN],
            yaw: u16::MAX,
            speed_cm: u16::MAX,
        };
        let bad_ped = NpcPedState {
            id: 2,
            look: 255,
            pos_cm: [i32::MAX, i32::MIN, i32::MAX],
            yaw: u16::MAX,
            swing: i8::MIN,
            roll: i8::MAX,
        };
        deliver(
            &mut app,
            ServerMessage::Npcs {
                world_time: 10.0,
                cars: vec![bad_car],
                peds: vec![bad_ped],
            },
        );
        let car = car_entity(&app, 1).expect("bad car still spawned safely");
        let ped = ped_entity(&app, 2).expect("bad ped still spawned safely");
        let color_count = app
            .world()
            .resource::<VehicleModels>()
            .color_count()
            .max(1);
        let car_pose = car_pose_of(&mut app, car);
        assert_eq!(car_pose.kind, VehicleKind::Sedan);
        assert!(car_pose.color_index < color_count);
        assert!(car_pose.ground.is_finite());
        assert!(car_pose.yaw.is_finite());
        assert!(car_pose.speed.is_finite());
        let ped_pose = ped_pose_of(&mut app, ped);
        assert!(ped_pose.look < PED_LOOKS);
        assert!(ped_pose.position.is_finite());
        assert!(ped_pose.yaw.is_finite());
        assert!(ped_pose.swing >= -1.0 && ped_pose.swing <= 1.0);
        assert!(ped_pose.roll >= -1.0 && ped_pose.roll <= 1.0);
    }
}
