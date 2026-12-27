// NPC 차·보행자를 서버에서 계산(NpcSim)하고 클라이언트에서 그대로 보여주기(퍼펫) 위한 공용 API
use bevy::prelude::*;
use bevy_garage_car::{Car, CarSpec, Player};
use bevy_rapier3d::prelude::{
    RapierConfiguration, RapierRigidBodyHandle, ReadRapierContext, SimulationToRenderTime,
    TimestepMode, Velocity,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use crate::pedestrian::{
    pedestrian_assets_start_system, set_leg_transform, spawn_ped_puppet_entity, HIP_X, LEG_SWING,
    MAX_PEDS,
};
use crate::traffic::{
    follow_target, physics_body_pose, physics_time_this_frame, spawn_npc_car, FollowTarget, MAX_NPC,
};
use crate::{
    chunk_of, desired_chunks, pedestrian_spawn_system, pedestrian_walk_system,
    traffic_drive_system, traffic_spawn_system, vehicle_models_start_system, ActiveChunks,
    CornerGraph, NpcCar, NpcPopulationCaps, PedKnockdown, PedLeg, PedLegs, PedLook, PedWalker,
    Pedestrian, PedestrianAssets, RoadGraph, SignalClockOffset, VehicleColor, VehicleKind,
    VehicleModels, BLOCK, GRID, LOAD_RADIUS,
};

/// Server-wide population ceilings for `NpcSim`. Each player raises the target
/// by the single-player density (`MAX_NPC` cars, `MAX_PEDS` pedestrians) up to
/// these totals, keeping a 30 Hz step comfortably inside its budget. Measured in
/// the dev profile (`npc_sim_step_cost_report`): 1 player (60 cars/300 peds)
/// averages 0.11 ms/step; 16 players at these totals average 0.51 ms/step,
/// max 0.65 ms against the 33.3 ms budget.
const SIM_MAX_CARS: usize = 240;
const SIM_MAX_PEDS: usize = 1200;

/// Number of distinct pedestrian looks (`NpcPedPose::look`).
pub const PED_LOOKS: u8 = 8;

/// Who decides what NPCs do. `Remote` turns off local NPC spawning and driving.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NpcAuthority {
    #[default]
    Local,
    Remote,
}

/// Run condition: local NPC systems only run when nothing else owns NPCs.
/// A missing resource (small test apps) counts as `Local`.
pub(crate) fn local_npc_authority(authority: Option<Res<NpcAuthority>>) -> bool {
    authority.is_none_or(|authority| *authority == NpcAuthority::Local)
}

/// Pose of one NPC car. On a puppet entity, writing it moves the car.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct NpcCarPose {
    pub kind: VehicleKind,
    pub color_index: usize,
    /// Ground point under the car center.
    pub ground: Vec3,
    /// Rotation around +Y; 0 faces +Z.
    pub yaw: f32,
    pub speed: f32,
}

/// Pose of one NPC pedestrian. On a puppet entity, writing it moves the person.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct NpcPedPose {
    pub look: u8,
    /// Position of the feet.
    pub position: Vec3,
    pub yaw: f32,
    /// -1..=1, fraction of the full leg swing.
    pub swing: f32,
    /// -1..=1, knock-down roll as a fraction of lying flat; 0 is upright.
    pub roll: f32,
}

/// Spawns a car that follows its `NpcCarPose` and can be hijacked like a local NPC.
pub fn spawn_car_puppet(
    commands: &mut Commands,
    models: &VehicleModels,
    pose: NpcCarPose,
) -> Entity {
    let center_y = pose.kind.dims().height * 0.5;
    let entity = spawn_npc_car(
        commands,
        models,
        pose.kind,
        pose.color_index,
        NpcCar {
            edge: 0,
            from: 0,
            progress: 0.0,
            speed: pose.speed,
            cruise: pose.speed,
            next_edge: None,
            turn: None,
        },
        pose.ground + Vec3::Y * center_y,
        Quat::from_rotation_y(pose.yaw),
    );
    commands.entity(entity).insert((
        pose,
        PuppetPrevTarget {
            position: pose.ground + Vec3::Y * center_y,
            yaw: pose.yaw,
        },
    ));
    entity
}

/// Spawns a pedestrian that follows its `NpcPedPose`.
pub fn spawn_ped_puppet(
    commands: &mut Commands,
    assets: &PedestrianAssets,
    pose: NpcPedPose,
) -> Entity {
    spawn_ped_puppet_entity(commands, assets, pose)
}

/// Where a car puppet was on the previous frame, so its own motion can feed forward.
#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct PuppetPrevTarget {
    pub position: Vec3,
    pub yaw: f32,
}

/// Car puppets with the components their system writes. Runs every frame: the net
/// client interpolates poses, so each frame has a new target.
type CarPuppetPoseQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static NpcCarPose,
        &'static mut Transform,
        Option<&'static mut NpcCar>,
        Option<&'static mut Velocity>,
        &'static mut PuppetPrevTarget,
        Option<&'static RapierRigidBodyHandle>,
    ),
>;

/// Moves car puppets to their `NpcCarPose` and keeps the hijack speed in sync.
///
/// With physics the puppet body is steered in closed loop onto the pose, using the
/// pose's own motion since the previous frame as feed-forward. Without physics the
/// transform is set directly.
pub(crate) fn npc_car_puppet_system(
    time: Res<Time>,
    rapier: ReadRapierContext,
    timestep: Option<Res<TimestepMode>>,
    sim_time: Query<&SimulationToRenderTime>,
    physics_contexts: Query<(), With<RapierConfiguration>>,
    mut puppets: CarPuppetPoseQuery,
) {
    let dt = time.delta_secs().min(0.1);
    let physics_driven = !physics_contexts.is_empty();
    let physics = if physics_driven {
        rapier.single().ok()
    } else {
        None
    };
    let step_time = physics_time_this_frame(
        timestep.map(|timestep| *timestep),
        sim_time.single().map_or(0.0, |sim| sim.diff),
        time.delta_secs(),
    );
    for (pose, mut transform, car, velocity, mut prev, handle) in &mut puppets {
        let center_y = pose.kind.dims().height * 0.5;
        let position = pose.ground + Vec3::Y * center_y;
        if physics_driven {
            if dt > 0.0 {
                let target = FollowTarget::moving(position, pose.yaw, prev.position, prev.yaw, dt);
                let body = physics_body_pose(physics.as_ref(), handle, &transform);
                if let Some(mut velocity) = velocity {
                    if let Some((position, rotation)) =
                        follow_target(&target, body, step_time, &mut velocity)
                    {
                        transform.translation = position;
                        transform.rotation = rotation;
                    }
                }
            }
        } else {
            transform.translation = position;
            transform.rotation = Quat::from_rotation_y(pose.yaw);
        }
        prev.position = position;
        prev.yaw = pose.yaw;
        if let Some(mut car) = car {
            car.speed = pose.speed;
        }
    }
}

/// Puppets whose pose changed this frame.
type PedPuppetPoseQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static NpcPedPose,
        Option<&'static PedLegs>,
        &'static mut Transform,
    ),
    (Changed<NpcPedPose>, Without<PedLeg>),
>;
/// Puppet legs animated together with their pose.
type PedPuppetLegsQuery<'w, 's> =
    Query<'w, 's, &'static mut Transform, (With<PedLeg>, Without<NpcPedPose>)>;

/// Moves pedestrian puppets to their `NpcPedPose`: transform, leg swing, roll.
pub(crate) fn npc_ped_puppet_system(mut puppets: PedPuppetPoseQuery, mut legs: PedPuppetLegsQuery) {
    for (pose, ped_legs, mut transform) in &mut puppets {
        transform.translation = pose.position;
        let roll = pose.roll.clamp(-1.0, 1.0);
        transform.rotation =
            Quat::from_rotation_y(pose.yaw) * Quat::from_rotation_z(-roll * FRAC_PI_2);
        // Real person models take their swing from `PersonGait` instead (npc_models.rs).
        let Some(ped_legs) = ped_legs else {
            continue;
        };
        let swing = pose.swing.clamp(-1.0, 1.0) * LEG_SWING;
        if let Ok(mut leg) = legs.get_mut(ped_legs.left) {
            set_leg_transform(&mut leg, HIP_X, swing);
        }
        if let Ok(mut leg) = legs.get_mut(ped_legs.right) {
            set_leg_transform(&mut leg, -HIP_X, -swing);
        }
    }
}

/// A player as seen by the NPC simulation.
#[derive(Clone, Copy, Debug)]
pub struct NpcSimPlayer {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub body: NpcSimBody,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpcSimBody {
    Foot,
    RaceCar,
    Vehicle(VehicleKind),
}

/// A parked car left by a player, as an obstacle for server-side traffic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpcSimParkedCar {
    /// `None` is the default player sedan; otherwise one of `VehicleKind::ALL`.
    pub kind: Option<VehicleKind>,
    pub color_index: usize,
    /// Ground point under the car center.
    pub ground: Vec3,
    /// Yaw around +Y; 0 faces +Z.
    pub yaw: f32,
}

/// Headless NPC simulation for the server: the same traffic and pedestrian systems
/// as single player, around any number of players, without a window or assets.
pub struct NpcSim {
    app: App,
    next_id: u32,
    player_entities: HashMap<u64, (Entity, NpcSimBody)>,
    car_entities: HashMap<Entity, u32>,
    ped_entities: HashMap<Entity, u32>,
    parked_entities: HashMap<u32, Entity>,
    car_poses: BTreeMap<u32, NpcCarPose>,
    ped_poses: BTreeMap<u32, NpcPedPose>,
}

impl NpcSim {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let mut app = App::new();
        let roads = RoadGraph::grid(GRID, BLOCK);
        let corner_graph = CornerGraph::build(&roads);
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(roads)
            .insert_resource(corner_graph)
            .init_resource::<ActiveChunks>()
            .init_resource::<SignalClockOffset>()
            .init_resource::<NpcPopulationCaps>()
            .insert_resource(Time::<()>::default())
            .add_systems(
                Startup,
                (vehicle_models_start_system, pedestrian_assets_start_system),
            )
            .add_systems(
                Update,
                (
                    traffic_spawn_system,
                    pedestrian_spawn_system,
                    pedestrian_walk_system.after(pedestrian_spawn_system),
                    traffic_drive_system
                        .after(traffic_spawn_system)
                        .after(pedestrian_walk_system),
                ),
            );
        // Run Startup once so VehicleModels and PedestrianAssets exist.
        app.update();
        Self {
            app,
            next_id: 0,
            player_entities: HashMap::new(),
            car_entities: HashMap::new(),
            ped_entities: HashMap::new(),
            parked_entities: HashMap::new(),
            car_poses: BTreeMap::new(),
            ped_poses: BTreeMap::new(),
        }
    }

    /// Advances by `dt` seconds. `world_time` drives the traffic signals. `players`
    /// pairs a stable id with each player's latest state.
    pub fn step(&mut self, dt: f32, world_time: f64, players: &[(u64, NpcSimPlayer)]) {
        self.sync_players(players);

        let desired = if players.is_empty() {
            HashSet::new()
        } else {
            let (min, max) = self.app.world().resource::<RoadGraph>().bounds();
            let mut desired = HashSet::new();
            for (_, player) in players {
                desired.extend(desired_chunks(
                    chunk_of(player.position),
                    LOAD_RADIUS,
                    min,
                    max,
                ));
            }
            desired
        };
        let world = self.app.world_mut();
        let had_active = !world.resource::<ActiveChunks>().0.is_empty();
        let had_entities = !self.car_entities.is_empty() || !self.ped_entities.is_empty();
        if players.is_empty() && !had_active && !had_entities {
            return;
        }
        if dt <= 0.0 {
            return;
        }
        world.resource_mut::<ActiveChunks>().0 = desired;
        let player_count = players.len().max(1);
        let mut caps = world.resource_mut::<NpcPopulationCaps>();
        caps.cars = (MAX_NPC * player_count).min(SIM_MAX_CARS);
        caps.peds = (MAX_PEDS * player_count).min(SIM_MAX_PEDS);
        world
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs_f32(dt));
        let elapsed = world.resource::<Time<()>>().elapsed_secs_f64();
        world.resource_mut::<SignalClockOffset>().0 = world_time - elapsed;
        self.app.update();
        self.collect_poses();
    }

    /// Ids are never reused; cars and pedestrians share one id space.
    pub fn cars(&self) -> Vec<(u32, NpcCarPose)> {
        self.car_poses
            .iter()
            .map(|(&id, &pose)| (id, pose))
            .collect()
    }

    pub fn peds(&self) -> Vec<(u32, NpcPedPose)> {
        self.ped_poses
            .iter()
            .map(|(&id, &pose)| (id, pose))
            .collect()
    }

    pub fn car(&self, id: u32) -> Option<NpcCarPose> {
        self.car_poses.get(&id).copied()
    }

    /// Adds or replaces a player's parked car as a stationary obstacle for
    /// traffic: a `Car` entity without `NpcCar` or `Player`, so the same
    /// obstacle corridor tests that stop traffic for physical player cars see it.
    pub fn add_parked_car(&mut self, id: u32, parked: NpcSimParkedCar) {
        self.remove_parked_car(id);
        let center_y = match parked.kind {
            Some(kind) => kind.dims().height * 0.5,
            None => CarSpec::default().ground_offset(),
        };
        let transform = Transform::from_translation(parked.ground + Vec3::Y * center_y)
            .with_rotation(Quat::from_rotation_y(parked.yaw));
        let mut entity = self.app.world_mut().spawn((Car::default(), transform));
        match parked.kind {
            Some(kind) => {
                entity.insert((kind, VehicleColor(parked.color_index)));
            }
            None => {
                // Traffic uses CarSpec's half extents for the default sedan.
                entity.insert(CarSpec::default());
            }
        }
        self.parked_entities.insert(id, entity.id());
    }

    /// Whether parked car obstacle `id` is currently registered.
    pub fn has_parked_car(&self, id: u32) -> bool {
        self.parked_entities.contains_key(&id)
    }

    /// Removes a parked car obstacle. False when it was not registered.
    pub fn remove_parked_car(&mut self, id: u32) -> bool {
        let Some(entity) = self.parked_entities.remove(&id) else {
            return false;
        };
        self.app.world_mut().despawn(entity)
    }

    /// Removes a hijacked car. False when it no longer exists.
    pub fn remove_car(&mut self, id: u32) -> bool {
        let Some((&entity, _)) = self.car_entities.iter().find(|(_, &car_id)| car_id == id) else {
            return false;
        };
        let removed = self.app.world_mut().despawn(entity);
        self.car_entities.remove(&entity);
        self.car_poses.remove(&id);
        removed
    }

    fn spawn_player_entity(&mut self, player: NpcSimPlayer) -> Entity {
        let transform = Transform::from_translation(player.position).with_rotation(player.rotation);
        let velocity = Velocity {
            linear: player.velocity,
            angular: Vec3::ZERO,
        };
        let entity = self.app.world_mut().spawn((Player, transform)).id();
        match player.body {
            NpcSimBody::Foot => {}
            NpcSimBody::RaceCar => {
                self.app
                    .world_mut()
                    .entity_mut(entity)
                    .insert((Car::default(), velocity));
            }
            NpcSimBody::Vehicle(kind) => {
                self.app
                    .world_mut()
                    .entity_mut(entity)
                    .insert((Car::default(), kind, velocity));
            }
        }
        entity
    }

    fn sync_players(&mut self, players: &[(u64, NpcSimPlayer)]) {
        let present: HashSet<u64> = players.iter().map(|(id, _)| *id).collect();
        let removed: Vec<u64> = self
            .player_entities
            .keys()
            .copied()
            .filter(|id| !present.contains(id))
            .collect();
        for id in removed {
            if let Some((entity, _)) = self.player_entities.remove(&id) {
                self.app.world_mut().despawn(entity);
            }
        }
        for &(id, player) in players {
            match self.player_entities.get(&id).copied() {
                Some((entity, body)) if body == player.body => {
                    let mut entity_mut = self.app.world_mut().entity_mut(entity);
                    if let Some(mut transform) = entity_mut.get_mut::<Transform>() {
                        transform.translation = player.position;
                        transform.rotation = player.rotation;
                    }
                    if let Some(mut velocity) = entity_mut.get_mut::<Velocity>() {
                        velocity.linear = player.velocity;
                        velocity.angular = Vec3::ZERO;
                    }
                }
                Some((entity, _)) => {
                    self.app.world_mut().despawn(entity);
                    let entity = self.spawn_player_entity(player);
                    self.player_entities.insert(id, (entity, player.body));
                }
                None => {
                    let entity = self.spawn_player_entity(player);
                    self.player_entities.insert(id, (entity, player.body));
                }
            }
        }
    }

    fn collect_poses(&mut self) {
        let next_id = &mut self.next_id;
        let car_entities = &mut self.car_entities;
        let ped_entities = &mut self.ped_entities;
        let world = self.app.world_mut();
        car_entities.retain(|entity, _| world.get_entity(*entity).is_ok());
        ped_entities.retain(|entity, _| world.get_entity(*entity).is_ok());
        let mut car_poses = BTreeMap::new();
        {
            let mut cars = world.query_filtered::<(
                Entity,
                &NpcCar,
                &Transform,
                &VehicleKind,
                Option<&VehicleColor>,
            ), With<NpcCar>>();
            for (entity, car, transform, kind, color) in cars.iter(world) {
                let id = *car_entities.entry(entity).or_insert_with(|| {
                    let id = *next_id;
                    *next_id += 1;
                    id
                });
                let ground = transform.translation - Vec3::Y * (kind.dims().height * 0.5);
                let forward = transform.rotation * Vec3::Z;
                car_poses.insert(
                    id,
                    NpcCarPose {
                        kind: *kind,
                        color_index: color.map_or(0, |color| color.0),
                        ground,
                        yaw: forward.x.atan2(forward.z),
                        speed: car.speed,
                    },
                );
            }
        }
        let mut ped_poses = BTreeMap::new();
        {
            let mut peds = world.query_filtered::<(
                Entity,
                &PedWalker,
                &Transform,
                Option<&PedKnockdown>,
                Option<&PedLook>,
            ), (With<Pedestrian>, Without<NpcCar>)>();
            for (entity, walker, transform, knockdown, look) in peds.iter(world) {
                let id = *ped_entities.entry(entity).or_insert_with(|| {
                    let id = *next_id;
                    *next_id += 1;
                    id
                });
                let (yaw, _pitch, roll_z) = transform.rotation.to_euler(EulerRot::YXZ);
                let knocked = knockdown.is_some();
                let roll = if knocked {
                    (-roll_z / FRAC_PI_2).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let swing = if knocked {
                    0.0
                } else {
                    (walker.swing / LEG_SWING).clamp(-1.0, 1.0)
                };
                ped_poses.insert(
                    id,
                    NpcPedPose {
                        look: look.map_or(0, |look| look.0.min(PED_LOOKS - 1)),
                        position: transform.translation,
                        yaw,
                        swing,
                        roll,
                    },
                );
            }
        }
        self.car_poses = car_poses;
        self.ped_poses = ped_poses;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        enter_exit_car_system, FootCharacter, HijackRequest, Signal, LANE_LENGTH, SIGNAL_CYCLE,
    };
    use bevy_rapier3d::prelude::{Collider, RigidBody};
    use std::time::Instant;

    fn foot_player(position: Vec3) -> NpcSimPlayer {
        NpcSimPlayer {
            position,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            body: NpcSimBody::Foot,
        }
    }

    fn authority_app(authority: Option<NpcAuthority>) -> App {
        let mut app = App::new();
        let roads = RoadGraph::grid(GRID, BLOCK);
        let corner_graph = CornerGraph::build(&roads);
        let mut chunks = HashSet::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                chunks.insert(IVec2::new(cx, cz));
            }
        }
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(roads)
            .insert_resource(corner_graph)
            .insert_resource(Time::<()>::default())
            .init_resource::<SignalClockOffset>()
            .insert_resource(ActiveChunks(chunks))
            .add_systems(
                Startup,
                (vehicle_models_start_system, pedestrian_assets_start_system),
            )
            .add_systems(
                Update,
                (
                    traffic_spawn_system.run_if(local_npc_authority),
                    pedestrian_spawn_system.run_if(local_npc_authority),
                    pedestrian_walk_system
                        .after(pedestrian_spawn_system)
                        .run_if(local_npc_authority),
                    traffic_drive_system
                        .after(traffic_spawn_system)
                        .after(pedestrian_walk_system)
                        .run_if(local_npc_authority),
                ),
            );
        app.world_mut().spawn((Player, Transform::default()));
        if let Some(authority) = authority {
            app.insert_resource(authority);
        }
        app
    }

    fn count_npcs(app: &mut App) -> (usize, usize) {
        let world = app.world_mut();
        let mut cars = world.query_filtered::<Entity, With<NpcCar>>();
        let cars = cars.iter(world).count();
        let mut peds = world.query_filtered::<Entity, With<Pedestrian>>();
        let peds = peds.iter(world).count();
        (cars, peds)
    }

    #[test]
    fn remote_authority_turns_off_local_npcs_and_local_or_missing_runs_them() {
        let dt = Duration::from_secs_f32(1.0 / 30.0);
        let mut remote = authority_app(Some(NpcAuthority::Remote));
        for _ in 0..90 {
            remote.world_mut().resource_mut::<Time<()>>().advance_by(dt);
            remote.update();
        }
        assert_eq!(count_npcs(&mut remote), (0, 0));

        for authority in [Some(NpcAuthority::Local), None] {
            let mut app = authority_app(authority);
            for _ in 0..90 {
                app.world_mut().resource_mut::<Time<()>>().advance_by(dt);
                app.update();
            }
            let (cars, peds) = count_npcs(&mut app);
            assert!(cars > 0, "local cars for {authority:?}: {cars}");
            assert!(peds > 0, "local peds for {authority:?}: {peds}");
        }
    }

    #[test]
    fn car_puppet_matches_npc_car_and_is_a_hijack_candidate() {
        let mut app = App::new();
        let mut meshes = Assets::<Mesh>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let models = VehicleModels::build(&mut meshes, &mut materials);
        app.insert_resource(meshes)
            .insert_resource(materials)
            .insert_resource(models.clone())
            .insert_resource(ButtonInput::<KeyCode>::default())
            .add_message::<HijackRequest>()
            .init_resource::<Time>()
            .add_systems(Update, (enter_exit_car_system, npc_car_puppet_system));

        let pose = NpcCarPose {
            kind: VehicleKind::Suv,
            color_index: 3,
            ground: Vec3::new(10.0, 0.0, -4.0),
            yaw: 0.6,
            speed: 9.5,
        };
        let puppet = {
            let mut commands = app.world_mut().commands();
            let entity = spawn_car_puppet(&mut commands, &models, pose);
            app.world_mut().flush();
            entity
        };

        let entity_ref = app.world().entity(puppet);
        assert_eq!(*entity_ref.get::<VehicleKind>().unwrap(), pose.kind);
        assert_eq!(
            *entity_ref.get::<VehicleColor>().unwrap(),
            VehicleColor(pose.color_index)
        );
        let npc_car = entity_ref.get::<NpcCar>().unwrap();
        assert_eq!(npc_car.speed, pose.speed);
        assert!(entity_ref.get::<Collider>().is_some());
        assert_eq!(
            *entity_ref.get::<RigidBody>().unwrap(),
            RigidBody::KinematicVelocityBased
        );
        assert!(entity_ref.get::<Children>().is_some());
        let center_y = pose.kind.dims().height * 0.5;
        let tf = *entity_ref.get::<Transform>().unwrap();
        assert!((tf.translation - (pose.ground + Vec3::Y * center_y)).length() < 1e-5);
        assert!(tf.rotation.angle_between(Quat::from_rotation_y(pose.yaw)) < 1e-5);

        // Updating the pose moves the car and updates hijack speed.
        let moved = NpcCarPose {
            ground: Vec3::new(-20.0, 0.0, 15.0),
            yaw: -1.1,
            speed: 4.0,
            ..pose
        };
        *app.world_mut()
            .entity_mut(puppet)
            .get_mut::<NpcCarPose>()
            .unwrap() = moved;
        app.update();
        let tf = app.world().entity(puppet).get::<Transform>().unwrap();
        assert!(
            (tf.translation - (moved.ground + Vec3::Y * center_y)).length() < 1e-5,
            "puppet transform {tf:?}"
        );
        assert!(tf.rotation.angle_between(Quat::from_rotation_y(moved.yaw)) < 1e-5);
        assert_eq!(
            app.world().entity(puppet).get::<NpcCar>().unwrap().speed,
            moved.speed
        );

        // An on-foot character next to the puppet gets a hijack request.
        let character_position = moved.ground + Vec3::new(1.8, 0.9, 0.0);
        app.world_mut().spawn((
            Player,
            FootCharacter,
            Transform::from_translation(character_position),
        ));
        {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            input.press(KeyCode::KeyF);
        }
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        let requests: Vec<HijackRequest> = app
            .world_mut()
            .resource_mut::<Messages<HijackRequest>>()
            .drain()
            .collect();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].npc, puppet);
        assert_eq!(requests[0].speed, moved.speed);
        assert_eq!(requests[0].kind, moved.kind);
        assert_eq!(requests[0].color_index, moved.color_index);
    }

    #[test]
    fn ped_puppet_uses_look_and_follows_pose_swing_and_roll() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Startup, pedestrian_assets_start_system)
            .add_systems(Update, npc_ped_puppet_system);
        app.update();
        let assets = app.world().resource::<PedestrianAssets>().clone();

        let pose = NpcPedPose {
            look: 5,
            position: Vec3::new(2.0, 0.15, -3.0),
            yaw: 0.8,
            swing: 0.5,
            roll: 0.0,
        };
        let root = {
            let mut commands = app.world_mut().commands();
            let entity = spawn_ped_puppet(&mut commands, &assets, pose);
            app.world_mut().flush();
            entity
        };
        app.update();
        let tf = *app.world().entity(root).get::<Transform>().unwrap();
        assert!((tf.translation - pose.position).length() < 1e-5);
        assert!(tf.rotation.angle_between(Quat::from_rotation_y(pose.yaw)) < 1e-5);

        // The torso child wears the shirt selected by pose.look.
        let shirt = assets.shirt(pose.look);
        let world = app.world_mut();
        let mut children = world.query::<(Entity, &ChildOf, &MeshMaterial3d<StandardMaterial>)>();
        let torso_materials: Vec<Handle<StandardMaterial>> = children
            .iter(world)
            .filter(|(_, child_of, _)| child_of.parent() == root)
            .map(|(_, _, material)| material.0.clone())
            .collect();
        assert!(
            torso_materials.iter().any(|material| material == shirt),
            "torso must use look {} shirt",
            pose.look
        );
        let other_shirt = assets.shirt((pose.look + 1) % PED_LOOKS);
        assert_ne!(shirt, other_shirt);
        assert!(torso_materials
            .iter()
            .all(|material| material != other_shirt));

        let legs = *app.world().entity(root).get::<PedLegs>().unwrap();
        assert!(app.world().entity(legs.left).get::<Transform>().is_some());
        assert!(app.world().entity(legs.right).get::<Transform>().is_some());
        assert!(app.world().entity(root).get::<Pedestrian>().is_some());

        // Writing a new pose updates transform, leg swing and knockdown roll.
        let swung = NpcPedPose {
            look: 5,
            position: Vec3::new(4.0, 0.4, 1.0),
            yaw: -0.5,
            swing: -0.75,
            roll: 0.0,
        };
        *app.world_mut()
            .entity_mut(root)
            .get_mut::<NpcPedPose>()
            .unwrap() = swung;
        app.update();
        let tf = *app.world().entity(root).get::<Transform>().unwrap();
        assert!((tf.translation - swung.position).length() < 1e-5);
        assert!(tf.rotation.angle_between(Quat::from_rotation_y(swung.yaw)) < 1e-5);
        let expected_left = Quat::from_rotation_x(swung.swing * LEG_SWING);
        let expected_right = Quat::from_rotation_x(-swung.swing * LEG_SWING);
        let left = *app.world().entity(legs.left).get::<Transform>().unwrap();
        let right = *app.world().entity(legs.right).get::<Transform>().unwrap();
        assert!(left.rotation.angle_between(expected_left) < 1e-5);
        assert!(right.rotation.angle_between(expected_right) < 1e-5);

        let lying = NpcPedPose {
            position: Vec3::new(4.7, 0.37, 2.1),
            yaw: 0.3,
            swing: 0.0,
            roll: 1.0,
            ..swung
        };
        *app.world_mut()
            .entity_mut(root)
            .get_mut::<NpcPedPose>()
            .unwrap() = lying;
        app.update();
        let tf = *app.world().entity(root).get::<Transform>().unwrap();
        assert!((tf.translation - lying.position).length() < 1e-5);
        let expected_rotation =
            Quat::from_rotation_y(lying.yaw) * Quat::from_rotation_z(-FRAC_PI_2);
        assert!(tf.rotation.abs_diff_eq(expected_rotation, 1e-5));
        assert!((tf.rotation * Vec3::Y).y.abs() < 1e-5, "lying sideways");
        let left = *app.world().entity(legs.left).get::<Transform>().unwrap();
        assert!(left.rotation.angle_between(Quat::IDENTITY) < 1e-5);
    }

    fn step_many(
        sim: &mut NpcSim,
        frames: usize,
        dt: f32,
        start_time: f64,
        players: &[(u64, NpcSimPlayer)],
    ) -> f64 {
        let mut t = start_time;
        for _ in 0..frames {
            sim.step(dt, t, players);
            t += f64::from(dt);
        }
        t
    }

    #[test]
    fn npc_sim_poses_ids_and_signal_clock_are_consistent() {
        let mut sim = NpcSim::new();
        let players = [(1u64, foot_player(Vec3::ZERO))];
        let dt = 1.0 / 30.0;
        let world_time = 1234.567;
        sim.step(dt, world_time, &players);

        // Signal time follows the supplied world_time exactly through the offset.
        {
            let time = sim.app.world().resource::<Time<()>>();
            let clock = sim.app.world().resource::<SignalClockOffset>();
            let expected = (world_time.rem_euclid(f64::from(SIGNAL_CYCLE))) as f32;
            let actual = clock.signal_time(time.elapsed_secs_f64());
            assert!(
                (actual - expected).abs() < 1e-4,
                "signal time {actual} vs world time {expected}"
            );
        }

        let start = world_time + f64::from(dt);
        step_many(&mut sim, 149, dt, start, &players);
        let cars = sim.cars();
        let peds = sim.peds();
        assert!(!cars.is_empty(), "sim should spawn cars");
        assert!(!peds.is_empty(), "sim should spawn peds");

        let mut ids = HashSet::new();
        for (id, pose) in &cars {
            assert!(ids.insert(*id), "duplicate id {id}");
            assert!(pose.ground.y.abs() < 0.05, "car ground y {}", pose.ground.y);
            assert!(pose.yaw.is_finite());
            assert!(pose.speed >= 0.0);
            assert!(VehicleKind::ALL.contains(&pose.kind));
        }
        for (id, pose) in &peds {
            assert!(ids.insert(*id), "duplicate id {id}");
            assert!(pose.look < PED_LOOKS, "look {}", pose.look);
            assert!((-1.0..=1.0).contains(&pose.swing), "swing {}", pose.swing);
            assert!((-1.0..=1.0).contains(&pose.roll), "roll {}", pose.roll);
            assert!(pose.position.is_finite());
            assert!(pose.yaw.is_finite());
        }
        assert!(ids.len() == cars.len() + peds.len());
    }

    fn region_of(position: Vec3, bounds: (Vec2, Vec2)) -> HashSet<IVec2> {
        desired_chunks(chunk_of(position), LOAD_RADIUS, bounds.0, bounds.1)
    }

    #[test]
    fn npc_sim_far_apart_players_both_get_nearby_npcs() {
        let mut sim = NpcSim::new();
        let p1 = Vec3::new(-700.0, 0.0, -700.0);
        let p2 = Vec3::new(700.0, 0.0, 700.0);
        let players = [(1u64, foot_player(p1)), (2u64, foot_player(p2))];
        let dt = 1.0 / 30.0;
        step_many(&mut sim, 360, dt, 0.0, &players);

        let bounds = RoadGraph::grid(GRID, BLOCK).bounds();
        let r1 = region_of(p1, bounds);
        let r2 = region_of(p2, bounds);
        assert!(
            r1.is_disjoint(&r2),
            "players should be in separate chunk regions"
        );
        let cars = sim.cars();
        let peds = sim.peds();
        for (name, region) in [("p1", &r1), ("p2", &r2)] {
            let car_count = cars
                .iter()
                .filter(|(_, pose)| region.contains(&chunk_of(pose.ground)))
                .count();
            let ped_count = peds
                .iter()
                .filter(|(_, pose)| region.contains(&chunk_of(pose.position)))
                .count();
            assert!(car_count > 0, "{name} should have cars nearby: {car_count}");
            assert!(ped_count > 0, "{name} should have peds nearby: {ped_count}");
        }
    }

    #[test]
    fn npc_sim_car_hit_rolls_pedestrian_and_roll_recovers() {
        let mut sim = NpcSim::new();
        let dt = 1.0 / 30.0;
        let mut world_time = 0.0;
        let player_id = 1u64;
        let mut player = foot_player(Vec3::ZERO);
        step_many(&mut sim, 45, dt, world_time, &[(player_id, player)]);
        world_time += 45.0 * f64::from(dt);

        let peds = sim.peds();
        assert!(!peds.is_empty());
        let (ped_id, original) = peds[0];
        // Keep the player nearby so the pedestrian stays in active chunks.
        let mut players = [(player_id, player)];
        // Hit the pedestrian with a 3 m/s car centered on it.
        let car = NpcSimPlayer {
            position: original.position,
            rotation: Quat::IDENTITY,
            velocity: Vec3::new(0.0, 0.0, 3.0),
            body: NpcSimBody::Vehicle(VehicleKind::Sedan),
        };
        player = car;
        players[0].1 = player;
        sim.step(dt, world_time, &players);
        world_time += f64::from(dt);
        // Move the player away on foot so the car does not hit again.
        player = foot_player(original.position + Vec3::new(0.0, 0.0, -6.0));
        players[0].1 = player;

        let mut max_roll = 0.0_f32;
        let mut pushed = 0.0_f32;
        for _ in 0..24 {
            sim.step(dt, world_time, &players);
            world_time += f64::from(dt);
            if let Some((_, pose)) = sim.peds().into_iter().find(|(id, _)| *id == ped_id) {
                max_roll = max_roll.max(pose.roll.abs());
                pushed = pushed.max((pose.position.xz() - original.position.xz()).length());
            }
        }
        assert!(
            max_roll > 0.8,
            "pedestrian should be lying: roll {max_roll}"
        );
        assert!(
            pushed > 0.2,
            "knocked-down pedestrian should be pushed: {pushed}"
        );

        // Walk away; after fall + lie + rise the pedestrian is upright again.
        let mut recovered = false;
        for _ in 0..180 {
            app_step(&mut sim, dt, &mut world_time, &players);
            if let Some((_, pose)) = sim.peds().into_iter().find(|(id, _)| *id == ped_id) {
                if pose.roll.abs() < 1e-3 {
                    recovered = true;
                    break;
                }
            }
        }
        assert!(recovered, "pedestrian roll should return to 0");
    }

    fn app_step(sim: &mut NpcSim, dt: f32, world_time: &mut f64, players: &[(u64, NpcSimPlayer)]) {
        sim.step(dt, *world_time, players);
        *world_time += f64::from(dt);
    }

    #[test]
    fn npc_sim_stops_at_red_signal_and_clock_matches_world_time() {
        let mut sim = NpcSim::new();
        let graph = RoadGraph::grid(GRID, BLOCK);
        let node = (GRID / 2) * GRID + GRID / 2;
        let edge = graph.node_edges[node][0];
        let from = graph.other(edge, node);
        let axis = graph.edges[edge].axis;
        // Pick a world time with several seconds of red left for this approach.
        let red_time = (0..2000)
            .map(|i| i as f32 * 0.05)
            .find(|&t| {
                graph.signal(node, axis, t) == Signal::Red
                    && (0..160)
                        .all(|k| graph.signal(node, axis, t + k as f32 * 0.05) == Signal::Red)
            })
            .expect("red phase");
        let kind = VehicleKind::Sedan;
        let (start, end) = graph.lane(edge, from);
        let dir = (end - start).normalize();
        let progress = 65.0_f32;
        let ground = start + dir * progress;
        let tf = Transform::from_translation(ground + Vec3::Y * (kind.dims().height * 0.5))
            .with_rotation(Quat::from_rotation_y(dir.x.atan2(dir.z)));
        let test_car = sim
            .app
            .world_mut()
            .spawn((
                NpcCar {
                    edge,
                    from,
                    progress,
                    speed: 12.0,
                    cruise: 12.0,
                    next_edge: None,
                    turn: None,
                },
                kind,
                VehicleColor(0),
                tf,
            ))
            .id();
        let side = dir.cross(Vec3::Y);
        let players = [(1u64, foot_player(ground + side * 30.0))];
        let dt = 1.0 / 30.0;
        let mut world_time = f64::from(red_time);
        for _ in 0..180 {
            sim.step(dt, world_time, &players);
            world_time += f64::from(dt);
        }
        let final_time = (world_time - f64::from(dt)) as f32;
        assert_eq!(graph.signal(node, axis, final_time), Signal::Red);
        let (car_progress, car_speed) = {
            let car = sim.app.world().entity(test_car).get::<NpcCar>().unwrap();
            (car.progress, car.speed)
        };
        let stop_position = LANE_LENGTH - kind.dims().half_length() - 0.5;
        assert!(
            car_progress > progress + 1.0,
            "car should have driven toward the line"
        );
        assert!(
            car_progress <= stop_position + 1e-3,
            "car crossed the stop line: progress {} stop {}",
            car_progress,
            stop_position
        );
        assert!(
            car_speed < 0.05,
            "car should be stopped at red, speed {car_speed}"
        );

        let time = sim.app.world().resource::<Time<()>>();
        let clock = sim.app.world().resource::<SignalClockOffset>();
        let expected = (world_time - f64::from(dt)).rem_euclid(f64::from(SIGNAL_CYCLE)) as f32;
        let actual = clock.signal_time(time.elapsed_secs_f64());
        assert!(
            (actual - expected).abs() < 1e-4,
            "clock {actual} vs {expected}"
        );
    }

    #[test]
    fn npc_sim_stops_for_parked_car_and_clears_on_remove() {
        let mut sim = NpcSim::new();
        let graph = RoadGraph::grid(GRID, BLOCK);
        let node = (GRID / 2) * GRID + GRID / 2;
        let edge = graph.node_edges[node][0];
        let from = graph.other(edge, node);
        let axis = graph.edges[edge].axis;
        // Green lasts SIGNAL_GREEN (8 s); the test runs about 6 s, so 6 s of green is enough.
        let green_time = (0..2000)
            .map(|i| i as f32 * 0.05)
            .find(|&t| {
                (0..120).all(|k| graph.signal(node, axis, t + k as f32 * 0.05) == Signal::Green)
            })
            .expect("green phase");
        let kind = VehicleKind::Sedan;
        let (start, end) = graph.lane(edge, from);
        let dir = (end - start).normalize();
        let yaw = dir.x.atan2(dir.z);
        let progress = 20.0_f32;
        let parked_progress = 50.0_f32;
        let ground = start + dir * progress;
        let parked_ground = start + dir * parked_progress;
        sim.add_parked_car(
            77,
            NpcSimParkedCar {
                kind: Some(kind),
                color_index: 2,
                ground: Vec3::new(parked_ground.x, 0.0, parked_ground.z),
                yaw,
            },
        );
        let parked_entity = sim.parked_entities[&77];
        let parked_ref = sim.app.world().entity(parked_entity);
        assert!(parked_ref.get::<Car>().is_some());
        assert!(parked_ref.get::<VehicleKind>().is_some());
        assert!(parked_ref.get::<Player>().is_none());
        assert!(parked_ref.get::<NpcCar>().is_none());

        let tf = Transform::from_translation(ground + Vec3::Y * (kind.dims().height * 0.5))
            .with_rotation(Quat::from_rotation_y(yaw));
        let test_car = sim
            .app
            .world_mut()
            .spawn((
                NpcCar {
                    edge,
                    from,
                    progress,
                    speed: 12.0,
                    cruise: 12.0,
                    next_edge: None,
                    turn: None,
                },
                kind,
                VehicleColor(0),
                tf,
            ))
            .id();
        let side = dir.cross(Vec3::Y);
        let players = [(1u64, foot_player(ground + side * 30.0))];
        let dt = 1.0 / 30.0;
        let mut world_time = f64::from(green_time);
        for _ in 0..180 {
            sim.step(dt, world_time, &players);
            world_time += f64::from(dt);
        }
        let (stopped_progress, stopped_speed) = {
            let car = sim.app.world().entity(test_car).get::<NpcCar>().unwrap();
            (car.progress, car.speed)
        };
        assert!(
            stopped_progress > progress + 1.0,
            "car should drive toward the parked car, got {stopped_progress}"
        );
        assert!(
            stopped_progress + kind.dims().half_length()
                <= parked_progress - kind.dims().half_length() + 1e-2,
            "car overlapped the parked car: progress {stopped_progress}, parked {parked_progress}"
        );
        assert!(
            stopped_speed < 0.05,
            "car should stop behind the parked car, speed {stopped_speed}"
        );

        assert!(sim.remove_parked_car(77));
        assert!(sim.app.world().get_entity(parked_entity).is_err());
        assert!(!sim.remove_parked_car(77));
        for _ in 0..45 {
            sim.step(dt, world_time, &players);
            world_time += f64::from(dt);
        }
        let after_progress = sim.app.world().entity(test_car).get::<NpcCar>().unwrap().progress;
        assert!(
            after_progress > stopped_progress + 0.1,
            "car should move on after the parked car is removed: {after_progress} vs {stopped_progress}"
        );
    }

    #[test]
    fn npc_sim_remove_car_is_immediate_and_ids_are_never_reused() {
        let mut sim = NpcSim::new();
        let players = [(1u64, foot_player(Vec3::ZERO))];
        let dt = 1.0 / 30.0;
        let mut world_time = step_many(&mut sim, 90, dt, 0.0, &players);
        let cars = sim.cars();
        assert!(!cars.is_empty());
        let (removed_id, _) = cars[0];
        assert!(sim.car(removed_id).is_some());
        assert!(sim.remove_car(removed_id));
        assert!(sim.car(removed_id).is_none());
        assert!(sim.cars().iter().all(|(id, _)| *id != removed_id));
        assert!(!sim.remove_car(removed_id));

        let mut seen: HashSet<u32> = HashSet::new();
        let current_ids: Vec<u32> = sim
            .cars()
            .into_iter()
            .map(|(id, _)| id)
            .chain(sim.peds().into_iter().map(|(id, _)| id))
            .collect();
        for id in current_ids {
            assert!(seen.insert(id), "duplicate id {id}");
        }
        let mut highest = seen.iter().copied().max().unwrap_or(removed_id);
        for _ in 0..150 {
            sim.step(dt, world_time, &players);
            world_time += f64::from(dt);
            let ids: Vec<u32> = sim
                .cars()
                .into_iter()
                .map(|(id, _)| id)
                .chain(sim.peds().into_iter().map(|(id, _)| id))
                .collect();
            for id in ids {
                assert!(id != removed_id, "removed id reused");
                if seen.insert(id) {
                    assert!(id > highest, "new id {id} must exceed {highest}");
                    highest = id;
                }
            }
        }
        assert!(seen.len() > 1);
        assert!(highest >= removed_id);
    }

    #[test]
    fn npc_sim_without_players_spawns_nothing_and_goes_idle() {
        let mut sim = NpcSim::new();
        sim.step(1.0 / 30.0, 1.0, &[]);
        assert!(sim.cars().is_empty() && sim.peds().is_empty());
        let elapsed_idle = sim.app.world().resource::<Time<()>>().elapsed_secs();
        sim.step(1.0 / 30.0, 1.0 + 1.0 / 30.0, &[]);
        assert_eq!(
            sim.app.world().resource::<Time<()>>().elapsed_secs(),
            elapsed_idle,
            "empty sim must skip the schedule"
        );

        let dt = 1.0 / 30.0;
        let players = [(1u64, foot_player(Vec3::ZERO))];
        let mut world_time = step_many(&mut sim, 90, dt, 0.0, &players);
        assert!(!sim.cars().is_empty() || !sim.peds().is_empty());
        sim.step(dt, world_time, &[]);
        assert!(sim.cars().is_empty() && sim.peds().is_empty());
        world_time += f64::from(dt);
        let elapsed_clean = sim.app.world().resource::<Time<()>>().elapsed_secs();
        sim.step(dt, world_time, &[]);
        assert_eq!(
            sim.app.world().resource::<Time<()>>().elapsed_secs(),
            elapsed_clean
        );
    }

    #[test]
    #[ignore]
    fn npc_sim_step_cost_report() {
        let dt = 1.0 / 30.0;
        for count in [1usize, 16] {
            let mut sim = NpcSim::new();
            let positions: Vec<Vec3> = if count == 1 {
                vec![Vec3::ZERO]
            } else {
                let mut positions = Vec::new();
                for z in [-1200.0_f32, -400.0, 400.0, 1200.0] {
                    for x in [-1200.0_f32, -400.0, 400.0, 1200.0] {
                        positions.push(Vec3::new(x, 0.0, z));
                    }
                }
                positions
            };
            let players: Vec<(u64, NpcSimPlayer)> = positions
                .iter()
                .enumerate()
                .map(|(i, &position)| {
                    (
                        i as u64 + 1,
                        NpcSimPlayer {
                            position,
                            rotation: Quat::IDENTITY,
                            velocity: Vec3::ZERO,
                            body: NpcSimBody::RaceCar,
                        },
                    )
                })
                .collect();
            let warmup = if count == 1 { 150 } else { 330 };
            let mut world_time = step_many(&mut sim, warmup, dt, 0.0, &players);
            let measured = 300usize;
            let mut total = Duration::ZERO;
            let mut worst = Duration::ZERO;
            for _ in 0..measured {
                let before = Instant::now();
                sim.step(dt, world_time, &players);
                let elapsed = before.elapsed();
                total += elapsed;
                worst = worst.max(elapsed);
                world_time += f64::from(dt);
            }
            let average = total / measured as u32;
            println!(
                "NpcSim step cost: players={} cars={} peds={} steps={} avg={:.3} ms max={:.3} ms",
                count,
                sim.cars().len(),
                sim.peds().len(),
                measured,
                average.as_secs_f64() * 1000.0,
                worst.as_secs_f64() * 1000.0
            );
        }
    }
}
