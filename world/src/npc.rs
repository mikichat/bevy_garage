// NPC 차·보행자를 서버에서 계산(NpcSim)하고 클라이언트에서 그대로 보여주기(퍼펫) 위한 공용 API
use bevy::prelude::*;

use crate::{PedestrianAssets, VehicleKind, VehicleModels};

/// Number of distinct pedestrian looks (`NpcPedPose::look`).
pub const PED_LOOKS: u8 = 8;

/// Who decides what NPCs do. `Remote` turns off local NPC spawning and driving.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NpcAuthority {
    #[default]
    Local,
    Remote,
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
    _commands: &mut Commands,
    _models: &VehicleModels,
    _pose: NpcCarPose,
) -> Entity {
    Entity::PLACEHOLDER
}

/// Spawns a pedestrian that follows its `NpcPedPose`.
pub fn spawn_ped_puppet(
    _commands: &mut Commands,
    _assets: &PedestrianAssets,
    _pose: NpcPedPose,
) -> Entity {
    Entity::PLACEHOLDER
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

/// Headless NPC simulation for the server: the same traffic and pedestrian systems
/// as single player, around any number of players, without a window or assets.
pub struct NpcSim {}

impl NpcSim {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {}
    }

    /// Advances by `dt` seconds. `world_time` drives the traffic signals. `players`
    /// pairs a stable id with each player's latest state.
    pub fn step(&mut self, _dt: f32, _world_time: f64, _players: &[(u64, NpcSimPlayer)]) {}

    /// Ids are never reused; cars and pedestrians share one id space.
    pub fn cars(&self) -> Vec<(u32, NpcCarPose)> {
        Vec::new()
    }

    pub fn peds(&self) -> Vec<(u32, NpcPedPose)> {
        Vec::new()
    }

    pub fn car(&self, _id: u32) -> Option<NpcCarPose> {
        None
    }

    /// Removes a hijacked car. False when it no longer exists.
    pub fn remove_car(&mut self, _id: u32) -> bool {
        false
    }
}
