// 도로 그래프 차선을 따라 달리며 신호를 지키는 NPC 차량(키네마틱)을 스폰·구동하는 시스템
use bevy::prelude::*;

/// Spawns / despawns NPC cars on lanes of loaded chunks. TODO(world-traffic worker).
pub fn traffic_spawn_system() {}

/// Moves NPC cars along lanes, turns at intersections, obeys signals, keeps distance.
/// TODO(world-traffic worker).
pub fn traffic_drive_system() {}
