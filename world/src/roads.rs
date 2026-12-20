// 지면·청크별 도로/인도/빌딩/신호등 메시를 생성하고 신호등 색을 갱신하는 시스템
use bevy::prelude::*;

/// Spawns the always-loaded flat ground collider (and a ground mesh) covering `RoadGraph::bounds`.
/// TODO(world-roads worker).
pub fn world_ground_start_system() {}

/// Spawns road surfaces, lane markings, sidewalks, buildings and signal lights for each
/// `ChunkLoaded`, tagging every entity with `ChunkMember`. TODO(world-roads worker).
pub fn spawn_chunk_system() {}

/// Updates signal light visuals from `RoadGraph::signal`. TODO(world-roads worker).
pub fn signal_light_system() {}
