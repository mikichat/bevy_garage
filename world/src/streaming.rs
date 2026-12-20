// 플레이어 주변 청크를 로드·언로드하고 ChunkLoaded/ChunkUnloaded 메시지를 내보내는 스트리밍 시스템
use bevy::prelude::*;

/// Keeps `ActiveChunks` equal to the chunks within `LOAD_RADIUS` of the `Player`,
/// writes `ChunkLoaded` / `ChunkUnloaded`, and despawns `ChunkMember` entities of
/// unloaded chunks. TODO(world-roads worker).
pub fn chunk_streaming_system() {}
