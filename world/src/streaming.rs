// 플레이어 주변 청크를 로드·언로드하고 ChunkLoaded/ChunkUnloaded 메시지를 내보내는 스트리밍 시스템
use crate::{
    chunk_bounds, chunk_of, ActiveChunks, ChunkLoaded, ChunkMember, ChunkUnloaded, RoadGraph,
    LOAD_RADIUS,
};
use bevy::prelude::*;
use bevy_garage_car::Player;
use std::collections::HashSet;

/// Maximum number of new chunks that become active (and are spawned) per frame.
/// Startup requests (2 * LOAD_RADIUS + 1)^2 chunks at once, so spreading the
/// spawns over a few frames keeps the first frames smooth.
pub const CHUNKS_PER_FRAME: usize = 2;

/// Chunks within `radius` (Chebyshev) of `focus` whose square overlaps the
/// city bounds `(min, max)` in x/z. Pure function so it can be unit tested.
pub fn desired_chunks(focus: IVec2, radius: i32, min: Vec2, max: Vec2) -> HashSet<IVec2> {
    let mut desired = HashSet::new();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let c = focus + IVec2::new(dx, dz);
            let (cmin, cmax) = chunk_bounds(c);
            // Overlap (not mere touching) with the city bounds.
            if cmax.x > min.x && cmin.x < max.x && cmax.y > min.y && cmin.y < max.y {
                desired.insert(c);
            }
        }
    }
    desired
}

/// Sorted (to_load, to_unload) difference between the active and desired sets.
/// `to_load` is ordered nearest-first from `focus` (squared chunk distance,
/// coordinates as a deterministic tie-breaker), so the per-frame load budget
/// always goes to chunks closest to the player. `to_unload` is sorted by
/// coordinates for deterministic message order.
pub fn diff_chunks(
    active: &HashSet<IVec2>,
    desired: &HashSet<IVec2>,
    focus: IVec2,
) -> (Vec<IVec2>, Vec<IVec2>) {
    let mut to_load: Vec<IVec2> = desired.difference(active).copied().collect();
    let mut to_unload: Vec<IVec2> = active.difference(desired).copied().collect();
    to_load.sort_by_key(|&c| {
        let d = c - focus;
        (d.x * d.x + d.y * d.y, c.x, c.y)
    });
    to_unload.sort_by_key(|c| (c.x, c.y));
    (to_load, to_unload)
}

/// Chunk used as the streaming focus for an optional player position.
/// With no Player entity, keep the previous focus instead of falling back to
/// the origin; only a session that never had a player starts at the origin.
pub fn focus_chunk(player_position: Option<Vec3>, previous: Option<IVec2>) -> IVec2 {
    match player_position {
        Some(p) => chunk_of(p),
        None => previous.unwrap_or(IVec2::ZERO),
    }
}

#[derive(Default)]
pub struct StreamCache {
    focus: Option<IVec2>,
    desired: HashSet<IVec2>,
}

/// Keeps `ActiveChunks` equal to the chunks within `LOAD_RADIUS` of the `Player`,
/// writes `ChunkLoaded` / `ChunkUnloaded`, and despawns `ChunkMember` entities of
/// unloaded chunks.
pub fn chunk_streaming_system(
    mut commands: Commands,
    players: Query<&Transform, With<Player>>,
    graph: Res<RoadGraph>,
    mut active: ResMut<ActiveChunks>,
    members: Query<(Entity, &ChunkMember)>,
    mut loaded: MessageWriter<ChunkLoaded>,
    mut unloaded: MessageWriter<ChunkUnloaded>,
    mut cache: Local<StreamCache>,
) {
    let player_position = players.iter().next().map(|t| t.translation);
    let focus = focus_chunk(player_position, cache.focus);

    if cache.focus != Some(focus) {
        cache.focus = Some(focus);
        let (min, max) = graph.bounds();
        cache.desired = desired_chunks(focus, LOAD_RADIUS, min, max);
    }

    // Steady state: same player chunk and every desired chunk already active.
    // No allocation or entity scans on these frames.
    if active.0 == cache.desired {
        return;
    }

    let (to_load, to_unload) = diff_chunks(&active.0, &cache.desired, focus);

    if !to_unload.is_empty() {
        let unload_set: HashSet<IVec2> = to_unload.iter().copied().collect();
        for (entity, member) in &members {
            if unload_set.contains(&member.0) {
                commands.entity(entity).despawn();
            }
        }
        for c in to_unload {
            active.0.remove(&c);
            unloaded.write(ChunkUnloaded(c));
        }
    }

    for c in to_load.into_iter().take(CHUNKS_PER_FRAME) {
        active.0.insert(c);
        loaded.write(ChunkLoaded(c));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_defaults_to_origin_without_a_player() {
        assert_eq!(focus_chunk(None, None), IVec2::ZERO);
        assert_eq!(
            focus_chunk(Some(Vec3::new(-1., 0., 250.)), None),
            IVec2::new(-1, 1)
        );
    }

    #[test]
    fn focus_keeps_last_chunk_when_player_is_absent() {
        let last = IVec2::new(-3, 2);
        assert_eq!(focus_chunk(None, Some(last)), last);
        // A present player still wins over the cached focus.
        assert_eq!(
            focus_chunk(Some(Vec3::new(-1., 0., 250.)), Some(last)),
            IVec2::new(-1, 1)
        );
    }

    #[test]
    fn desired_is_5x5_inside_city() {
        let (min, max) = (Vec2::splat(-1500.), Vec2::splat(1500.));
        let desired = desired_chunks(IVec2::ZERO, LOAD_RADIUS, min, max);
        assert_eq!(desired.len(), 25);
        for dz in -2..=2 {
            for dx in -2..=2 {
                assert!(desired.contains(&IVec2::new(dx, dz)));
            }
        }
    }

    #[test]
    fn desired_only_keeps_chunks_overlapping_bounds() {
        let (min, max) = (Vec2::splat(-1500.), Vec2::splat(1500.));
        // Chunk columns -7..=6 overlap [-1500, 1500] (chunk -7 ends at -1440,
        // chunk 6 starts at 1440; chunks 7 and -8 are outside).
        let desired = desired_chunks(IVec2::new(6, 6), 2, min, max);
        assert_eq!(desired.len(), 9);
        for dz in 4..=6 {
            for dx in 4..=6 {
                assert!(desired.contains(&IVec2::new(dx, dz)));
            }
        }
        assert!(!desired.contains(&IVec2::new(7, 6)));
        assert!(!desired.contains(&IVec2::new(6, 7)));

        // Far away from the city nothing is desired.
        let far = desired_chunks(IVec2::new(100, 100), LOAD_RADIUS, min, max);
        assert!(far.is_empty());
    }

    #[test]
    fn diff_reports_new_and_missing_chunks_in_order() {
        let active: HashSet<IVec2> = [
            IVec2::new(0, 0),
            IVec2::new(1, 0),
            IVec2::new(0, 1),
        ]
        .into_iter()
        .collect();
        let desired: HashSet<IVec2> = [
            IVec2::new(0, 1),
            IVec2::new(2, 1),
            IVec2::new(-1, 0),
        ]
        .into_iter()
        .collect();
        let (to_load, to_unload) = diff_chunks(&active, &desired, IVec2::ZERO);
        assert_eq!(to_load, vec![IVec2::new(-1, 0), IVec2::new(2, 1)]);
        assert_eq!(to_unload, vec![IVec2::new(0, 0), IVec2::new(1, 0)]);
        assert_eq!(
            diff_chunks(&desired, &desired, IVec2::ZERO),
            (vec![], vec![])
        );
    }

    #[test]
    fn to_load_is_sorted_nearest_first_with_deterministic_ties() {
        let active = HashSet::new();
        let desired: HashSet<IVec2> = [
            IVec2::new(0, 0),
            IVec2::new(2, 0),
            IVec2::new(0, 2),
            IVec2::new(-1, 0),
            IVec2::new(0, -1),
            IVec2::new(1, 1),
            IVec2::new(1, -1),
            IVec2::new(-1, 1),
            IVec2::new(-1, -1),
        ]
        .into_iter()
        .collect();
        let focus = IVec2::ZERO;
        let (to_load, _) = diff_chunks(&active, &desired, focus);
        assert_eq!(
            to_load,
            vec![
                IVec2::new(0, 0),   // distance 0
                IVec2::new(-1, 0),  // distance 1, coordinate tie-break
                IVec2::new(0, -1),  // distance 1
                IVec2::new(-1, -1), // distance 2, coordinate tie-break
                IVec2::new(-1, 1),
                IVec2::new(1, -1),
                IVec2::new(1, 1),
                IVec2::new(0, 2), // distance 4
                IVec2::new(2, 0),
            ]
        );
        // The per-frame budget takes the first (nearest) entries.
        let budget: Vec<IVec2> = to_load.into_iter().take(CHUNKS_PER_FRAME).collect();
        assert_eq!(budget, vec![focus, IVec2::new(-1, 0)]);
    }
}
