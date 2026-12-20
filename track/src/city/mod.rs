// 트랙 주변 도시(빌딩·신호등·보행자)를 배치하는 플러그인과 공유 레이아웃
pub mod building;
pub mod pedestrian;
pub mod traffic_light;

use crate::Track;
use bevy::prelude::*;

pub use building::*;
pub use pedestrian::*;
pub use traffic_light::*;

/// Distance from the track centerline to the track walls (see `track_start_system`).
pub const WALL_OFFSET: f32 = 7.5;
/// Sidewalk band, measured from the track centerline.
pub const SIDEWALK_INNER: f32 = 9.;
pub const SIDEWALK_OUTER: f32 = 13.;
/// Buildings start this far from the track centerline.
pub const BUILDING_START: f32 = 16.;
/// The ground plane extends this far past the track bounding box (see `spawn_ground_heightfield`).
pub const GROUND_PADDING: f32 = 100.;

/// A point next to the track, sampled at regular intervals along it on one side.
#[derive(Clone, Copy, Debug)]
pub struct RoadsideSlot {
    /// Point on the track centerline (y = 0).
    pub center: Vec3,
    /// Unit direction along the track.
    pub forward: Vec3,
    /// Unit horizontal direction away from the track, towards this slot's side.
    pub outward: Vec3,
    /// Distance along the track polyline from its first point.
    pub meter: f32,
    /// Sequential index of this slot along its side.
    pub index: usize,
}

impl RoadsideSlot {
    /// Point `distance` meters from the centerline on this slot's side.
    pub fn at(&self, distance: f32) -> Vec3 {
        self.center + self.outward * distance
    }
}

/// Shared placement data for the city, computed once from the track.
#[derive(Resource, Debug)]
pub struct CityLayout {
    /// Track centerline points (closed loop), y = 0.
    pub centerline: Vec<Vec3>,
    /// Slots on the left side of the track, in track order.
    pub left: Vec<RoadsideSlot>,
    /// Slots on the right side of the track, in track order.
    pub right: Vec<RoadsideSlot>,
    /// Ground plane bounds (x, z) the city must stay inside.
    pub ground_min: Vec2,
    pub ground_max: Vec2,
}

impl CityLayout {
    pub fn from_track(track: &Track, spacing: f32) -> Self {
        let centerline: Vec<Vec3> = track
            .points
            .iter()
            .map(|p| Vec3::new(p.x, 0., p.z))
            .collect();

        let mut min = Vec2::splat(f32::MAX);
        let mut max = Vec2::splat(f32::MIN);
        for p in &centerline {
            min = min.min(p.xz());
            max = max.max(p.xz());
        }

        let mut left = vec![];
        let mut right = vec![];
        let mut meter = 0.;
        let mut next_slot = 0.;
        for w in centerline.windows(2) {
            let (a, b) = (w[0], w[1]);
            let len = a.distance(b);
            if len < f32::EPSILON {
                continue;
            }
            let forward = (b - a) / len;
            let left_dir = Vec3::new(forward.z, 0., -forward.x);
            while next_slot <= meter + len {
                let center = a + forward * (next_slot - meter);
                let slot = |outward: Vec3, index: usize| RoadsideSlot {
                    center,
                    forward,
                    outward,
                    meter: next_slot,
                    index,
                };
                left.push(slot(left_dir, left.len()));
                right.push(slot(-left_dir, right.len()));
                next_slot += spacing;
            }
            meter += len;
        }

        Self {
            centerline,
            left,
            right,
            ground_min: min - Vec2::splat(GROUND_PADDING),
            ground_max: max + Vec2::splat(GROUND_PADDING),
        }
    }

    /// All slots on both sides.
    pub fn slots(&self) -> impl Iterator<Item = &RoadsideSlot> {
        self.left.iter().chain(self.right.iter())
    }

    /// Horizontal distance from `p` to the nearest point of the track centerline.
    pub fn distance_to_track(&self, p: Vec3) -> f32 {
        let p = p.xz();
        self.centerline
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0].xz(), w[1].xz());
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(f32::EPSILON)).clamp(0., 1.);
                p.distance(a + ab * t)
            })
            .fold(f32::MAX, f32::min)
    }

    /// True when a footprint of `radius` around `p` stays at least `min_distance`
    /// from the track centerline and inside the ground plane.
    pub fn is_clear(&self, p: Vec3, radius: f32, min_distance: f32) -> bool {
        let inside = p.x - radius >= self.ground_min.x
            && p.x + radius <= self.ground_max.x
            && p.z - radius >= self.ground_min.y
            && p.z + radius <= self.ground_max.y;
        inside && self.distance_to_track(p) >= min_distance + radius
    }
}

pub struct CityPlugin;

impl Plugin for CityPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(CityLayout::from_track(&Track::new(), 10.))
            .add_systems(
                Startup,
                (
                    spawn_buildings_system,
                    spawn_traffic_lights_system,
                    spawn_pedestrians_system,
                ),
            )
            .add_systems(Update, (traffic_light_cycle_system, pedestrian_walk_system));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_has_slots_with_clear_building_space() {
        let layout = CityLayout::from_track(&Track::new(), 10.);
        assert!(layout.left.len() > 100);
        assert_eq!(layout.left.len(), layout.right.len());
        let clear = layout
            .slots()
            .filter(|s| layout.is_clear(s.at(BUILDING_START + 5.), 5., BUILDING_START))
            .count();
        println!(
            "slots per side: {}, clear building spots: {clear}",
            layout.left.len()
        );
        assert!(clear > layout.left.len());
        for s in layout.slots() {
            assert!((s.at(1.) - s.center).dot(s.forward).abs() < 1e-3);
        }
    }
}
