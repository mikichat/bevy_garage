// 인도를 따라 걷는 보행자를 배치하고 움직이는 시스템

use crate::city::{CityLayout, RoadsideSlot, SIDEWALK_INNER, SIDEWALK_OUTER};
use bevy::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f32::consts::TAU;

/// Total number of pedestrians spawned across both sidewalks.
pub const PEDESTRIAN_COUNT: usize = 300;
/// Fixed seed so the city looks the same on every run.
const PEDESTRIAN_SEED: u64 = 0x5EED_C17E;

/// Clearance kept from both edges of the sidewalk band.
const BAND_MARGIN: f32 = 0.5;
/// Check radius and minimum track distance used by `CityLayout::is_clear`.
const CLEAR_RADIUS: f32 = 0.5;
const CLEAR_MIN_DISTANCE: f32 = SIDEWALK_INNER - 0.5;
/// Lateral range a pedestrian may occupy inside the sidewalk band. The inner
/// edge stays at least 10.2 m out so pedestrians clear the traffic light poles
/// standing at 9.5 m from the centerline.
const BAND_LOW: f32 = 10.2;
const BAND_HIGH: f32 = SIDEWALK_OUTER - BAND_MARGIN;
/// Walkability is precomputed at this many sub-steps per slot (2.5 m each).
pub const WALK_STEPS_PER_SLOT: usize = 4;

// Proportions (meters). Feet at y = 0, top of head at 1.75.
const HIP_HEIGHT: f32 = 0.84;
const LEG_RADIUS: f32 = 0.055;
const LEG_LENGTH: f32 = HIP_HEIGHT - 2.0 * LEG_RADIUS;
const LEG_SPACING: f32 = 0.09;
const BODY_RADIUS: f32 = 0.20;
const BODY_LENGTH: f32 = 0.48;
const BODY_CENTER_Y: f32 = 1.06;
const HEAD_RADIUS: f32 = 0.125;
const HEAD_CENTER_Y: f32 = 1.625;

// Animation tuning.
const LEG_SWING: f32 = 0.55;
const LEG_CADENCE: f32 = 3.6;
const BODY_BOB: f32 = 0.02;

const SHIRT_COLORS: [&str; 8] = [
    "#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#8d99ae", "#9b5de5", "#f15bb5",
];
const SKIN_TONES: [&str; 4] = ["#f1c27d", "#e0ac69", "#c68642", "#8d5524"];
const PANTS_COLORS: [&str; 3] = ["#264653", "#3d405b", "#4a4a4a"];

/// Which side of the track a pedestrian walks on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    fn slots(self, layout: &CityLayout) -> &[RoadsideSlot] {
        match self {
            Side::Left => &layout.left,
            Side::Right => &layout.right,
        }
    }
}

/// Marks a walking pedestrian (the parent entity of the body parts).
#[derive(Component, Debug)]
pub struct Pedestrian {
    pub side: Side,
    /// Lateral offset from the track centerline, inside the sidewalk band.
    pub lateral_offset: f32,
    /// Continuous slot parameter along its side (wraps in `0..slot_count`).
    pub slot: f32,
    /// Walking speed in meters per second.
    pub speed: f32,
    /// +1 walks along increasing slot indices, -1 the other way.
    pub direction: f32,
    /// Pivot entities of the two legs, animated around the hip.
    pub legs: [Entity; 2],
    /// Body and head children, which carry the walking bob.
    pub body: Entity,
    pub head: Entity,
    /// Walk cycle phase in radians.
    pub phase: f32,
}

/// Marks a child entity of a pedestrian that is animated by the walk system.
#[derive(Component, Debug)]
pub struct PedestrianPart;

/// Walkability flags at `WALK_STEPS_PER_SLOT` sub-steps per slot, computed once
/// at startup. Indexed only in O(1) by the walk system.
#[derive(Resource, Debug)]
pub struct WalkableSlots {
    pub left: Vec<bool>,
    pub right: Vec<bool>,
}

impl WalkableSlots {
    pub fn from_layout(layout: &CityLayout) -> Self {
        Self {
            left: side_walkability(layout, &layout.left),
            right: side_walkability(layout, &layout.right),
        }
    }

    fn flags(&self, side: Side) -> &[bool] {
        match side {
            Side::Left => &self.left,
            Side::Right => &self.right,
        }
    }

    /// Number of slots on `side`.
    pub fn slot_count(&self, side: Side) -> usize {
        self.flags(side).len() / WALK_STEPS_PER_SLOT
    }

    /// True when the sidewalk at continuous `slot` stays clear of the track.
    /// Both ends of the 2.5 m sub-step holding `slot` must be clear, so the
    /// pedestrian is hidden as soon as it enters a fold.
    pub fn is_walkable(&self, side: Side, slot: f32) -> bool {
        let flags = self.flags(side);
        let len = flags.len();
        if len == 0 {
            return false;
        }
        let steps = WALK_STEPS_PER_SLOT as f32;
        let fine = wrap_slot(slot, len / WALK_STEPS_PER_SLOT) * steps;
        let i = (fine.floor() as usize) % len;
        let j = (i + 1) % len;
        flags[i] && flags[j]
    }
}

/// Precomputes clearance at every sub-step of one side's sidewalk path.
fn side_walkability(layout: &CityLayout, slots: &[RoadsideSlot]) -> Vec<bool> {
    let middle = (BAND_LOW + BAND_HIGH) * 0.5;
    (0..slots.len() * WALK_STEPS_PER_SLOT)
        .map(|k| {
            let slot = k as f32 / WALK_STEPS_PER_SLOT as f32;
            [BAND_LOW, middle, BAND_HIGH].into_iter().all(|offset| {
                let (p, _) = sample_slot(slots, slot, offset);
                layout.is_clear(p, CLEAR_RADIUS, CLEAR_MIN_DISTANCE)
            })
        })
        .collect()
}

/// Shared mesh handles for all pedestrians.
struct PedestrianMeshes {
    body: Handle<Mesh>,
    head: Handle<Mesh>,
    leg: Handle<Mesh>,
}

/// Shared material handles for all pedestrians.
struct PedestrianMaterials {
    shirts: Vec<Handle<StandardMaterial>>,
    skins: Vec<Handle<StandardMaterial>>,
    pants: Vec<Handle<StandardMaterial>>,
}

pub fn spawn_pedestrians_system(
    mut commands: Commands,
    layout: Res<CityLayout>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let walkable = WalkableSlots::from_layout(&layout);
    let ped_meshes = PedestrianMeshes {
        body: meshes.add(Capsule3d::new(BODY_RADIUS, BODY_LENGTH)),
        head: meshes.add(Sphere::new(HEAD_RADIUS)),
        leg: meshes.add(Capsule3d::new(LEG_RADIUS, LEG_LENGTH)),
    };
    let ped_materials = PedestrianMaterials {
        shirts: make_materials(&mut materials, &SHIRT_COLORS),
        skins: make_materials(&mut materials, &SKIN_TONES),
        pants: make_materials(&mut materials, &PANTS_COLORS),
    };

    let mut rng = StdRng::seed_from_u64(PEDESTRIAN_SEED);
    let per_side = PEDESTRIAN_COUNT / 2;
    for side in [Side::Left, Side::Right] {
        let slots = side.slots(&layout);
        let n = slots.len();
        if n == 0 {
            continue;
        }
        // Even spacing with jitter spreads the crowd over the whole loop while
        // keeping deterministic, non-clumped placement.
        for k in 0..per_side {
            let slot = (k as f32 + rng.random_range(0.0..1.0)) * n as f32 / per_side as f32;
            spawn_pedestrian(
                &mut commands,
                &mut rng,
                &layout,
                &walkable,
                side,
                slot,
                &ped_meshes,
                &ped_materials,
            );
        }
    }
    commands.insert_resource(walkable);
}

fn make_materials(
    materials: &mut Assets<StandardMaterial>,
    colors: &[&str],
) -> Vec<Handle<StandardMaterial>> {
    colors
        .iter()
        .map(|hex| {
            materials.add(StandardMaterial {
                base_color: Srgba::hex(hex).unwrap().into(),
                perceptual_roughness: 0.85,
                ..default()
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn spawn_pedestrian(
    commands: &mut Commands,
    rng: &mut StdRng,
    layout: &CityLayout,
    walkable: &WalkableSlots,
    side: Side,
    slot: f32,
    meshes: &PedestrianMeshes,
    materials: &PedestrianMaterials,
) {
    let lateral_offset = rng.random_range(BAND_LOW..=BAND_HIGH);
    let speed = rng.random_range(1.0..=1.8);
    let direction = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    let shirt = materials.shirts[rng.random_range(0..materials.shirts.len())].clone();
    let skin = materials.skins[rng.random_range(0..materials.skins.len())].clone();
    let pants = materials.pants[rng.random_range(0..materials.pants.len())].clone();
    let phase = rng.random_range(0.0..TAU);

    let slots = side.slots(layout);
    let count = slots.len();
    let (pos, tangent) = sample_slot(slots, slot, lateral_offset);
    let facing = tangent * direction;
    let rotation = Quat::from_rotation_y(facing.x.atan2(facing.z));
    let hidden = count == 0 || !walkable.is_walkable(side, slot);

    let parent = commands.spawn_empty().id();
    let leg_mesh_offset = -HIP_HEIGHT * 0.5;
    let mut legs = [Entity::PLACEHOLDER; 2];
    for (i, x) in [-LEG_SPACING, LEG_SPACING].into_iter().enumerate() {
        let pivot = commands
            .spawn((
                PedestrianPart,
                Transform::from_xyz(x, HIP_HEIGHT, 0.0),
                Visibility::Inherited,
                ChildOf(parent),
            ))
            .id();
        commands.spawn((
            Mesh3d(meshes.leg.clone()),
            MeshMaterial3d(pants.clone()),
            Transform::from_xyz(0.0, leg_mesh_offset, 0.0),
            ChildOf(pivot),
        ));
        legs[i] = pivot;
    }
    let body = commands
        .spawn((
            PedestrianPart,
            Mesh3d(meshes.body.clone()),
            MeshMaterial3d(shirt),
            Transform::from_xyz(0.0, BODY_CENTER_Y, 0.0),
            ChildOf(parent),
        ))
        .id();
    let head = commands
        .spawn((
            PedestrianPart,
            Mesh3d(meshes.head.clone()),
            MeshMaterial3d(skin),
            Transform::from_xyz(0.0, HEAD_CENTER_Y, 0.0),
            ChildOf(parent),
        ))
        .id();

    commands.entity(parent).insert((
        Pedestrian {
            side,
            lateral_offset,
            slot: wrap_slot(slot, count),
            speed,
            direction,
            legs,
            body,
            head,
            phase,
        },
        Transform::from_translation(pos).with_rotation(rotation),
        if hidden {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        },
    ));
}

pub fn pedestrian_walk_system(
    time: Res<Time>,
    layout: Res<CityLayout>,
    walkable: Res<WalkableSlots>,
    mut pedestrians: Query<(&mut Pedestrian, &mut Transform, &mut Visibility)>,
    mut part_transforms: Query<&mut Transform, (With<PedestrianPart>, Without<Pedestrian>)>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (mut ped, mut transform, mut visibility) in &mut pedestrians {
        let slots = ped.side.slots(&layout);
        if slots.len() < 2 {
            continue;
        }
        let distance = ped.speed * dt;
        ped.slot = advance_slot(
            slots,
            ped.slot,
            ped.lateral_offset,
            ped.direction * distance,
        );

        // O(1) lookup of the startup-precomputed sub-step flags.
        let clear = walkable.is_walkable(ped.side, ped.slot);
        let hidden = !clear;
        if hidden != matches!(*visibility, Visibility::Hidden) {
            *visibility = if hidden {
                Visibility::Hidden
            } else {
                Visibility::Inherited
            };
        }
        if hidden {
            continue;
        }

        let (pos, tangent) = sample_slot(slots, ped.slot, ped.lateral_offset);
        let facing = tangent * ped.direction;
        // The root stays on the ground; only the upper body bobs.
        transform.translation = Vec3::new(pos.x, 0.0, pos.z);
        transform.rotation = Quat::from_rotation_y(facing.x.atan2(facing.z));

        ped.phase = (ped.phase + distance * LEG_CADENCE) % TAU;
        let bob = (2.0 * ped.phase).sin() * BODY_BOB;
        if let Ok(mut body) = part_transforms.get_mut(ped.body) {
            body.translation.y = BODY_CENTER_Y + bob;
        }
        if let Ok(mut head) = part_transforms.get_mut(ped.head) {
            head.translation.y = HEAD_CENTER_Y + bob;
        }
        let swing = ped.phase.sin() * LEG_SWING;
        if let Ok(mut left) = part_transforms.get_mut(ped.legs[0]) {
            left.rotation = Quat::from_rotation_x(swing);
        }
        if let Ok(mut right) = part_transforms.get_mut(ped.legs[1]) {
            right.rotation = Quat::from_rotation_x(-swing);
        }
    }
}

/// Wraps a continuous slot parameter into `[0, count)`.
fn wrap_slot(slot: f32, count: usize) -> f32 {
    if count == 0 {
        return 0.0;
    }
    slot.rem_euclid(count as f32)
}

/// Position and unit walking tangent (towards increasing slots) at a continuous
/// slot parameter, interpolating between the consecutive slots' center points
/// and offsetting by `offset` along the interpolated outward direction.
fn sample_slot(slots: &[RoadsideSlot], slot: f32, offset: f32) -> (Vec3, Vec3) {
    let count = slots.len();
    if count == 0 {
        return (Vec3::ZERO, Vec3::Z);
    }
    let slot = wrap_slot(slot, count);
    let i = (slot.floor() as usize).min(count - 1);
    let j = (i + 1) % count;
    let f = slot - i as f32;
    // Interpolate the center line and rotate the outward direction instead of
    // lerping the offset points directly: at sharp corners the chord of offset
    // points cuts into the track, leaving the sidewalk band.
    let center = slots[i].center.lerp(slots[j].center, f);
    let outward = slots[i]
        .outward
        .lerp(slots[j].outward, f)
        .normalize_or_zero();
    let pos = center + outward * offset;
    let mut tangent = slots[i]
        .forward
        .lerp(slots[j].forward, f)
        .normalize_or_zero();
    if tangent == Vec3::ZERO {
        tangent = slots[i].forward;
    }
    (pos, tangent)
}

/// Distance between slot `i` and the next slot at lateral `offset`.
fn segment_length(slots: &[RoadsideSlot], i: usize, offset: f32) -> f32 {
    let count = slots.len();
    let j = (i + 1) % count;
    slots[i].at(offset).distance(slots[j].at(offset)).max(1e-4)
}

/// Advances a continuous slot parameter by `meters` along the side's slot
/// polyline. Negative values walk backwards. Wraps around the loop.
fn advance_slot(slots: &[RoadsideSlot], slot: f32, offset: f32, meters: f32) -> f32 {
    let count = slots.len();
    if count == 0 {
        return 0.0;
    }
    let mut slot = wrap_slot(slot, count);
    let mut remaining = meters.abs();
    let forward = meters >= 0.0;
    let max_steps = count * 2 + 64;
    let mut steps = 0;

    while remaining > 0.0 && steps < max_steps {
        steps += 1;
        let i = (slot.floor() as usize).min(count - 1);
        let f = slot - i as f32;
        if forward {
            let seg_len = segment_length(slots, i, offset);
            let to_end = (1.0 - f) * seg_len;
            if remaining < to_end {
                slot = i as f32 + f + remaining / seg_len;
                remaining = 0.0;
            } else {
                remaining -= to_end;
                let j = (i + 1) % count;
                slot = if j == 0 { 0.0 } else { j as f32 };
            }
        } else if f <= 1e-6 {
            // Exactly on a slot boundary: step back into the previous segment.
            let prev = (i + count - 1) % count;
            let seg_len = segment_length(slots, prev, offset);
            if remaining < seg_len {
                slot = prev as f32 + 1.0 - remaining / seg_len;
                remaining = 0.0;
            } else {
                remaining -= seg_len;
                slot = prev as f32;
            }
        } else {
            let seg_len = segment_length(slots, i, offset);
            let to_start = f * seg_len;
            if remaining < to_start {
                slot = i as f32 + f - remaining / seg_len;
                remaining = 0.0;
            } else {
                remaining -= to_start;
                slot = i as f32;
            }
        }
    }
    wrap_slot(slot, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Track;

    fn layout() -> CityLayout {
        CityLayout::from_track(&Track::new(), 10.)
    }

    #[test]
    fn sample_stays_in_sidewalk_band_of_nearest_slot() {
        let layout = layout();
        for side in [Side::Left, Side::Right] {
            let slots = side.slots(&layout);
            let n = slots.len();
            assert!(n > 100);
            for offset in [BAND_LOW, (BAND_LOW + BAND_HIGH) * 0.5, BAND_HIGH] {
                for step in 0..(n * 4) {
                    let slot = step as f32 * 0.25;
                    let (p, tangent) = sample_slot(slots, slot, offset);
                    // On a slot the sample is exactly the slot's band point.
                    if step % 4 == 0 {
                        assert!(
                            p.distance(slots[step / 4].at(offset)) < 1e-3,
                            "{side:?} slot {slot} is not on its band point"
                        );
                    }
                    // The point belongs to the band of the neighbouring slot it is
                    // closer to: its lateral projection stays near the sidewalk band
                    // and it stays within the spacing of that slot's center.
                    let i = step / 4;
                    let j = (i + 1) % n;
                    let nearest = if slots[i].center.distance(p) <= slots[j].center.distance(p) {
                        &slots[i]
                    } else {
                        &slots[j]
                    };
                    // Points that are visible (clear of the track) stay inside the
                    // sidewalk band of the nearest slot; points outside the band are
                    // in a fold and get hidden by the walk system.
                    let nearest_distance = nearest.center.distance(p);
                    let clear = layout.is_clear(p, CLEAR_RADIUS, CLEAR_MIN_DISTANCE);
                    assert!(
                        !clear
                            || (SIDEWALK_INNER..=SIDEWALK_OUTER + 0.6)
                                .contains(&nearest_distance),
                        "{side:?} slot {slot} offset {offset}: nearest slot distance {nearest_distance}"
                    );
                    // The point stays near the band points of the two slots it is
                    // interpolated between: within half the slot chord plus a
                    // margin for corners.
                    let band_a = slots[i].at(offset);
                    let band_b = slots[j].at(offset);
                    let to_band = (p - band_a).length().min((p - band_b).length());
                    let half_chord = 0.5 * band_a.distance(band_b);
                    assert!(
                        to_band <= half_chord + 0.6,
                        "{side:?} slot {slot} offset {offset}: {to_band} m from the nearest band point"
                    );
                    assert!(p.y.abs() < 1e-4);
                    assert!((tangent.length() - 1.0).abs() < 1e-3);
                    assert!(tangent.y.abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn sample_is_periodic() {
        let layout = layout();
        for side in [Side::Left, Side::Right] {
            let slots = side.slots(&layout);
            let n = slots.len() as f32;
            let offset = 11.0;
            for slot in [0.0, 0.37, 12.8, n - 0.4] {
                let a = sample_slot(slots, slot, offset).0;
                let b = sample_slot(slots, slot + n, offset).0;
                let c = sample_slot(slots, slot - n, offset).0;
                let d = sample_slot(slots, slot + 3.0 * n, offset).0;
                assert!(a.distance(b) < 1e-3, "slot {slot} + n");
                assert!(a.distance(c) < 1e-3, "slot {slot} - n");
                assert!(a.distance(d) < 1e-3, "slot {slot} + 3n");
            }
        }
    }

    #[test]
    fn advance_wraps_forward_and_backward() {
        let layout = layout();
        for side in [Side::Left, Side::Right] {
            let slots = side.slots(&layout);
            let count = slots.len();
            let n = count as f32;
            let offset = 11.0;
            let seg = segment_length(slots, 0, offset);
            let wrap_seg = segment_length(slots, count - 1, offset);

            // Forward across the end of the loop: n - 0.5 reaches the last slot
            // after half the wrap segment and slot 0 after all of it.
            let half_wrap = advance_slot(slots, n - 0.5, offset, wrap_seg * 0.5);
            assert!(
                (wrap_slot(half_wrap, count) - 0.0).abs() < 1e-3 || (half_wrap - n).abs() < 1e-3,
                "{side:?} forward half wrap gave {half_wrap}"
            );
            let across = advance_slot(slots, n - 0.5, offset, wrap_seg * 0.5 + seg * 0.25);
            assert!(
                (across - 0.25).abs() < 1e-3,
                "{side:?} forward wrap gave {across}"
            );
            // Backward across the start of the loop: 0 -> n - 0.5.
            let backward = advance_slot(slots, 0.0, offset, -wrap_seg * 0.5);
            assert!(
                (backward - (n - 0.5)).abs() < 1e-3,
                "{side:?} backward wrap gave {backward}"
            );
            let across_back = advance_slot(slots, 0.25, offset, -(seg * 0.25 + wrap_seg * 0.5));
            assert!(
                (across_back - (n - 0.5)).abs() < 1e-3,
                "{side:?} backward wrap gave {across_back}"
            );
            // Backward from an exact slot boundary must also move.
            let backward_boundary = advance_slot(slots, 0.0, offset, -wrap_seg);
            assert!(
                (backward_boundary - (n - 1.0)).abs() < 1e-3,
                "{side:?} boundary backward gave {backward_boundary}"
            );

            // One full loop in either direction returns to the start.
            let total: f32 = (0..count).map(|i| segment_length(slots, i, offset)).sum();
            let start = 0.3;
            let looped_fwd = advance_slot(slots, start, offset, total);
            let looped_back = advance_slot(slots, start, offset, -total);
            assert!((wrap_slot(looped_fwd, count) - start).abs() < 1e-2);
            assert!((wrap_slot(looped_back, count) - start).abs() < 1e-2);

            // Walking forward then back by the same distance restores the point,
            // including across the wrap.
            for start in [n - 0.25, 0.25, 4.6] {
                let p0 = sample_slot(slots, start, offset).0;
                let forward = advance_slot(slots, start, offset, seg * 0.4);
                let back = advance_slot(slots, forward, offset, -seg * 0.4);
                let p2 = sample_slot(slots, back, offset).0;
                assert!(p0.distance(p2) < 1e-2, "{side:?} start {start}");
            }
        }
    }

    #[test]
    fn advance_moves_along_the_polyline_at_walking_speed() {
        let layout = layout();
        for side in [Side::Left, Side::Right] {
            let slots = side.slots(&layout);
            let offset = 10.5;
            let seg = segment_length(slots, 3, offset);
            // Half a segment lands on the midpoint of the two slot points.
            let moved = advance_slot(slots, 3.0, offset, seg * 0.5);
            let expected = slots[3].at(offset).lerp(slots[4].at(offset), 0.5);
            let (p, _) = sample_slot(slots, moved, offset);
            assert!(p.distance(expected) < 1e-3);
            // A small step matches the walked distance.
            let step = 1.3 * (1.0 / 60.0);
            let (a, _) = sample_slot(slots, 5.2, offset);
            let next = advance_slot(slots, 5.2, offset, step);
            let (b, _) = sample_slot(slots, next, offset);
            assert!((a.distance(b) - step).abs() < 1e-3);
        }
    }

    #[test]
    fn walkable_flags_follow_is_clear() {
        let layout = layout();
        let walkable = WalkableSlots::from_layout(&layout);
        // Pedestrians stay clear of the traffic light poles at 9.5 m and keep
        // half a metre inside the outer sidewalk edge.
        const _: () = assert!(BAND_LOW >= 10.2);
        const _: () = assert!(BAND_HIGH <= SIDEWALK_OUTER - 0.5);
        for side in [Side::Left, Side::Right] {
            let slots = side.slots(&layout);
            let flags = walkable.flags(side);
            assert_eq!(walkable.slot_count(side), slots.len());
            assert_eq!(flags.len(), slots.len() * WALK_STEPS_PER_SLOT);
            let middle = (BAND_LOW + BAND_HIGH) * 0.5;
            let mut clear_count = 0;
            for k in 0..flags.len() {
                let slot = k as f32 / WALK_STEPS_PER_SLOT as f32;
                let expected = [BAND_LOW, middle, BAND_HIGH].into_iter().all(|offset| {
                    let (p, _) = sample_slot(slots, slot, offset);
                    layout.is_clear(p, CLEAR_RADIUS, CLEAR_MIN_DISTANCE)
                });
                assert_eq!(flags[k], expected, "{side:?} sub-step {k}");
                // The lookup requires both ends of the containing sub-step.
                let next = flags[(k + 1) % flags.len()];
                for f in [0.0, 0.5, 0.99] {
                    let s = slot + f / WALK_STEPS_PER_SLOT as f32;
                    assert_eq!(walkable.is_walkable(side, s), expected && next);
                    assert_eq!(
                        walkable.is_walkable(side, s + slots.len() as f32),
                        expected && next
                    );
                }
                if expected {
                    clear_count += 1;
                }
            }
            assert!(clear_count > 0);
        }
        // The track folds near itself, so some sub-steps are blocked.
        assert!(walkable.left.iter().chain(&walkable.right).any(|&c| !c));
    }
}
