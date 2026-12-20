// 트랙 바깥쪽에 절차적 빌딩을 생성하는 시스템

use super::{CityLayout, RoadsideSlot, BUILDING_START};
use bevy::prelude::*;
use bevy_garage_car::STATIC_GROUP;
use bevy_rapier3d::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Fixed seed so the city looks identical on every run.
const CITY_SEED: u64 = 0x5eed_c17a_0000_0001;
/// Upper bound on spawned buildings (roof caps stay within ~1600 entities).
const MAX_BUILDINGS: usize = 800;

/// Inner-edge distance from the track centerline for each building row.
const ROW_OFFSETS: [f32; 3] = [BUILDING_START, 38.0, 65.0];
/// Probability that a slot attempts to place a building in each row.
const ROW_CHANCE: [f32; 3] = [0.55, 0.42, 0.30];
/// Minimum gap between footprints of two buildings.
const FOOTPRINT_GAP: f32 = 0.25;
/// Tiny safety margin so the is_clear boundary check passes despite float error.
const CLEAR_MARGIN: f32 = 0.05;

/// Palette index count (masonry + glass materials).
pub const STYLE_COUNT: usize = 7;
/// Style index for the shared dark roof material.
pub const STYLE_ROOF: usize = STYLE_COUNT;

/// Marks a spawned building body.
#[derive(Component, Debug, Clone, Copy)]
pub struct Building {
    pub footprint_radius: f32,
    pub height: f32,
}

/// Deterministic placement result for one building, before it becomes an entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildingPlan {
    /// Center of the footprint on the ground (y = 0).
    pub base: Vec3,
    /// Yaw aligning local +X with the slot's forward direction.
    pub rotation: Quat,
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    /// Material palette index used for the body.
    pub style: usize,
    /// Circumscribed horizontal radius used for clearance and overlap checks.
    pub footprint_radius: f32,
}

impl BuildingPlan {
    fn top(&self) -> Vec3 {
        self.base + Vec3::Y * self.height
    }
}

/// Place buildings in rows behind the sidewalk on both sides of the track.
/// Pure function of the layout so it can be unit tested without a Bevy app.
pub fn plan_buildings(layout: &CityLayout) -> Vec<BuildingPlan> {
    let mut rng = StdRng::seed_from_u64(CITY_SEED);
    let mut plans: Vec<BuildingPlan> = Vec::new();
    let mut placed: Vec<(Vec2, f32)> = Vec::new();

    // Walk the track once, alternating sides so both sides fill evenly.
    for (left, right) in layout.left.iter().zip(layout.right.iter()) {
        for slot in [left, right] {
            if plans.len() >= MAX_BUILDINGS {
                return plans;
            }
            for (row, row_chance) in ROW_CHANCE.iter().copied().enumerate() {
                if plans.len() >= MAX_BUILDINGS {
                    return plans;
                }
                let roll: f32 = rng.random_range(0.0..1.0);
                if roll > row_chance {
                    continue;
                }
                let plan = make_plan(&mut rng, slot, row);
                let center = plan.base.xz();
                let overlaps = placed
                    .iter()
                    .any(|&(other, radius)| center.distance(other) < plan.footprint_radius + radius + FOOTPRINT_GAP);
                if overlaps || !layout.is_clear(plan.base, plan.footprint_radius, BUILDING_START) {
                    continue;
                }
                placed.push((center, plan.footprint_radius));
                plans.push(plan);
            }
        }
    }
    plans
}

fn make_plan(rng: &mut StdRng, slot: &RoadsideSlot, row: usize) -> BuildingPlan {
    let (width, depth): (f32, f32) = match row {
        0 => (rng.random_range(8.0..16.0), rng.random_range(8.0..14.0)),
        1 => (rng.random_range(10.0..20.0), rng.random_range(10.0..18.0)),
        _ => (rng.random_range(10.0..25.0), rng.random_range(12.0..22.0)),
    };
    let height: f32 = match row {
        0 => {
            let roll: f32 = rng.random_range(0.0..1.0);
            6.0 + 26.0 * roll.powi(2)
        }
        1 => {
            let roll: f32 = rng.random_range(0.0..1.0);
            8.0 + 40.0 * roll.powf(1.8)
        }
        _ => {
            let roll: f32 = rng.random_range(0.0..1.0);
            if roll < 0.04 {
                // A few skyscrapers in the back row.
                rng.random_range(55.0..80.0)
            } else {
                10.0 + 46.0 * roll.powf(1.8)
            }
        }
    };

    // Tall towers are mostly glass; low buildings are mostly masonry.
    let glass = height > 34.0 && rng.random_range(0.0..1.0) < 0.7;
    let style = if glass {
        4 + rng.random_range(0usize..3usize)
    } else {
        match rng.random_range(0usize..10usize) {
            0..=3 => 0, // light concrete
            4..=5 => 1, // dark concrete
            6..=7 => 2, // brick
            _ => 3,     // sandstone
        }
    };

    let footprint_radius = (width * width + depth * depth).sqrt() * 0.5;
    // Center far enough out that the circumscribed circle stays clear of the track.
    let distance = ROW_OFFSETS[row] + footprint_radius + CLEAR_MARGIN;
    let base = slot.at(distance);
    // Align local +X with the slot's forward direction.
    let rotation = Quat::from_rotation_y((-slot.forward.z).atan2(slot.forward.x));

    BuildingPlan {
        base,
        rotation,
        width,
        depth,
        height,
        style,
        footprint_radius,
    }
}

/// Shared StandardMaterial handles for every building style plus the roof cap.
struct BuildingMaterials {
    styles: [Handle<StandardMaterial>; STYLE_COUNT],
    roof: Handle<StandardMaterial>,
}

fn building_materials(materials: &mut Assets<StandardMaterial>) -> BuildingMaterials {
    // (hex color, roughness, metallic)
    let palette: [(&str, f32, f32); STYLE_COUNT] = [
        ("b8b3a8", 0.85, 0.0), // light concrete
        ("6f6e6b", 0.88, 0.0), // dark concrete
        ("9c5a44", 0.9, 0.0),  // brick
        ("c9a876", 0.85, 0.0), // sandstone
        ("4f7fa8", 0.15, 0.6), // glass blue
        ("3f8f8a", 0.12, 0.55), // glass teal
        ("2e3b4e", 0.10, 0.7), // glass dark
    ];
    let styles = palette.map(|(hex, roughness, metallic)| {
        materials.add(StandardMaterial {
            base_color: Srgba::hex(hex).unwrap().into(),
            perceptual_roughness: roughness,
            metallic,
            ..default()
        })
    });
    let roof = materials.add(StandardMaterial {
        base_color: Srgba::hex("3a3a3f").unwrap().into(),
        perceptual_roughness: 0.9,
        metallic: 0.0,
        ..default()
    });
    BuildingMaterials { styles, roof }
}

pub fn spawn_buildings_system(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    layout: Res<CityLayout>,
) {
    let plans = plan_buildings(&layout);
    let cube: Handle<Mesh> = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
    let handles = building_materials(&mut materials);
    let roof_cap_entities = if plans.len() * 2 <= 1600 { plans.len() } else { 0 };

    for (i, plan) in plans.iter().enumerate() {
        let body = Transform {
            translation: plan.base + Vec3::Y * (plan.height * 0.5),
            rotation: plan.rotation,
            scale: Vec3::new(plan.width, plan.height, plan.depth),
        };
        commands.spawn((
            Name::new(format!("building-{i}")),
            Building {
                footprint_radius: plan.footprint_radius,
                height: plan.height,
            },
            Mesh3d(cube.clone()),
            MeshMaterial3d(handles.styles[plan.style].clone()),
            body,
            RigidBody::Fixed,
            Collider::cuboid(plan.width * 0.5, plan.height * 0.5, plan.depth * 0.5),
            ColliderScale::Absolute(Vec3::ONE),
            CollisionGroups::new(STATIC_GROUP, Group::ALL),
        ));

        if i < roof_cap_entities {
            let cap_height = (plan.height * 0.015).clamp(0.5, 1.4);
            let cap = Transform {
                translation: plan.top() + Vec3::Y * (cap_height * 0.5),
                rotation: plan.rotation,
                scale: Vec3::new(plan.width + 0.6, cap_height, plan.depth + 0.6),
            };
            commands.spawn((
                Name::new(format!("building-roof-{i}")),
                Mesh3d(cube.clone()),
                MeshMaterial3d(handles.roof.clone()),
                cap,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Track;

    #[test]
    fn buildings_are_clear_and_non_overlapping() {
        let layout = CityLayout::from_track(&Track::new(), 10.);
        let plans = plan_buildings(&layout);
        println!("planned buildings: {}", plans.len());

        assert!(plans.len() > 200, "too few buildings: {}", plans.len());
        assert!(plans.len() <= MAX_BUILDINGS, "too many buildings: {}", plans.len());

        for (i, p) in plans.iter().enumerate() {
            let radius = (p.width * p.width + p.depth * p.depth).sqrt() * 0.5;
            assert!((radius - p.footprint_radius).abs() < 1e-4);
            assert!(
                layout.is_clear(p.base, p.footprint_radius, BUILDING_START),
                "building {i} is not clear of the track or ground"
            );
            assert!((p.height - p.height.clamp(6.0, 80.0)).abs() < 1e-4);
            assert!((6.0..=80.0).contains(&p.height));
            assert!(p.style < STYLE_COUNT);
            // Rotation keeps local +X aligned with a horizontal direction.
            let forward = p.rotation * Vec3::X;
            assert!(forward.y.abs() < 1e-4 && (forward.length() - 1.0).abs() < 1e-4);
            // Base height stays on the ground plane.
            assert!(p.base.y.abs() < 1e-4);
        }

        for i in 0..plans.len() {
            for j in (i + 1)..plans.len() {
                let (a, b) = (plans[i], plans[j]);
                let distance = a.base.xz().distance(b.base.xz());
                assert!(
                    distance >= a.footprint_radius + b.footprint_radius,
                    "buildings {i} and {j} overlap: distance {distance} < {}",
                    a.footprint_radius + b.footprint_radius
                );
            }
        }

        // Deterministic: running again yields the same list.
        let again = plan_buildings(&layout);
        assert_eq!(plans.len(), again.len());
        assert!(plans.iter().zip(again.iter()).all(|(a, b)| a == b));
    }
}
