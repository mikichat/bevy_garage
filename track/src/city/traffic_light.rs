// 트랙 옆 신호등을 배치하고 신호를 순환시키는 시스템

use super::{CityLayout, SIDEWALK_INNER};
use bevy::prelude::*;
use std::collections::HashMap;

/// Signal durations (seconds) of one green -> yellow -> red cycle.
pub const GREEN_SECS: f32 = 6.;
pub const YELLOW_SECS: f32 = 2.;
pub const RED_SECS: f32 = 6.;
pub const CYCLE_SECS: f32 = GREEN_SECS + YELLOW_SECS + RED_SECS;

/// One traffic light every 20th roadside slot (~200 m along the track).
const SLOT_STRIDE: usize = 20;
/// Keep lights away from the start line (it already has overhead lights).
const START_LINE_CLEARANCE: f32 = 60.;
/// Pole distance from the track centerline: on the sidewalk, close to the wall.
const POLE_OFFSET: f32 = SIDEWALK_INNER + 0.5;
/// Footprint check used to skip slots where the track folds over itself.
const FOLD_CHECK_RADIUS: f32 = 1.;
/// The pole stands at 9.5 m from its own centerline, so checking
/// `is_clear(p, 1., SIDEWALK_INNER)` (which needs 10 m) would reject every
/// slot. Relax the inner distance by the 1 m radius instead: the same
/// footprint must stay 9 m from every track segment, which still rejects
/// spots where another part of the track folds within reach of the pole.
const FOLD_CHECK_MIN_DISTANCE: f32 = SIDEWALK_INNER - 1.;

/// Model dimensions (meters), in the light's local frame:
/// +Y = up, +Z = towards the track (-outward), +X = along the track on the
/// left side and against it on the right side (see `TrafficLightSpot::along_sign`).
const POLE_HEIGHT: f32 = 5.;
const POLE_RADIUS: f32 = 0.1;
const ARM_THICKNESS: f32 = 0.12;
/// Arm length past the wall (pole is 2 m outside the wall line).
const ARM_LENGTH: f32 = 3.4;
const ARM_Y: f32 = POLE_HEIGHT - 0.12;
const HOUSING_DEPTH: f32 = 0.36;
const HOUSING_HEIGHT: f32 = 1.4;
const HOUSING_WIDTH: f32 = 0.42;
/// Housing hangs from the arm near its tip, over the inside of the wall.
const HOUSING_Z: f32 = ARM_LENGTH - 0.4;
const HOUSING_CENTER_Y: f32 = ARM_Y - ARM_THICKNESS / 2. - HOUSING_HEIGHT / 2.;
const LAMP_RADIUS: f32 = 0.13;
const LAMP_SPACING: f32 = 0.42;
/// How far the lamp centers protrude from the housing face.
const LAMP_FACE_INSET: f32 = 0.02;

/// Color of one of the three lamps of a traffic light.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LampColor {
    Red,
    Yellow,
    Green,
}

impl LampColor {
    /// Color of the small point light emitted while this lamp is on.
    fn light_color(self) -> Color {
        match self {
            LampColor::Red => Color::srgb(1., 0.08, 0.04),
            LampColor::Yellow => Color::srgb(1., 0.72, 0.05),
            LampColor::Green => Color::srgb(0.08, 1., 0.25),
        }
    }
}

/// Root component of a traffic light; `phase_offset` shifts its cycle.
#[derive(Component, Clone, Copy, Debug)]
pub struct TrafficLight {
    pub phase_offset: f32,
}

/// Component on each lamp sphere, identifying which color it is.
#[derive(Component, Clone, Copy, Debug)]
pub struct TrafficLamp {
    pub color: LampColor,
}

/// Marks the (shadowless) point light attached to a traffic light.
#[derive(Component)]
pub struct TrafficLightGlow;

/// The six shared lamp materials (on/off for each color).
#[derive(Resource, Clone, Debug)]
pub struct TrafficLampMaterials {
    pub red_on: Handle<StandardMaterial>,
    pub red_off: Handle<StandardMaterial>,
    pub yellow_on: Handle<StandardMaterial>,
    pub yellow_off: Handle<StandardMaterial>,
    pub green_on: Handle<StandardMaterial>,
    pub green_off: Handle<StandardMaterial>,
}

impl TrafficLampMaterials {
    /// Shared material handle for `color` lit or unlit.
    pub fn handle(&self, color: LampColor, on: bool) -> Handle<StandardMaterial> {
        match (color, on) {
            (LampColor::Red, true) => self.red_on.clone(),
            (LampColor::Red, false) => self.red_off.clone(),
            (LampColor::Yellow, true) => self.yellow_on.clone(),
            (LampColor::Yellow, false) => self.yellow_off.clone(),
            (LampColor::Green, true) => self.green_on.clone(),
            (LampColor::Green, false) => self.green_off.clone(),
        }
    }
}

/// A place along the track where a traffic light is spawned.
#[derive(Clone, Copy, Debug)]
pub struct TrafficLightSpot {
    /// Pole base on the sidewalk (y = 0).
    pub position: Vec3,
    /// Unit direction along the track at this spot.
    pub forward: Vec3,
    /// Unit horizontal direction from the track towards this spot's side.
    pub outward: Vec3,
    /// Distance along the track from its first point.
    pub meter: f32,
    /// +1 when local +X points along `forward`, -1 when it points against it
    /// (right-side lights are mirrored so local +Z still faces the track).
    pub along_sign: f32,
}

impl TrafficLightSpot {
    /// Yaw-only rotation with local +Y up and local +Z pointing at the track.
    /// Unlike a basis built from `(forward, Y, -outward)`, this is a proper
    /// rotation on both sides of the track.
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y((-self.outward.x).atan2(-self.outward.z))
    }

    /// Signed local X coordinate of the lamp face that looks at oncoming
    /// traffic. The lamps sit on the `-along_sign * X` side so their face
    /// always looks along `-forward` in world space.
    pub fn lamp_face_x(&self) -> f32 {
        -self.along_sign * (HOUSING_DEPTH / 2. + LAMP_FACE_INSET)
    }
}

/// Lamp color shown at cycle time `t` seconds: green 6 s, yellow 2 s, red 6 s.
pub fn phase_at(t: f32) -> LampColor {
    let t = t.rem_euclid(CYCLE_SECS);
    if t < GREEN_SECS {
        LampColor::Green
    } else if t < GREEN_SECS + YELLOW_SECS {
        LampColor::Yellow
    } else {
        LampColor::Red
    }
}

/// Deterministic phase offset (seconds) for a light `meter` meters along the
/// track. A golden-ratio step per ~200 m light spreads the phases evenly, so
/// neighbouring lights are not in sync.
pub fn traffic_light_phase_offset(meter: f32) -> f32 {
    const LIGHT_SPACING: f32 = 200.;
    (meter / LIGHT_SPACING * 0.618_034 * CYCLE_SECS).rem_euclid(CYCLE_SECS)
}

/// Picks every ~200 m light spot along the track, alternating sides, on the
/// sidewalk just outside the wall and clear of the start line and track folds.
pub fn plan_traffic_lights(layout: &CityLayout) -> Vec<TrafficLightSpot> {
    let lap_length: f32 = layout
        .centerline
        .windows(2)
        .map(|w| w[0].distance(w[1]))
        .sum();
    let slot_count = layout.left.len().max(layout.right.len());
    let mut spots = Vec::new();
    let mut ordinal = 0usize;
    for index in (0..slot_count).step_by(SLOT_STRIDE) {
        let (side, along_sign) = if ordinal % 2 == 0 {
            (&layout.left, 1.)
        } else {
            (&layout.right, -1.)
        };
        ordinal += 1;
        let Some(slot) = side.get(index) else {
            continue;
        };
        // The track is a closed loop, so meter 0 is also the end of the lap.
        let to_start = slot.meter.min((lap_length - slot.meter).max(0.));
        if to_start < START_LINE_CLEARANCE {
            continue;
        }
        let position = slot.at(POLE_OFFSET);
        if !layout.is_clear(position, FOLD_CHECK_RADIUS, FOLD_CHECK_MIN_DISTANCE) {
            continue;
        }
        spots.push(TrafficLightSpot {
            position,
            forward: slot.forward,
            outward: slot.outward,
            meter: slot.meter,
            along_sign,
        });
    }
    spots
}

fn lamp_material(color: LampColor, on: bool) -> StandardMaterial {
    let (base_color, emissive) = match (color, on) {
        (LampColor::Red, true) => (Color::srgb(1., 0.15, 0.1), LinearRgba::rgb(18., 0.8, 0.4)),
        (LampColor::Red, false) => (
            Color::srgb(0.09, 0.02, 0.02),
            LinearRgba::rgb(0., 0., 0.),
        ),
        (LampColor::Yellow, true) => (
            Color::srgb(1., 0.8, 0.1),
            LinearRgba::rgb(18., 12., 0.6),
        ),
        (LampColor::Yellow, false) => (
            Color::srgb(0.09, 0.07, 0.015),
            LinearRgba::rgb(0., 0., 0.),
        ),
        (LampColor::Green, true) => {
            (Color::srgb(0.15, 1., 0.35), LinearRgba::rgb(0.8, 16., 3.))
        }
        (LampColor::Green, false) => (
            Color::srgb(0.015, 0.08, 0.03),
            LinearRgba::rgb(0., 0., 0.),
        ),
    };
    StandardMaterial {
        base_color,
        emissive,
        perceptual_roughness: 0.35,
        ..default()
    }
}

/// Spawns the traffic lights along the track and the shared assets they use.
pub fn spawn_traffic_lights_system(
    mut commands: Commands,
    layout: Res<CityLayout>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let lamp_materials = TrafficLampMaterials {
        red_on: materials.add(lamp_material(LampColor::Red, true)),
        red_off: materials.add(lamp_material(LampColor::Red, false)),
        yellow_on: materials.add(lamp_material(LampColor::Yellow, true)),
        yellow_off: materials.add(lamp_material(LampColor::Yellow, false)),
        green_on: materials.add(lamp_material(LampColor::Green, true)),
        green_off: materials.add(lamp_material(LampColor::Green, false)),
    };
    commands.insert_resource(lamp_materials.clone());

    let pole_material = materials.add(StandardMaterial {
        base_color: Color::srgb_u8(0x3c, 0x40, 0x44),
        metallic: 0.4,
        perceptual_roughness: 0.55,
        ..default()
    });
    let housing_material = materials.add(StandardMaterial {
        base_color: Color::srgb_u8(0x12, 0x13, 0x15),
        metallic: 0.2,
        perceptual_roughness: 0.7,
        ..default()
    });

    let pole_mesh = meshes.add(Mesh::from(Cylinder::new(POLE_RADIUS, POLE_HEIGHT)));
    let arm_mesh = meshes.add(Mesh::from(Cuboid::new(
        ARM_THICKNESS,
        ARM_THICKNESS,
        ARM_LENGTH,
    )));
    let housing_mesh = meshes.add(Mesh::from(Cuboid::new(
        HOUSING_DEPTH,
        HOUSING_HEIGHT,
        HOUSING_WIDTH,
    )));
    let lamp_mesh = meshes.add(Mesh::from(Sphere::new(LAMP_RADIUS)));

    let spots = plan_traffic_lights(&layout);
    for spot in &spots {
        // Yaw-only rotation keeps the light upright on both sides: local +Z
        // points at the track (+X follows `along_sign * forward`), so the
        // lamp face sits on the opposite X side and looks at oncoming traffic.
        let rotation = spot.rotation();
        let lamp_face_x = spot.lamp_face_x();
        let glow_x = lamp_face_x - spot.along_sign * 0.3;
        let phase_offset = traffic_light_phase_offset(spot.meter);
        commands
            .spawn((
                TrafficLight { phase_offset },
                Transform::from_translation(spot.position).with_rotation(rotation),
                Visibility::Inherited,
            ))
            .with_children(|parent| {
                parent.spawn((
                    Mesh3d(pole_mesh.clone()),
                    MeshMaterial3d(pole_material.clone()),
                    Transform::from_xyz(0., POLE_HEIGHT / 2., 0.),
                ));
                parent.spawn((
                    Mesh3d(arm_mesh.clone()),
                    MeshMaterial3d(pole_material.clone()),
                    Transform::from_xyz(0., ARM_Y, ARM_LENGTH / 2.),
                ));
                parent.spawn((
                    Mesh3d(housing_mesh.clone()),
                    MeshMaterial3d(housing_material.clone()),
                    Transform::from_xyz(0., HOUSING_CENTER_Y, HOUSING_Z),
                ));
                for (color, y) in [
                    (LampColor::Red, HOUSING_CENTER_Y + LAMP_SPACING),
                    (LampColor::Yellow, HOUSING_CENTER_Y),
                    (LampColor::Green, HOUSING_CENTER_Y - LAMP_SPACING),
                ] {
                    parent.spawn((
                        TrafficLamp { color },
                        Mesh3d(lamp_mesh.clone()),
                        MeshMaterial3d(lamp_materials.handle(color, false)),
                        Transform::from_xyz(lamp_face_x, y, HOUSING_Z),
                    ));
                }
                parent.spawn((
                    TrafficLightGlow,
                    PointLight {
                        color: LampColor::Green.light_color(),
                        intensity: 1200.,
                        range: 8.,
                        shadow_maps_enabled: false,
                        ..default()
                    },
                    Transform::from_xyz(glow_x, HOUSING_CENTER_Y, HOUSING_Z),
                ));
            });
    }
}

/// Advances each light's phase and swaps lamp materials only when the active
/// color of that light actually changes.
pub fn traffic_light_cycle_system(
    time: Res<Time>,
    materials: Res<TrafficLampMaterials>,
    lights: Query<(Entity, &TrafficLight, &Children)>,
    mut lamps: Query<(&TrafficLamp, &mut MeshMaterial3d<StandardMaterial>)>,
    mut glows: Query<&mut PointLight, With<TrafficLightGlow>>,
    mut active: Local<HashMap<Entity, LampColor>>,
) {
    let now = time.elapsed_secs();
    for (entity, light, children) in &lights {
        let desired = phase_at(now + light.phase_offset);
        if active.get(&entity) == Some(&desired) {
            continue;
        }
        active.insert(entity, desired);
        for child in children.iter() {
            if let Ok((lamp, mut material)) = lamps.get_mut(child) {
                let handle = materials.handle(lamp.color, lamp.color == desired);
                if material.0 != handle {
                    material.0 = handle;
                }
            } else if let Ok(mut glow) = glows.get_mut(child) {
                let color = desired.light_color();
                if glow.color != color {
                    glow.color = color;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Track;

    #[test]
    fn phase_at_covers_all_phases_and_wraps() {
        assert_eq!(phase_at(0.), LampColor::Green);
        assert_eq!(phase_at(GREEN_SECS - 0.01), LampColor::Green);
        assert_eq!(phase_at(GREEN_SECS), LampColor::Yellow);
        assert_eq!(phase_at(GREEN_SECS + YELLOW_SECS - 0.01), LampColor::Yellow);
        assert_eq!(phase_at(GREEN_SECS + YELLOW_SECS), LampColor::Red);
        assert_eq!(phase_at(CYCLE_SECS - 0.01), LampColor::Red);
        // Wraparound: the cycle repeats every CYCLE_SECS.
        assert_eq!(phase_at(CYCLE_SECS), LampColor::Green);
        assert_eq!(phase_at(CYCLE_SECS + GREEN_SECS), LampColor::Yellow);
        assert_eq!(
            phase_at(2. * CYCLE_SECS + GREEN_SECS + YELLOW_SECS),
            LampColor::Red
        );
        assert_eq!(phase_at(3. * CYCLE_SECS + 1.), phase_at(1.));
        // Negative times wrap the same way.
        assert_eq!(phase_at(-1.), LampColor::Red);
    }

    #[test]
    fn placement_has_enough_clear_lights() {
        let layout = CityLayout::from_track(&Track::new(), 10.);
        let spots = plan_traffic_lights(&layout);
        println!("traffic lights: {}", spots.len());
        assert!(
            (10..=40).contains(&spots.len()),
            "expected 10..=40 traffic lights, got {}",
            spots.len()
        );
        let lap_length: f32 = layout
            .centerline
            .windows(2)
            .map(|w| w[0].distance(w[1]))
            .sum();
        for spot in &spots {
            assert!(
                layout.is_clear(spot.position, FOLD_CHECK_RADIUS, FOLD_CHECK_MIN_DISTANCE),
                "spot at meter {} is not clear",
                spot.meter
            );
            let to_start = spot.meter.min(lap_length - spot.meter);
            assert!(
                to_start >= START_LINE_CLEARANCE,
                "spot at meter {} is within {} m of the start line",
                spot.meter,
                START_LINE_CLEARANCE
            );
            let distance = layout.distance_to_track(spot.position);
            assert!(
                (SIDEWALK_INNER..=super::super::SIDEWALK_OUTER).contains(&distance),
                "spot at meter {} is {distance} m from the centerline",
                spot.meter
            );
            assert!(spot.position.y.abs() < 1e-4);
        }
        let offsets: Vec<f32> = spots
            .iter()
            .map(|s| traffic_light_phase_offset(s.meter))
            .collect();
        assert!(offsets.iter().all(|o| (0. ..CYCLE_SECS).contains(o)));
        assert!((offsets[0] - offsets[1]).abs() > 0.5, "phase offsets repeat");
    }

    #[test]
    fn rotations_are_proper_on_both_sides_and_lamps_face_oncoming_traffic() {
        let layout = CityLayout::from_track(&Track::new(), 10.);
        let spots = plan_traffic_lights(&layout);
        let mut left_count = 0;
        let mut right_count = 0;
        for spot in &spots {
            let rotation = spot.rotation();
            assert!(
                rotation.is_normalized(),
                "rotation at meter {} is not normalized: {rotation:?}",
                spot.meter
            );
            // Local +Z points at the track (the arm reaches over the wall).
            let toward_track = rotation * Vec3::Z;
            assert!(
                (toward_track - (-spot.outward)).length() < 1e-4,
                "meter {}: local +Z is {toward_track:?}, expected {:?}",
                spot.meter,
                -spot.outward
            );
            // Yaw-only rotation keeps local +Y pointing up.
            assert!(
                (rotation * Vec3::Y - Vec3::Y).length() < 1e-4,
                "meter {}: light is not upright",
                spot.meter
            );
            // Local +X follows along_sign * forward.
            let local_x = rotation * Vec3::X;
            assert!(
                (local_x - spot.forward * spot.along_sign).length() < 1e-4,
                "meter {}: local +X is {local_x:?}",
                spot.meter
            );
            // The lamp face (on the side given by lamp_face_x) looks at -forward,
            // i.e. at the drivers approaching the light.
            let face_dir = Vec3::new(spot.lamp_face_x().signum(), 0., 0.);
            let facing_world = rotation * face_dir;
            assert!(
                (facing_world - (-spot.forward)).length() < 1e-4,
                "meter {}: lamp face points {facing_world:?}, expected {:?}",
                spot.meter,
                -spot.forward
            );
            if spot.along_sign > 0. {
                left_count += 1;
            } else {
                right_count += 1;
            }
        }
        assert!(left_count > 0 && right_count > 0, "expected lights on both sides");
    }
}
