use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::MouseMotion;
use bevy::prelude::*;
use bevy::transform::TransformSystems;
use bevy::window::{CursorGrabMode, CursorOptions};
use bevy_garage_car::Player;
use bevy_rapier3d::prelude::PhysicsSet;

pub fn grab_mouse(
    mut cursor: Query<&mut CursorOptions>,
    mouse: Res<ButtonInput<MouseButton>>,
    key: Res<ButtonInput<KeyCode>>,
) {
    let Ok(mut cursor) = cursor.single_mut() else {
        return;
    };

    if mouse.just_pressed(MouseButton::Left) {
        cursor.visible = false;
        cursor.grab_mode = CursorGrabMode::Locked;
    }

    if key.just_pressed(KeyCode::Escape) {
        cursor.visible = true;
        cursor.grab_mode = CursorGrabMode::None;
    }
}

pub struct CarCameraPlugin;

impl Plugin for CarCameraPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(CameraConfig::default())
            .add_systems(PostStartup, camera_start_system)
            .add_systems(Update, (grab_mouse, camera_switch_system))
            .add_systems(
                PostUpdate,
                camera_controller_system
                    // Read the interpolated car transform written back by Rapier,
                    // and write the camera transform before Bevy propagates global
                    // transforms, so both are in sync in the same frame.
                    .after(PhysicsSet::Writeback)
                    .before(TransformSystems::Propagate),
            );
    }
}

pub fn camera_start_system(mut cmd: Commands) {
    let sky_blue: Color = Srgba::hex("87CEEB").unwrap().into();
    cmd.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            #[cfg(not(any(target_arch = "wasm32", target_os = "ios", target_os = "android")))]
            far: 5000.,
            #[cfg(any(target_arch = "wasm32", target_os = "ios", target_os = "android"))]
            far: 50.,
            #[cfg(any(target_arch = "wasm32", target_os = "ios", target_os = "android"))]
            near: 0.1,
            #[cfg(not(any(target_arch = "wasm32", target_os = "ios", target_os = "android")))]
            near: 0.01,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        DistanceFog {
            color: sky_blue, // Color::rgba(0.1, 0.2, 0.4, 1.0),
            directional_light_color: Color::srgba(1.0, 0.95, 0.75, 1.),
            directional_light_exponent: 200.0,
            falloff: FogFalloff::from_visibility_colors(
                5000.,
                Color::srgb(0.35, 0.5, 0.66),
                Color::srgb(0.8, 0.844, 1.0),
            ),
        },
        CameraController::default(),
        // Make the game camera the default target for UI, so the HUD does not
        // depend on which camera happens to have the highest entity id.
        IsDefaultUiCamera,
    ));
}

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct CameraController {
    pub enabled: bool,
    pub sensitivity: f32,
    pub key_forward: KeyCode,
    pub key_back: KeyCode,
    pub key_left: KeyCode,
    pub key_right: KeyCode,
    pub key_up: KeyCode,
    pub key_down: KeyCode,
    pub key_run: KeyCode,
    pub walk_speed: f32,
    pub run_speed: f32,
    pub friction: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub velocity: Vec3,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            enabled: true,
            sensitivity: 0.5,
            key_forward: KeyCode::KeyW,
            key_back: KeyCode::KeyS,
            key_left: KeyCode::KeyA,
            key_right: KeyCode::KeyD,
            key_up: KeyCode::KeyE,
            key_down: KeyCode::KeyQ,
            key_run: KeyCode::ShiftLeft,
            walk_speed: 2.0,
            run_speed: 100.0,
            friction: 0.8,
            pitch: 0.0,
            yaw: 0.0,
            velocity: Vec3::ZERO,
        }
    }
}

#[derive(PartialEq, Debug, Clone, Copy)]
pub enum CameraFollowView {
    Windshield,
    FrontWheel,
    Driver,
    Near,
    Mid,
    Far,
    Chase,
}
fn follow_props_by_mode(mode: &CameraFollowView) -> (Vec3, Vec3) {
    let look_from = match mode {
        CameraFollowView::Windshield => Vec3::new(0., -0.85, 0.26),
        CameraFollowView::Driver => Vec3::new(0., 0.47, -0.402),
        CameraFollowView::Near => Vec3::new(0., 2., -5.),
        CameraFollowView::Mid => Vec3::new(0., 3., -10.),
        CameraFollowView::Far => Vec3::new(0., 5., -20.),
        CameraFollowView::FrontWheel => Vec3::new(-2.5, -0.2, 2.),
        CameraFollowView::Chase => Vec3::new(0., 7., -11.),
    };
    let look_at = match mode {
        CameraFollowView::Windshield => Vec3::new(0., 0., 0.), // TODO
        CameraFollowView::Driver => Vec3::new(0., 0.47, 0.),
        CameraFollowView::Near => Vec3::new(0., 1.5, 0.),
        CameraFollowView::Mid => Vec3::new(0., 2., 0.),
        CameraFollowView::Far => Vec3::new(0., 3., 0.),
        CameraFollowView::FrontWheel => Vec3::new(0., -0.2, 1.),
        CameraFollowView::Chase => Vec3::new(0., -0.5, 10.),
    };
    (look_from, look_at)
}

/// Optional component on the Player entity: scales the Chase offsets to the
/// target size (e.g. a small on-foot character). Missing means 1.0.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Component)]
pub struct CameraFollowScale(pub f32);

/// Time constant (s) of the Chase view's position and yaw smoothing.
const CHASE_SMOOTH_TIME: f32 = 0.2;

/// Exponentially smoothed position and yaw of the Chase view target.
#[derive(Default)]
pub struct ChaseFollow {
    target: Option<Entity>,
    pos: Vec3,
    yaw: f32,
}

impl ChaseFollow {
    /// Returns the smoothed position and yaw after `dt` seconds. The first call
    /// and any change of target entity snap to the given value.
    pub fn update(&mut self, target: Entity, pos: Vec3, yaw: f32, dt: f32) -> (Vec3, f32) {
        if self.target != Some(target) {
            *self = Self {
                target: Some(target),
                pos,
                yaw,
            };
            return (pos, yaw);
        }
        // alpha = 1 - e^(-dt/tau). For a fixed target, the result does not
        // depend on how the same total time is split into steps.
        let alpha = 1.0 - (-dt.max(0.0) / CHASE_SMOOTH_TIME).exp();
        self.pos = self.pos.lerp(pos, alpha);
        self.yaw = wrap_angle(self.yaw + wrap_angle(yaw - self.yaw) * alpha);
        (self.pos, self.yaw)
    }

    /// Call when leaving the Chase view, so the next entry snaps.
    fn reset(&mut self) {
        self.target = None;
    }
}

/// Wraps an angle to [-PI, PI).
fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// Horizontal heading of a rotation (yaw only). Pitch and roll are ignored.
fn heading_yaw(rot: Quat) -> f32 {
    let fwd = rot * Vec3::Z;
    fwd.x.atan2(fwd.z)
}

/// Chase camera transform. Follows the smoothed target position and yaw with a
/// yaw-only rotation, so the horizon stays level whatever the car's pitch/roll.
fn chase_transform(
    chase: &mut ChaseFollow,
    car: Entity,
    car_tf: &Transform,
    scale: f32,
    from: Vec3,
    at: Vec3,
    dt: f32,
) -> Transform {
    let (pos, yaw) = chase.update(car, car_tf.translation, heading_yaw(car_tf.rotation), dt);
    let rot = Quat::from_rotation_y(yaw);
    let mut tf = Transform::from_translation(pos + rot.mul_vec3(from * scale));
    tf.look_at(pos + rot.mul_vec3(at * scale), Vec3::Y);
    tf
}

#[derive(PartialEq, Debug)]
pub enum CameraMode {
    Follow(CameraFollowView, Vec3, Vec3),
    Free,
}

#[derive(Resource)]
pub struct CameraConfig {
    pub mode: CameraMode,
    pub prev: Transform,
}

impl CameraConfig {
    pub fn from_view(view: CameraFollowView) -> Self {
        let (from, at) = follow_props_by_mode(&view);
        Self {
            mode: CameraMode::Follow(view, from, at),
            prev: Transform::IDENTITY,
        }
    }
    pub fn next_view(&mut self) {
        let mode = match self.mode {
            CameraMode::Follow(ref view, _, _) => {
                let next_view: CameraFollowView = match view {
                    CameraFollowView::Windshield => CameraFollowView::Driver,
                    CameraFollowView::Driver => CameraFollowView::Near,
                    CameraFollowView::Near => CameraFollowView::Mid,
                    CameraFollowView::Mid => CameraFollowView::Far,
                    CameraFollowView::Far => CameraFollowView::FrontWheel,
                    CameraFollowView::FrontWheel => CameraFollowView::Chase,
                    CameraFollowView::Chase => CameraFollowView::Windshield,
                };

                let (from, at) = follow_props_by_mode(&next_view);
                CameraMode::Follow(next_view, from, at)
            }
            CameraMode::Free => CameraMode::Free,
        };
        self.mode = mode;
    }
    pub fn free(&mut self) {
        self.mode = CameraMode::Free;
    }
    fn follow_view(&mut self, view: CameraFollowView) {
        let (from, at) = follow_props_by_mode(&view);
        self.mode = CameraMode::Follow(view, from, at);
    }
    pub fn driver(&mut self) {
        self.follow_view(CameraFollowView::Driver);
    }
    pub fn near(&mut self) {
        self.follow_view(CameraFollowView::Near);
    }
    pub fn mid(&mut self) {
        self.follow_view(CameraFollowView::Mid);
    }
    pub fn far(&mut self) {
        self.follow_view(CameraFollowView::Far);
    }
    pub fn wheel(&mut self) {
        self.follow_view(CameraFollowView::FrontWheel);
    }
    pub fn chase(&mut self) {
        self.follow_view(CameraFollowView::Chase);
    }
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self::from_view(CameraFollowView::Near)
    }
}
pub fn camera_switch_system(mut config: ResMut<CameraConfig>, input: Res<ButtonInput<KeyCode>>) {
    if input.just_pressed(KeyCode::Digit1) {
        config.driver();
    }
    if input.just_pressed(KeyCode::Digit2) {
        config.near();
    }
    if input.just_pressed(KeyCode::Digit3) {
        config.mid();
    }
    if input.just_pressed(KeyCode::Digit4) {
        config.far();
    }
    if input.just_pressed(KeyCode::Digit5) {
        config.wheel();
    }
    if input.just_pressed(KeyCode::Digit6) {
        config.chase();
    }
    if input.just_pressed(KeyCode::Digit0) {
        config.free();
    }
}

// The ParamSet type cannot be factored into a type alias here: doing so triggers
// a higher-ranked lifetime error when Bevy converts the system in the plugin.
#[allow(clippy::type_complexity)]
pub fn camera_controller_system(
    time: Res<Time>,
    config: Res<CameraConfig>,
    mut mouse_events: MessageReader<MouseMotion>,
    key_input: Res<ButtonInput<KeyCode>>,
    mut pset: ParamSet<(
        Query<(&mut Transform, &mut CameraController), With<Camera>>,
        Query<(Entity, &Transform, Option<&CameraFollowScale>), With<Player>>,
        Query<&mut Transform, With<DirectionalLight>>,
    )>,
    cursor: Query<&CursorOptions>,
    mut chase: Local<ChaseFollow>,
) {
    if !matches!(
        config.mode,
        CameraMode::Follow(CameraFollowView::Chase, _, _)
    ) {
        // Leaving Chase clears its state, so re-entering snaps to the target.
        chase.reset();
    }
    let follow_option: Option<Transform> = match config.mode {
        CameraMode::Free => None,
        CameraMode::Follow(view, from, at) => {
            if let Ok((car, car_tf, scale)) = pset.p1().single() {
                if view == CameraFollowView::Chase {
                    let scale = scale.map_or(1.0, |s| s.0);
                    let dt = time.delta_secs();
                    Some(chase_transform(
                        &mut chase, car, car_tf, scale, from, at, dt,
                    ))
                } else {
                    let mut tf = *car_tf;
                    tf.translation += tf.rotation.mul_vec3(from);
                    // tf.rotate_local_y(std::f32::consts::PI);
                    tf.look_at(car_tf.translation + tf.rotation.mul_vec3(at), *tf.local_y());
                    // tf.look_at(car_tf.translation + tf.rotation.mul_vec3(at), Vec3::Y);
                    Some(tf)
                }
            } else {
                None
            }
        }
    };
    let tf: Transform = if let Some(tf) = follow_option {
        let mut p0 = pset.p0();
        let Ok((_, mut options)) = p0.single_mut() else {
            return;
        };
        let (yaw, pitch, _roll) = tf.rotation.to_euler(EulerRot::YXZ);
        options.pitch = pitch;
        options.yaw = yaw;
        tf
    } else {
        let Ok(cursor) = cursor.single() else {
            return;
        };
        if cursor.grab_mode == CursorGrabMode::None {
            return;
        }
        let dt = time.delta_secs();

        let mut mouse_delta = Vec2::ZERO;
        for mouse_event in mouse_events.read() {
            mouse_delta += mouse_event.delta;
        }

        let mut p0 = pset.p0();
        let Ok((tf, mut options)) = p0.single_mut() else {
            return;
        };

        let mut axis_input = Vec3::ZERO;
        if key_input.pressed(options.key_forward) {
            axis_input.z += 1.0;
        }
        if key_input.pressed(options.key_back) {
            axis_input.z -= 1.0;
        }
        if key_input.pressed(options.key_right) {
            axis_input.x += 1.0;
        }
        if key_input.pressed(options.key_left) {
            axis_input.x -= 1.0;
        }
        if key_input.pressed(options.key_up) {
            axis_input.y += 1.0;
        }
        if key_input.pressed(options.key_down) {
            axis_input.y -= 1.0;
        }

        if axis_input != Vec3::ZERO {
            let max_speed = if key_input.pressed(options.key_run) {
                options.run_speed
            } else {
                options.walk_speed
            };
            options.velocity = axis_input.normalize() * max_speed;
        } else {
            let friction = options.friction.clamp(0.0, 1.0);
            options.velocity *= 1.0 - friction;
            if options.velocity.length_squared() < 1e-6 {
                options.velocity = Vec3::ZERO;
            }
        }

        let mut tf = *tf;
        let forward = *tf.forward();
        let right = *tf.right();
        tf.translation += options.velocity.x * dt * right
            + options.velocity.y * dt * Vec3::Y
            + options.velocity.z * dt * forward;

        if mouse_delta != Vec2::ZERO {
            let (pitch, yaw) = (
                (options.pitch - mouse_delta.y * 0.5 * options.sensitivity * dt).clamp(
                    -0.99 * std::f32::consts::FRAC_PI_2,
                    0.99 * std::f32::consts::FRAC_PI_2,
                ),
                options.yaw - mouse_delta.x * options.sensitivity * dt,
            );
            tf.rotation = Quat::from_euler(EulerRot::ZYX, 0.0, yaw, pitch);
            options.pitch = pitch;
            options.yaw = yaw;
        }
        tf
    };
    let mut p0 = pset.p0();
    if let Ok((mut camera_tf, _)) = p0.single_mut() {
        camera_tf.translation = tf.translation;
        camera_tf.rotation = tf.rotation;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::world::World;

    fn entity() -> Entity {
        World::new().spawn_empty().id()
    }

    fn chase_props() -> (Vec3, Vec3) {
        follow_props_by_mode(&CameraFollowView::Chase)
    }

    #[test]
    fn chase_ignores_car_pitch_and_roll() {
        let car = entity();
        let pos = Vec3::new(3.0, 0.5, -7.0);
        let flat = Transform::from_translation(pos).with_rotation(Quat::from_rotation_y(0.7));
        let tilted = Transform::from_translation(pos).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            0.7,
            0.2,
            -0.3,
        ));
        let (from, at) = chase_props();
        let a = chase_transform(
            &mut ChaseFollow::default(),
            car,
            &flat,
            1.0,
            from,
            at,
            0.016,
        );
        let b = chase_transform(
            &mut ChaseFollow::default(),
            car,
            &tilted,
            1.0,
            from,
            at,
            0.016,
        );
        assert!(a.translation.distance(b.translation) < 1e-4);
        assert!(a.rotation.angle_between(b.rotation) < 1e-4);
        // Horizon stays level: the camera's right axis has no vertical part.
        assert!((b.rotation * Vec3::X).y.abs() < 1e-5);
    }

    /// Position after `total` seconds of `steps` equal updates toward a fixed target.
    fn settle_constant(steps: u32, total: f32) -> Vec3 {
        let car = entity();
        let target = Vec3::new(10.0, 0.0, -4.0);
        let mut f = ChaseFollow::default();
        f.update(car, Vec3::ZERO, 0.0, 0.0);
        let dt = total / steps as f32;
        let mut out = Vec3::ZERO;
        for _ in 0..steps {
            out = f.update(car, target, 0.0, dt).0;
        }
        out
    }

    /// Position after 1 s of `steps` updates toward a target moving at 10 m/s along x.
    fn settle_moving(steps: u32) -> Vec3 {
        let car = entity();
        let mut f = ChaseFollow::default();
        f.update(car, Vec3::ZERO, 0.0, 0.0);
        let dt = 1.0 / steps as f32;
        let mut out = Vec3::ZERO;
        for i in 1..=steps {
            let t = i as f32 * dt;
            out = f.update(car, Vec3::new(10.0 * t, 0.0, 0.0), 0.0, dt).0;
        }
        out
    }

    #[test]
    fn chase_smoothing_is_frame_rate_independent() {
        let target = Vec3::new(10.0, 0.0, -4.0);
        let total = 0.5;
        let expected = target * (1.0 - (-total / CHASE_SMOOTH_TIME).exp());
        for steps in [15, 30, 60, 144] {
            let got = settle_constant(steps, total);
            assert!(
                got.distance(expected) < 1e-4,
                "steps={steps} got={got} expected={expected}"
            );
        }
        // Moving target: different frame rates agree to within 5% of the lag (10 m/s * 0.2 s).
        let slow = settle_moving(60);
        let fast = settle_moving(240);
        assert!(slow.distance(fast) < 0.1, "slow={slow} fast={fast}");
    }

    #[test]
    fn chase_snaps_on_first_frame_and_target_change() {
        // Two entities from one World: separate Worlds hand out equal Entity ids.
        let mut world = World::new();
        let a = world.spawn_empty().id();
        let b = world.spawn_empty().id();
        let mut f = ChaseFollow::default();
        let start = Vec3::new(1.0, 0.5, 2.0);
        assert_eq!(f.update(a, start, 0.5, 0.016), (start, 0.5));
        let far = Vec3::new(100.0, 0.0, -50.0);
        let (pos, _) = f.update(a, far, 0.5, 0.016);
        assert!(pos.distance(far) > 1.0, "same target must glide, not snap");
        assert_eq!(f.update(b, far, -1.0, 0.016), (far, -1.0));
    }

    #[test]
    fn chase_yaw_turns_the_short_way_across_pi() {
        let car = entity();
        let mut f = ChaseFollow::default();
        f.update(car, Vec3::ZERO, 3.1, 0.0);
        let (_, yaw) = f.update(car, Vec3::ZERO, -3.1, 0.05);
        // 3.1 to -3.1 is a 0.08 rad turn through PI, not a 6.2 rad turn back.
        assert!(wrap_angle(yaw - 3.1) > 0.0, "yaw={yaw}");
        assert!(wrap_angle(yaw - 3.1).abs() < 0.05, "yaw={yaw}");
    }

    #[test]
    fn chase_view_is_in_cycle() {
        let mut config = CameraConfig::from_view(CameraFollowView::FrontWheel);
        config.next_view();
        assert!(matches!(
            config.mode,
            CameraMode::Follow(CameraFollowView::Chase, _, _)
        ));
        config.next_view();
        assert!(matches!(
            config.mode,
            CameraMode::Follow(CameraFollowView::Windshield, _, _)
        ));
    }
}
