use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::transform::TransformSystems;
use bevy::window::{CursorGrabMode, CursorOptions, WindowFocused};
use bevy_garage_car::Player;
use bevy_rapier3d::prelude::PhysicsSet;

/// State saved while the right mouse button is held for a look drag.
#[derive(Resource, Default)]
pub struct RightDrag {
    active: bool,
    saved_visible: bool,
    saved_grab_mode: CursorGrabMode,
}

impl RightDrag {
    fn begin(&mut self, cursor: &mut CursorOptions) {
        self.saved_visible = cursor.visible;
        self.saved_grab_mode = cursor.grab_mode;
        self.active = true;
        cursor.visible = false;
        cursor.grab_mode = CursorGrabMode::Locked;
    }

    fn end(&mut self, cursor: &mut CursorOptions) {
        if self.active {
            cursor.visible = self.saved_visible;
            cursor.grab_mode = self.saved_grab_mode;
            self.active = false;
        }
    }

    fn cancel(&mut self) {
        self.active = false;
    }
}

pub fn grab_mouse(
    mut cursor: Query<&mut CursorOptions>,
    mouse: Res<ButtonInput<MouseButton>>,
    key: Res<ButtonInput<KeyCode>>,
    mut focus_events: MessageReader<WindowFocused>,
    mut drag: ResMut<RightDrag>,
) {
    let Ok(mut cursor) = cursor.single_mut() else {
        return;
    };

    let mut focus_lost = false;
    for event in focus_events.read() {
        if !event.focused {
            focus_lost = true;
        }
    }
    if focus_lost && drag.active {
        drag.end(&mut cursor);
    }

    if mouse.just_pressed(MouseButton::Right) && !drag.active {
        drag.begin(&mut cursor);
    }

    if mouse.just_pressed(MouseButton::Left) {
        cursor.visible = false;
        cursor.grab_mode = CursorGrabMode::Locked;
        if drag.active {
            drag.saved_visible = false;
            drag.saved_grab_mode = CursorGrabMode::Locked;
        }
    }

    if key.just_pressed(KeyCode::Escape) {
        cursor.visible = true;
        cursor.grab_mode = CursorGrabMode::None;
        drag.cancel();
    }

    if mouse.just_released(MouseButton::Right) && drag.active {
        drag.end(&mut cursor);
    }
}

pub struct CarCameraPlugin;

impl Plugin for CarCameraPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<WindowFocused>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraLook>()
            .init_resource::<RightDrag>()
            .insert_resource(CameraConfig::default())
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
        // 세단 차체 원점 기준: 운전석은 왼쪽(+X), 유리 바로 뒤에 둔다.
        CameraFollowView::Windshield => Vec3::new(0., 0.72, 0.30),
        // 앉은 운전자의 눈 바로 앞.
        CameraFollowView::Driver => Vec3::new(0.37, 0.845, -0.25),
        CameraFollowView::Near => Vec3::new(0., 2., -5.),
        CameraFollowView::Mid => Vec3::new(0., 3., -10.),
        CameraFollowView::Far => Vec3::new(0., 5., -20.),
        CameraFollowView::FrontWheel => Vec3::new(-2.1, -0.1, 2.35),
        CameraFollowView::Chase => Vec3::new(0., 7., -11.),
    };
    let look_at = match mode {
        CameraFollowView::Windshield => Vec3::new(0., 0.55, 2.30),
        CameraFollowView::Driver => Vec3::new(0.37, 0.65, 1.00),
        CameraFollowView::Near => Vec3::new(0., 1.5, 0.),
        CameraFollowView::Mid => Vec3::new(0., 2., 0.),
        CameraFollowView::Far => Vec3::new(0., 3., 0.),
        CameraFollowView::FrontWheel => Vec3::new(-0.8, -0.12, 1.49),
        CameraFollowView::Chase => Vec3::new(0., -0.5, 10.),
    };
    (look_from, look_at)
}

/// Optional component on the Player entity: scales the Chase offsets to the
/// target size (e.g. a small on-foot character). Missing means 1.0.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Component)]
pub struct CameraFollowScale(pub f32);

/// Mouse-look offsets and zoom multiplier. Defaults leave every view unchanged.
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct CameraLook {
    /// Yaw offset in radians; positive looks right.
    pub yaw: f32,
    /// Pitch offset in radians; positive looks up.
    pub pitch: f32,
    /// Zoom multiplier (smaller is closer/narrower); 1.0 is the default view.
    pub zoom: f32,
}

impl Default for CameraLook {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
        }
    }
}

impl CameraLook {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Radians of look rotation per pixel of mouse motion.
const LOOK_SENSITIVITY: f32 = 0.0025;
const FIRST_PERSON_PITCH_LIMIT: f32 = 80.0 * std::f32::consts::PI / 180.0;
const THIRD_PERSON_MIN_ELEVATION: f32 = 2.0 * std::f32::consts::PI / 180.0;
const THIRD_PERSON_MAX_ELEVATION: f32 = 80.0 * std::f32::consts::PI / 180.0;
const MIN_ZOOM: f32 = 0.3;
const MAX_ZOOM: f32 = 3.0;
/// Exponential zoom change per wheel line.
const ZOOM_STEP: f32 = 0.2;
/// Matches Bevy's default MouseScrollPixelsPerLine.
const SCROLL_PIXELS_PER_LINE: f32 = 100.0;
const DEFAULT_FOV: f32 = std::f32::consts::FRAC_PI_4;
const MIN_FOV: f32 = 15.0 * std::f32::consts::PI / 180.0;
const MAX_FOV: f32 = 120.0 * std::f32::consts::PI / 180.0;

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

fn camera_elevation(v: Vec3) -> f32 {
    v.y.atan2(Vec2::new(v.x, v.z).length())
}

/// Pitch limits for an orbit rig, keeping the camera between 2 and 80 degrees
/// of elevation. A default outside that range (FrontWheel) is kept instead of
/// being snapped into the range.
fn orbit_pitch_bounds(from: Vec3) -> (f32, f32) {
    let base = camera_elevation(from);
    let min_elevation = THIRD_PERSON_MIN_ELEVATION.min(base);
    let max_elevation = THIRD_PERSON_MAX_ELEVATION.max(base);
    (
        (base - max_elevation).max(-FIRST_PERSON_PITCH_LIMIT),
        (base - min_elevation).min(FIRST_PERSON_PITCH_LIMIT),
    )
}

fn orbit_rotation(from: Vec3, at: Vec3, look: &CameraLook) -> Quat {
    let (min_pitch, max_pitch) = orbit_pitch_bounds(from);
    let pitch = look.pitch.clamp(min_pitch, max_pitch);
    // Standard rigs look along +Z and FrontWheel back along -Z; keep mouse-up
    // pointing the gaze up for both.
    let pitch_sign = if at.z >= from.z { -1.0 } else { 1.0 };
    Quat::from_rotation_y(-look.yaw) * Quat::from_rotation_x(pitch_sign * pitch)
}

fn orbit_offsets(from: Vec3, at: Vec3, scale: f32, look: &CameraLook) -> (Vec3, Vec3) {
    let rot = orbit_rotation(from, at, look);
    let offset_scale = scale * look.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    (
        rot.mul_vec3(from * offset_scale),
        rot.mul_vec3(at * offset_scale),
    )
}

/// Free look pitch clamp. It never snaps a pose that already started outside
/// the limit: it can move back toward the range but not further past it.
fn clamp_free_pitch(start: f32, pitch: f32) -> f32 {
    let limit = FIRST_PERSON_PITCH_LIMIT;
    let min_pitch = (-limit).min(start);
    let max_pitch = limit.max(start);
    pitch.clamp(min_pitch, max_pitch)
}

fn view_look_rotation(look: &CameraLook) -> Quat {
    let pitch = look
        .pitch
        .clamp(-FIRST_PERSON_PITCH_LIMIT, FIRST_PERSON_PITCH_LIMIT);
    Quat::from_rotation_y(-look.yaw) * Quat::from_rotation_x(pitch)
}

fn zoom_by_scroll(zoom: f32, lines: f32) -> f32 {
    (zoom * (-lines * ZOOM_STEP).exp()).clamp(MIN_ZOOM, MAX_ZOOM)
}

fn fov_for_zoom(zoom: f32) -> f32 {
    (DEFAULT_FOV * zoom.clamp(MIN_ZOOM, MAX_ZOOM)).clamp(MIN_FOV, MAX_FOV)
}

fn set_fov(projection: &mut Projection, fov: f32) {
    if let Projection::Perspective(perspective) = projection {
        perspective.fov = fov;
    }
}

/// Third-person follow with both offsets rotated and zoomed together.
fn orbit_follow_transform(
    car_tf: &Transform,
    from: Vec3,
    at: Vec3,
    look: &CameraLook,
) -> Transform {
    let (from, at) = orbit_offsets(from, at, 1.0, look);
    let mut tf = *car_tf;
    tf.translation += tf.rotation.mul_vec3(from);
    tf.look_at(car_tf.translation + tf.rotation.mul_vec3(at), *tf.local_y());
    tf
}

/// First-person view: the camera stays at the same position and only turns.
fn first_person_transform(
    car_tf: &Transform,
    from: Vec3,
    at: Vec3,
    look: &CameraLook,
) -> Transform {
    let mut tf = *car_tf;
    tf.translation += tf.rotation.mul_vec3(from);
    tf.look_at(car_tf.translation + tf.rotation.mul_vec3(at), *tf.local_y());
    tf.rotation *= view_look_rotation(look);
    tf
}

/// Chase camera transform. Follows the smoothed target position and yaw with a
/// yaw-only rotation, so the horizon stays level whatever the car's pitch/roll.
/// Mouse rotation and zoom are applied immediately on top of that rig.
#[allow(clippy::too_many_arguments)]
fn chase_transform(
    chase: &mut ChaseFollow,
    car: Entity,
    car_tf: &Transform,
    scale: f32,
    from: Vec3,
    at: Vec3,
    dt: f32,
    look: &CameraLook,
) -> Transform {
    let (pos, yaw) = chase.update(car, car_tf.translation, heading_yaw(car_tf.rotation), dt);
    let rig = Quat::from_rotation_y(yaw) * orbit_rotation(from, at, look);
    let offset_scale = scale * look.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    let mut tf = Transform::from_translation(pos + rig.mul_vec3(from * offset_scale));
    tf.look_at(pos + rig.mul_vec3(at * offset_scale), Vec3::Y);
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
pub fn camera_switch_system(
    mut config: ResMut<CameraConfig>,
    mut look: ResMut<CameraLook>,
    input: Res<ButtonInput<KeyCode>>,
) {
    let mut selected = false;
    if input.just_pressed(KeyCode::Digit1) {
        config.driver();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit2) {
        config.near();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit3) {
        config.mid();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit4) {
        config.far();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit5) {
        config.wheel();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit6) {
        config.chase();
        selected = true;
    }
    if input.just_pressed(KeyCode::Digit0) {
        config.free();
        selected = true;
    }
    if selected {
        look.reset();
    }
}

// The ParamSet type cannot be factored into a type alias here: doing so triggers
// a higher-ranked lifetime error when Bevy converts the system in the plugin.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn camera_controller_system(
    time: Res<Time>,
    config: Res<CameraConfig>,
    mut look: ResMut<CameraLook>,
    drag: Res<RightDrag>,
    mut mouse_events: MessageReader<MouseMotion>,
    mut wheel_events: MessageReader<MouseWheel>,
    key_input: Res<ButtonInput<KeyCode>>,
    mut pset: ParamSet<(
        Query<(&mut Transform, &mut CameraController, &mut Projection), With<Camera>>,
        Query<(Entity, &Transform, Option<&CameraFollowScale>), With<Player>>,
        Query<&mut Transform, With<DirectionalLight>>,
    )>,
    cursor: Query<&CursorOptions>,
    mut chase: Local<ChaseFollow>,
) {
    let mut mouse_delta = Vec2::ZERO;
    for mouse_event in mouse_events.read() {
        mouse_delta += mouse_event.delta;
    }
    let mut scroll_lines = 0.0;
    for wheel_event in wheel_events.read() {
        scroll_lines += match wheel_event.unit {
            MouseScrollUnit::Line => wheel_event.y,
            MouseScrollUnit::Pixel => wheel_event.y / SCROLL_PIXELS_PER_LINE,
        };
    }

    let player = pset
        .p1()
        .single()
        .map(|(entity, tf, scale)| (entity, *tf, scale.map_or(1.0, |s| s.0)))
        .ok();
    let follow = match &config.mode {
        CameraMode::Follow(view, from, at) if player.is_some() => Some((*view, *from, *at)),
        _ => None,
    };
    let cursor_grab = cursor.single().ok().map(|cursor| cursor.grab_mode);

    if !matches!(follow, Some((CameraFollowView::Chase, _, _))) {
        // Leaving Chase clears its state, so re-entering snaps to the target.
        chase.reset();
    }

    let looking = if follow.is_some() {
        drag.active
    } else {
        drag.active || cursor_grab.is_some_and(|mode| mode != CursorGrabMode::None)
    };
    // Free looks rotate the camera directly instead of accumulating in CameraLook.
    if let Some((view, from, _)) = follow {
        if looking && mouse_delta != Vec2::ZERO {
            look.yaw += mouse_delta.x * LOOK_SENSITIVITY;
            look.pitch -= mouse_delta.y * LOOK_SENSITIVITY;
            let (min_pitch, max_pitch) = match view {
                CameraFollowView::Driver | CameraFollowView::Windshield => {
                    (-FIRST_PERSON_PITCH_LIMIT, FIRST_PERSON_PITCH_LIMIT)
                }
                _ => orbit_pitch_bounds(from),
            };
            look.pitch = look.pitch.clamp(min_pitch, max_pitch);
        }
    }
    if scroll_lines != 0.0 {
        look.zoom = zoom_by_scroll(look.zoom, scroll_lines);
    }

    if let (Some((view, from, at)), Some((car, car_tf, scale))) = (follow, player) {
        let (tf, fov) = match view {
            CameraFollowView::Chase => (
                chase_transform(
                    &mut chase,
                    car,
                    &car_tf,
                    scale,
                    from,
                    at,
                    time.delta_secs(),
                    &look,
                ),
                DEFAULT_FOV,
            ),
            CameraFollowView::Driver | CameraFollowView::Windshield => (
                first_person_transform(&car_tf, from, at, &look),
                fov_for_zoom(look.zoom),
            ),
            _ => (
                orbit_follow_transform(&car_tf, from, at, &look),
                DEFAULT_FOV,
            ),
        };
        let mut p0 = pset.p0();
        let Ok((mut camera_tf, mut options, mut projection)) = p0.single_mut() else {
            return;
        };
        camera_tf.translation = tf.translation;
        camera_tf.rotation = tf.rotation;
        let (yaw, pitch, _roll) = tf.rotation.to_euler(EulerRot::YXZ);
        options.pitch = pitch;
        options.yaw = yaw;
        set_fov(&mut projection, fov);
        return;
    }

    let active = drag.active || cursor_grab.is_some_and(|mode| mode != CursorGrabMode::None);
    let mut p0 = pset.p0();
    let Ok((mut camera_tf, mut options, mut projection)) = p0.single_mut() else {
        return;
    };
    let mut tf = *camera_tf;

    if active {
        let dt = time.delta_secs();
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

        let forward = *tf.forward();
        let right = *tf.right();
        tf.translation += options.velocity.x * dt * right
            + options.velocity.y * dt * Vec3::Y
            + options.velocity.z * dt * forward;
    }

    // Only touch rotation when looking; idle frames keep the current pose.
    if looking && mouse_delta != Vec2::ZERO {
        let (yaw, pitch, _roll) = tf.rotation.to_euler(EulerRot::YXZ);
        let yaw = yaw - mouse_delta.x * LOOK_SENSITIVITY;
        let pitch = clamp_free_pitch(pitch, pitch - mouse_delta.y * LOOK_SENSITIVITY);
        tf.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    }
    camera_tf.translation = tf.translation;
    camera_tf.rotation = tf.rotation;
    let (yaw, pitch, _roll) = tf.rotation.to_euler(EulerRot::YXZ);
    options.pitch = pitch;
    options.yaw = yaw;
    // Wheel zoom changes FOV here even without a grabbed cursor.
    set_fov(&mut projection, fov_for_zoom(look.zoom));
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
        let look = CameraLook::default();
        let a = chase_transform(
            &mut ChaseFollow::default(),
            car,
            &flat,
            1.0,
            from,
            at,
            0.016,
            &look,
        );
        let b = chase_transform(
            &mut ChaseFollow::default(),
            car,
            &tilted,
            1.0,
            from,
            at,
            0.016,
            &look,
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

    use std::time::Duration;

    fn assert_close(a: f32, b: f32, eps: f32, msg: &str) {
        assert!((a - b).abs() <= eps, "{msg}: {a} vs {b}");
    }

    fn follow_transform(
        view: CameraFollowView,
        car_tf: &Transform,
        look: &CameraLook,
    ) -> Transform {
        let (from, at) = follow_props_by_mode(&view);
        match view {
            CameraFollowView::Chase => chase_transform(
                &mut ChaseFollow::default(),
                entity(),
                car_tf,
                1.0,
                from,
                at,
                0.016,
                look,
            ),
            CameraFollowView::Driver | CameraFollowView::Windshield => {
                first_person_transform(car_tf, from, at, look)
            }
            _ => orbit_follow_transform(car_tf, from, at, look),
        }
    }

    /// The pre-mouse-look follow formulas, kept as the no-input reference.
    fn old_follow_transform(view: CameraFollowView, car_tf: &Transform) -> Transform {
        let (from, at) = follow_props_by_mode(&view);
        if view == CameraFollowView::Chase {
            let mut chase = ChaseFollow::default();
            let (pos, yaw) = chase.update(
                entity(),
                car_tf.translation,
                heading_yaw(car_tf.rotation),
                0.016,
            );
            let rot = Quat::from_rotation_y(yaw);
            let mut tf = Transform::from_translation(pos + rot.mul_vec3(from));
            tf.look_at(pos + rot.mul_vec3(at), Vec3::Y);
            tf
        } else {
            let mut tf = *car_tf;
            tf.translation += tf.rotation.mul_vec3(from);
            tf.look_at(car_tf.translation + tf.rotation.mul_vec3(at), *tf.local_y());
            tf
        }
    }

    #[test]
    fn no_input_matches_existing_for_every_view() {
        let car_tf = Transform::from_xyz(3.0, 1.0, -7.0).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            0.7,
            0.2,
            -0.3,
        ));
        let look = CameraLook::default();
        for view in [
            CameraFollowView::Windshield,
            CameraFollowView::FrontWheel,
            CameraFollowView::Driver,
            CameraFollowView::Near,
            CameraFollowView::Mid,
            CameraFollowView::Far,
            CameraFollowView::Chase,
        ] {
            let old = old_follow_transform(view, &car_tf);
            let new = follow_transform(view, &car_tf, &look);
            assert_eq!(new, old, "no-input transform changed for {view:?}");
        }
        assert_eq!(fov_for_zoom(1.0), DEFAULT_FOV);
    }

    #[test]
    fn mouse_look_turns_right_and_up() {
        let car_tf = Transform::IDENTITY;
        let look_right = CameraLook {
            yaw: 0.25,
            ..CameraLook::default()
        };
        let look_up = CameraLook {
            pitch: 0.15,
            ..CameraLook::default()
        };
        for view in [
            CameraFollowView::Near,
            CameraFollowView::Mid,
            CameraFollowView::Far,
            CameraFollowView::Chase,
        ] {
            let base = follow_transform(view, &car_tf, &CameraLook::default());
            let right = follow_transform(view, &car_tf, &look_right);
            let up = follow_transform(view, &car_tf, &look_up);
            let base_right = base.rotation * Vec3::X;
            let base_forward = base.rotation * Vec3::NEG_Z;
            let right_forward = right.rotation * Vec3::NEG_Z;
            let up_forward = up.rotation * Vec3::NEG_Z;
            assert!(
                right_forward.dot(base_right) > 0.05,
                "{view:?} should look right: {right_forward} vs {base_right}"
            );
            assert!(
                up_forward.y > base_forward.y + 0.02,
                "{view:?} should look up: {up_forward} vs {base_forward}"
            );
        }

        let (from, at) = follow_props_by_mode(&CameraFollowView::FrontWheel);
        let base = orbit_follow_transform(&car_tf, from, at, &CameraLook::default());
        let right = orbit_follow_transform(&car_tf, from, at, &look_right);
        assert!((right.rotation * Vec3::NEG_Z).dot(base.rotation * Vec3::X) > 0.05);
        // FrontWheel already sits below the elevation range, so mouse-up keeps
        // its default pose instead of pushing the camera further under ground.
        let up = orbit_follow_transform(&car_tf, from, at, &look_up);
        assert_eq!(up, base);

        for view in [CameraFollowView::Driver, CameraFollowView::Windshield] {
            let (from, at) = follow_props_by_mode(&view);
            let base = first_person_transform(&car_tf, from, at, &CameraLook::default());
            let right = first_person_transform(&car_tf, from, at, &look_right);
            let up = first_person_transform(&car_tf, from, at, &look_up);
            let base_right = base.rotation * Vec3::X;
            assert!(
                (right.rotation * Vec3::NEG_Z).dot(base_right) > 0.05,
                "{view:?} should look right"
            );
            assert!(
                (up.rotation * Vec3::NEG_Z).y > (base.rotation * Vec3::NEG_Z).y + 0.02,
                "{view:?} should look up"
            );
            assert_eq!(right.translation, base.translation);
            assert_eq!(up.translation, base.translation);
        }

        let free_base = Quat::IDENTITY;
        let base = free_base * view_look_rotation(&CameraLook::default());
        let right = free_base * view_look_rotation(&look_right);
        let up = free_base * view_look_rotation(&look_up);
        assert!((right * Vec3::NEG_Z).dot(base * Vec3::X) > 0.05);
        assert!((up * Vec3::NEG_Z).y > (base * Vec3::NEG_Z).y + 0.02);
    }

    #[test]
    fn third_person_pitch_stays_above_ground_and_upright() {
        let car_tf = Transform::IDENTITY;
        let look_up = CameraLook {
            pitch: 10.0,
            ..CameraLook::default()
        };
        let look_down = CameraLook {
            pitch: -10.0,
            ..CameraLook::default()
        };
        for view in [
            CameraFollowView::Near,
            CameraFollowView::Mid,
            CameraFollowView::Far,
            CameraFollowView::Chase,
        ] {
            let (from, _) = follow_props_by_mode(&view);
            let base_elevation = camera_elevation(from);
            let up = follow_transform(view, &car_tf, &look_up);
            let down = follow_transform(view, &car_tf, &look_down);
            let up_elevation = camera_elevation(up.translation);
            let down_elevation = camera_elevation(down.translation);
            assert!(
                up_elevation >= THIRD_PERSON_MIN_ELEVATION - 1e-3,
                "{view:?} went under ground: {up_elevation} rad"
            );
            assert!(up_elevation <= base_elevation + 1e-4);
            assert!(
                down_elevation <= THIRD_PERSON_MAX_ELEVATION + 1e-3,
                "{view:?} flipped overhead: {down_elevation} rad"
            );
            assert!(down_elevation >= base_elevation - 1e-4);
            assert!((up.rotation * Vec3::Y).y > 0.0, "{view:?} flipped");
            assert!((down.rotation * Vec3::Y).y > 0.0, "{view:?} flipped");
        }

        let (from, at) = follow_props_by_mode(&CameraFollowView::FrontWheel);
        let base = orbit_follow_transform(&car_tf, from, at, &CameraLook::default());
        let up = orbit_follow_transform(&car_tf, from, at, &look_up);
        let down = orbit_follow_transform(&car_tf, from, at, &look_down);
        assert_eq!(up, base);
        assert!(down.translation.y > base.translation.y);
        let down_elevation = camera_elevation(down.translation);
        assert!(down_elevation <= THIRD_PERSON_MAX_ELEVATION + 1e-3);
    }

    #[test]
    fn first_person_pitch_is_limited_and_keeps_position() {
        let car_tf = Transform::from_xyz(1.0, 2.0, 3.0).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            0.4,
            0.1,
            -0.2,
        ));
        for view in [CameraFollowView::Driver, CameraFollowView::Windshield] {
            let (from, at) = follow_props_by_mode(&view);
            let base = first_person_transform(&car_tf, from, at, &CameraLook::default());
            let base_forward = base.rotation * Vec3::NEG_Z;
            for pitch in [10.0, -10.0] {
                let tf = first_person_transform(
                    &car_tf,
                    from,
                    at,
                    &CameraLook {
                        pitch,
                        ..CameraLook::default()
                    },
                );
                let forward = tf.rotation * Vec3::NEG_Z;
                assert!(base_forward.angle_between(forward) <= FIRST_PERSON_PITCH_LIMIT + 1e-3);
                assert!(base_forward.dot(forward) > 0.0, "must not flip");
                assert_eq!(tf.translation, base.translation);
            }
        }

        let rot = view_look_rotation(&CameraLook {
            pitch: 10.0,
            ..CameraLook::default()
        });
        assert!(Vec3::NEG_Z.angle_between(rot * Vec3::NEG_Z) <= FIRST_PERSON_PITCH_LIMIT + 1e-3);
    }

    #[test]
    fn wheel_zoom_is_exponential_bounded_and_directional() {
        let zoom_in = zoom_by_scroll(1.0, 1.0);
        let zoom_out = zoom_by_scroll(1.0, -1.0);
        assert!(zoom_in < 1.0);
        assert!(zoom_out > 1.0);
        assert_close(zoom_by_scroll(1.0, 200.0), MIN_ZOOM, 1e-6, "min zoom");
        assert_close(zoom_by_scroll(1.0, -200.0), MAX_ZOOM, 1e-6, "max zoom");
        let half = zoom_by_scroll(1.0, 0.5);
        assert_close(half * half, zoom_in, 1e-6, "exponential zoom");
        let round_trip = zoom_by_scroll(zoom_by_scroll(1.0, 3.0), -3.0);
        assert_close(round_trip, 1.0, 1e-5, "zoom round trip");

        let car_tf = Transform::IDENTITY;
        let (from, at) = follow_props_by_mode(&CameraFollowView::Near);
        let base = orbit_follow_transform(&car_tf, from, at, &CameraLook::default());
        let close = orbit_follow_transform(
            &car_tf,
            from,
            at,
            &CameraLook {
                zoom: 0.5,
                ..CameraLook::default()
            },
        );
        let far = orbit_follow_transform(
            &car_tf,
            from,
            at,
            &CameraLook {
                zoom: 2.0,
                ..CameraLook::default()
            },
        );
        assert_close(
            close.translation.length(),
            base.translation.length() * 0.5,
            1e-4,
            "close distance",
        );
        assert_close(
            far.translation.length(),
            base.translation.length() * 2.0,
            1e-4,
            "far distance",
        );
        assert!(close.translation.length() < base.translation.length());
        assert!(far.translation.length() > base.translation.length());

        assert!(fov_for_zoom(0.5) < DEFAULT_FOV);
        assert!(fov_for_zoom(2.0) > DEFAULT_FOV);
        assert_close(fov_for_zoom(1.0), DEFAULT_FOV, 1e-6, "default fov");
        assert_close(fov_for_zoom(0.01), MIN_FOV, 1e-6, "min fov");
        assert_close(fov_for_zoom(100.0), MAX_FOV, 1e-6, "max fov");

        let (from, at) = chase_props();
        let chase_tf = chase_transform(
            &mut ChaseFollow::default(),
            entity(),
            &car_tf,
            0.5,
            from,
            at,
            0.0,
            &CameraLook {
                zoom: 1.5,
                ..CameraLook::default()
            },
        );
        assert_close(
            chase_tf.translation.length(),
            from.length() * 0.5 * 1.5,
            1e-4,
            "chase scale times zoom",
        );
    }

    #[test]
    fn chase_mouse_rotation_is_immediate() {
        let car = entity();
        let car_tf = Transform::IDENTITY;
        let (from, at) = chase_props();
        let look = CameraLook {
            yaw: 0.4,
            pitch: 0.1,
            zoom: 1.2,
        };
        let mut chase = ChaseFollow::default();
        chase.update(car, Vec3::ZERO, 0.0, 0.0);
        let tf = chase_transform(&mut chase, car, &car_tf, 1.0, from, at, 0.016, &look);

        let orbit = orbit_rotation(from, at, &look);
        let mut expected = Transform::from_translation(orbit.mul_vec3(from * 1.2));
        expected.look_at(orbit.mul_vec3(at * 1.2), Vec3::Y);
        assert!(tf.translation.distance(expected.translation) < 1e-5);
        assert!(tf.rotation.angle_between(expected.rotation) < 1e-5);
    }

    fn camera_app_with_config(config: CameraConfig) -> App {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default())
            .insert_resource(config)
            .init_resource::<CameraLook>()
            .init_resource::<RightDrag>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<WindowFocused>()
            .add_systems(
                Update,
                (grab_mouse, camera_switch_system, camera_controller_system).chain(),
            );
        app.world_mut().spawn((
            Camera::default(),
            Transform::IDENTITY,
            Projection::Perspective(PerspectiveProjection::default()),
            CameraController::default(),
        ));
        app.world_mut().spawn(CursorOptions::default());
        app.world_mut().spawn((Transform::IDENTITY, Player));
        app
    }

    fn camera_app(view: CameraFollowView) -> App {
        camera_app_with_config(CameraConfig::from_view(view))
    }

    fn free_camera_app() -> App {
        camera_app_with_config(CameraConfig {
            mode: CameraMode::Free,
            prev: Transform::IDENTITY,
        })
    }

    fn camera_pose(app: &mut App) -> (Transform, f32) {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(&Transform, &Projection), With<Camera>>();
        let (tf, projection) = query.single(world).expect("one camera");
        let fov = match projection {
            Projection::Perspective(perspective) => perspective.fov,
            _ => panic!("expected perspective camera"),
        };
        (*tf, fov)
    }

    fn set_camera_transform(app: &mut App, tf: Transform) {
        let world = app.world_mut();
        let mut query = world.query_filtered::<&mut Transform, With<Camera>>();
        *query.single_mut(world).expect("one camera") = tf;
    }

    fn cursor_state(app: &mut App) -> (bool, CursorGrabMode) {
        let world = app.world_mut();
        let mut query = world.query::<&CursorOptions>();
        let cursor = query.single(world).expect("one cursor");
        (cursor.visible, cursor.grab_mode)
    }

    fn look_state(app: &App) -> CameraLook {
        *app.world().resource::<CameraLook>()
    }

    fn send_motion(app: &mut App, delta: Vec2) {
        let _ = app.world_mut().write_message(MouseMotion { delta });
    }

    fn send_wheel(app: &mut App, unit: MouseScrollUnit, y: f32) {
        let window = app.world_mut().spawn_empty().id();
        let _ = app.world_mut().write_message(MouseWheel {
            unit,
            x: 0.0,
            y,
            window,
            phase: bevy::input::touch::TouchPhase::Moved,
        });
    }

    fn send_focus_lost(app: &mut App) {
        let window = app.world_mut().spawn_empty().id();
        let _ = app.world_mut().write_message(WindowFocused {
            window,
            focused: false,
        });
    }

    fn press_button(app: &mut App, button: MouseButton) {
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(button);
    }

    fn release_button(app: &mut App, button: MouseButton) {
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(button);
    }

    fn clear_buttons(app: &mut App) {
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
    }

    fn clear_keys(app: &mut App) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn press_button_frame(app: &mut App, button: MouseButton) {
        press_button(app, button);
        app.update();
        clear_buttons(app);
    }

    fn release_button_frame(app: &mut App, button: MouseButton) {
        release_button(app, button);
        app.update();
        clear_buttons(app);
    }

    fn key_tap(app: &mut App, key: KeyCode) {
        {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            input.press(key);
        }
        app.update();
        clear_keys(app);
    }

    #[test]
    fn mouse_drag_look_is_immediate_and_release_keeps_angles() {
        let mut app = camera_app(CameraFollowView::Near);
        app.update();
        let (baseline, _) = camera_pose(&mut app);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        press_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));

        // Time::default() has zero delta, so any rotation here proves mouse
        // motion is not multiplied by dt.
        send_motion(&mut app, Vec2::new(20.0, 0.0));
        app.update();
        let (right, _) = camera_pose(&mut app);
        let base_right = baseline.rotation * Vec3::X;
        assert!((right.rotation * Vec3::NEG_Z).dot(base_right) > 0.04);

        send_motion(&mut app, Vec2::new(0.0, -20.0));
        app.update();
        let (up, _) = camera_pose(&mut app);
        assert!((up.rotation * Vec3::NEG_Z).y > (right.rotation * Vec3::NEG_Z).y + 0.02);

        release_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));
        let (released, _) = camera_pose(&mut app);
        assert_eq!(released, up);
    }

    #[test]
    fn cursor_lock_keeps_left_click_and_releases_on_focus_loss() {
        let mut app = camera_app(CameraFollowView::Near);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        press_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        release_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        press_button_frame(&mut app, MouseButton::Left);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        release_button_frame(&mut app, MouseButton::Left);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));

        // Right drag on top of an existing left-click lock keeps that lock.
        press_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        release_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));

        key_tap(&mut app, KeyCode::Escape);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        press_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        send_focus_lost(&mut app);
        app.update();
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));
        assert!(!app.world().resource::<RightDrag>().active);
        release_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));
    }

    #[test]
    fn number_keys_reset_look_zoom_and_third_person_fov() {
        let mut app = camera_app(CameraFollowView::Driver);
        app.update();
        assert_close(camera_pose(&mut app).1, DEFAULT_FOV, 1e-6, "default fov");

        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        assert!(camera_pose(&mut app).1 < DEFAULT_FOV);

        press_button_frame(&mut app, MouseButton::Right);
        send_motion(&mut app, Vec2::new(25.0, -15.0));
        app.update();
        release_button_frame(&mut app, MouseButton::Right);
        let changed = look_state(&app);
        assert!(changed.yaw != 0.0 && changed.pitch != 0.0 && changed.zoom < 1.0);

        // Same view again resets angles, zoom, and FOV.
        key_tap(&mut app, KeyCode::Digit1);
        assert_eq!(look_state(&app), CameraLook::default());
        assert_close(camera_pose(&mut app).1, DEFAULT_FOV, 1e-6, "reset fov");
        assert!(matches!(
            app.world().resource::<CameraConfig>().mode,
            CameraMode::Follow(CameraFollowView::Driver, _, _)
        ));

        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        assert!(camera_pose(&mut app).1 < DEFAULT_FOV);
        key_tap(&mut app, KeyCode::Digit2);
        assert_eq!(look_state(&app), CameraLook::default());
        assert_close(camera_pose(&mut app).1, DEFAULT_FOV, 1e-6, "near fov");
        assert!(matches!(
            app.world().resource::<CameraConfig>().mode,
            CameraMode::Follow(CameraFollowView::Near, _, _)
        ));

        // Rotate and zoom Near, then press its key again.
        press_button_frame(&mut app, MouseButton::Right);
        send_motion(&mut app, Vec2::new(25.0, -15.0));
        app.update();
        release_button_frame(&mut app, MouseButton::Right);
        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        let changed = look_state(&app);
        assert!(changed.yaw != 0.0 && changed.pitch != 0.0 && changed.zoom < 1.0);
        key_tap(&mut app, KeyCode::Digit2);
        assert_eq!(look_state(&app), CameraLook::default());
        assert_close(camera_pose(&mut app).1, DEFAULT_FOV, 1e-6, "near reset fov");
        assert_eq!(
            camera_pose(&mut app).0,
            old_follow_transform(CameraFollowView::Near, &Transform::IDENTITY)
        );
    }

    #[test]
    fn wheel_zoom_works_without_buttons_and_handles_both_units() {
        let mut app = camera_app(CameraFollowView::Near);
        app.update();
        let (baseline, fov) = camera_pose(&mut app);
        assert_close(fov, DEFAULT_FOV, 1e-6, "default fov");
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        let zoom_one = look_state(&app).zoom;
        let (close, _) = camera_pose(&mut app);
        assert!(zoom_one < 1.0);
        assert!(close.translation.length() < baseline.translation.length());

        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        assert!(look_state(&app).zoom < zoom_one);

        send_wheel(&mut app, MouseScrollUnit::Line, -200.0);
        app.update();
        assert_close(look_state(&app).zoom, MAX_ZOOM, 1e-6, "max zoom");
        send_wheel(&mut app, MouseScrollUnit::Line, 200.0);
        app.update();
        assert_close(look_state(&app).zoom, MIN_ZOOM, 1e-6, "min zoom");

        let mut line_app = camera_app(CameraFollowView::Driver);
        line_app.update();
        send_wheel(&mut line_app, MouseScrollUnit::Line, 1.0);
        line_app.update();
        let line_zoom = look_state(&line_app).zoom;
        let line_fov = camera_pose(&mut line_app).1;
        assert!(line_zoom < 1.0 && line_fov < DEFAULT_FOV);

        let mut pixel_app = camera_app(CameraFollowView::Driver);
        pixel_app.update();
        send_wheel(&mut pixel_app, MouseScrollUnit::Pixel, 100.0);
        pixel_app.update();
        assert_close(
            look_state(&pixel_app).zoom,
            line_zoom,
            1e-6,
            "pixel vs line zoom",
        );
        assert_close(
            camera_pose(&mut pixel_app).1,
            line_fov,
            1e-6,
            "pixel vs line fov",
        );

        let mut out_app = camera_app(CameraFollowView::Driver);
        out_app.update();
        send_wheel(&mut out_app, MouseScrollUnit::Line, -1.0);
        out_app.update();
        assert!(look_state(&out_app).zoom > 1.0);
        assert!(camera_pose(&mut out_app).1 > DEFAULT_FOV);

        // Free also zooms by FOV without any button or cursor lock.
        let mut free_app = free_camera_app();
        free_app.update();
        assert_close(camera_pose(&mut free_app).1, DEFAULT_FOV, 1e-6, "free fov");
        send_wheel(&mut free_app, MouseScrollUnit::Line, 1.0);
        free_app.update();
        assert!(look_state(&free_app).zoom < 1.0);
        assert!(camera_pose(&mut free_app).1 < DEFAULT_FOV);
    }

    #[test]
    fn free_mode_keeps_wasd_and_right_drag_look() {
        let mut app = free_camera_app();
        let initial = Transform::from_xyz(1.0, 2.0, 3.0).with_rotation(Quat::from_rotation_y(0.4));
        set_camera_transform(&mut app, initial);
        app.update();
        let (idle, idle_fov) = camera_pose(&mut app);
        assert_eq!(idle, initial);
        assert_close(idle_fov, DEFAULT_FOV, 1e-6, "free idle fov");

        send_wheel(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        assert!(look_state(&app).zoom < 1.0);
        assert!(camera_pose(&mut app).1 < DEFAULT_FOV);
        key_tap(&mut app, KeyCode::Digit0);
        assert_eq!(look_state(&app), CameraLook::default());
        assert_eq!(camera_pose(&mut app).0, initial);
        assert_close(camera_pose(&mut app).1, DEFAULT_FOV, 1e-6, "free reset fov");

        // Right drag rotates Free even with zero frame delta time.
        press_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        let (before_look, _) = camera_pose(&mut app);
        send_motion(&mut app, Vec2::new(20.0, 0.0));
        app.update();
        let (after_look, _) = camera_pose(&mut app);
        assert!(after_look.rotation.angle_between(before_look.rotation) > 0.01);
        assert!((after_look.translation - before_look.translation).length() < 1e-5);
        release_button_frame(&mut app, MouseButton::Right);
        assert_eq!(cursor_state(&mut app), (true, CursorGrabMode::None));

        // Left lock still enables WASDQE movement and mouse look.
        press_button_frame(&mut app, MouseButton::Left);
        assert_eq!(cursor_state(&mut app), (false, CursorGrabMode::Locked));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyW);
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs_f32(0.1));
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyW);
        clear_keys(&mut app);
        let (moved, _) = camera_pose(&mut app);
        assert!((moved.translation - after_look.translation).length() > 0.05);

        send_motion(&mut app, Vec2::new(15.0, 0.0));
        app.update();
        let (left_looked, _) = camera_pose(&mut app);
        assert!(left_looked.rotation.angle_between(moved.rotation) > 0.01);
    }

    #[test]
    fn free_look_after_chase_keeps_horizon_level() {
        // Entering Free from Chase starts with the camera pitched down at the car.
        let mut app = camera_app(CameraFollowView::Chase);
        app.update();
        key_tap(&mut app, KeyCode::Digit0);
        let (tilted, _) = camera_pose(&mut app);
        assert!((tilted.rotation * Vec3::X).y.abs() < 1e-4);
        assert!(
            (tilted.rotation * Vec3::NEG_Z).y < -0.05,
            "chase pose should look down at the car"
        );

        // Dragging sideways from that tilted pose must not roll the horizon.
        press_button_frame(&mut app, MouseButton::Right);
        send_motion(&mut app, Vec2::new(400.0, 0.0));
        app.update();
        let (turned, _) = camera_pose(&mut app);
        let right = turned.rotation * Vec3::X;
        assert!(
            right.y.abs() < 1e-4,
            "free look rolled the camera: right={right:?}"
        );
        assert!(
            (turned.rotation * Vec3::NEG_Z).dot(tilted.rotation * Vec3::X) > 0.3,
            "dragging right should turn the view right"
        );

        // Mouse look in Free is not accumulated in CameraLook.
        assert_eq!(look_state(&app).yaw, 0.0);
        assert_eq!(look_state(&app).pitch, 0.0);

        // Idle frames after release leave the orientation untouched.
        release_button_frame(&mut app, MouseButton::Right);
        app.update();
        assert_eq!(camera_pose(&mut app).0, turned);
    }

    #[test]
    fn free_pitch_is_limited_without_snapping_outside_poses() {
        let limit_deg = 80.0_f32;
        let limit = limit_deg.to_radians();
        let mut app = free_camera_app();
        app.update();

        press_button_frame(&mut app, MouseButton::Right);
        send_motion(&mut app, Vec2::new(0.0, -4000.0));
        app.update();
        let (up, _) = camera_pose(&mut app);
        let (_, pitch, roll) = up.rotation.to_euler(EulerRot::YXZ);
        assert_close(pitch, limit, 1e-4, "free up pitch limit");
        assert_close(roll, 0.0, 1e-5, "free up roll");

        send_motion(&mut app, Vec2::new(0.0, 8000.0));
        app.update();
        let (down, _) = camera_pose(&mut app);
        let (_, pitch, roll) = down.rotation.to_euler(EulerRot::YXZ);
        assert_close(pitch, -limit, 1e-4, "free down pitch limit");
        assert_close(roll, 0.0, 1e-5, "free down roll");
        release_button_frame(&mut app, MouseButton::Right);

        // A pose already past the limit is not snapped back to 80 degrees.
        let mut tilted_app = free_camera_app();
        let steep = 85.0_f32.to_radians();
        set_camera_transform(
            &mut tilted_app,
            Transform::from_xyz(1.0, 2.0, 3.0).with_rotation(Quat::from_euler(
                EulerRot::YXZ,
                0.2,
                steep,
                0.0,
            )),
        );
        tilted_app.update();
        press_button_frame(&mut tilted_app, MouseButton::Right);
        send_motion(&mut tilted_app, Vec2::new(0.0, -10.0));
        tilted_app.update();
        let (still_steep, _) = camera_pose(&mut tilted_app);
        let (_, pitch, _) = still_steep.rotation.to_euler(EulerRot::YXZ);
        assert_close(pitch, steep, 1e-3, "steep pose should not snap");
        // Dragging back down still returns and respects the opposite limit.
        send_motion(&mut tilted_app, Vec2::new(0.0, 4000.0));
        tilted_app.update();
        let (back, _) = camera_pose(&mut tilted_app);
        let (_, pitch, _) = back.rotation.to_euler(EulerRot::YXZ);
        assert_close(pitch, -limit, 1e-4, "steep pose returns to limit");
    }
}
