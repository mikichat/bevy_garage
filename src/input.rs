use bevy::prelude::*;
use bevy::window::WindowFocused;
use bevy_garage_camera::{CameraConfig, CameraMode};
use bevy_garage_car::{Car, CarRes, CarWheels, Player};
use bevy_garage_track::SpawnCarOnTrackEvent;

/// Computes the car pedals from the keys held on this frame.
///
/// Arrow keys always drive. WASD drives too when `wasd_allowed` is true; it is
/// false in the free camera mode, where WASD moves the camera instead.
/// Holding both sides of a pair cancels out, so releasing one key leaves the
/// other one in control.
fn driving_controls(input: &ButtonInput<KeyCode>, wasd_allowed: bool) -> (f32, f32, f32) {
    let gas = input.pressed(KeyCode::ArrowUp) || (wasd_allowed && input.pressed(KeyCode::KeyW));
    let brake = input.pressed(KeyCode::ArrowDown) || (wasd_allowed && input.pressed(KeyCode::KeyS));
    let left = input.pressed(KeyCode::ArrowLeft) || (wasd_allowed && input.pressed(KeyCode::KeyA));
    let right =
        input.pressed(KeyCode::ArrowRight) || (wasd_allowed && input.pressed(KeyCode::KeyD));
    let steering = match (left, right) {
        (true, false) => -1.,
        (false, true) => 1.,
        _ => 0.,
    };
    (
        if gas { 1. } else { 0. },
        if brake { 1. } else { 0. },
        steering,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn input_system(
    input: Res<ButtonInput<KeyCode>>,
    camera_config: Res<CameraConfig>,
    mut focus_events: Option<MessageReader<WindowFocused>>,
    mut focus_lost: Local<bool>,
    mut cars: Query<(&mut Car, &mut CarWheels, Entity, &Transform), With<Player>>,
    mut cmd: Commands,
    mut car_spawn_events: MessageWriter<SpawnCarOnTrackEvent>,
    mut debug_ctx: ResMut<bevy_rapier3d::render::DebugRenderContext>,
    mut car_res: ResMut<CarRes>,
    #[cfg(feature = "nn")] mut dqn: ResMut<bevy_garage_nn::DqnResource>,
) {
    #[cfg(feature = "nn")]
    if input.just_pressed(KeyCode::N) {
        dqn.use_nn = !dqn.use_nn;
    }
    if input.just_pressed(KeyCode::KeyR) {
        debug_ctx.enabled = !debug_ctx.enabled;
        car_res.show_rays = debug_ctx.enabled;
    }

    // Track window focus so held keys cannot stay pressed in the car after
    // focus moves to another window.
    if let Some(focus_events) = focus_events.as_mut() {
        for event in focus_events.read() {
            *focus_lost = !event.focused;
        }
    }
    let controls = if *focus_lost {
        (0., 0., 0.)
    } else {
        let wasd_allowed = !matches!(camera_config.mode, CameraMode::Free);
        driving_controls(&input, wasd_allowed)
    };

    for (mut car, mut wheels, e, _transform) in cars.iter_mut() {
        if input.just_pressed(KeyCode::Space) && input.pressed(KeyCode::ShiftLeft) {
            cmd.entity(e).despawn();
            wheels.despawn(&mut cmd);

            car_spawn_events.write(SpawnCarOnTrackEvent {
                player: true,
                index: 0,
                position: None,
            });
        }
        car.gas = controls.0;
        car.brake = controls.1;
        car.steering = controls.2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::asset::Assets;
    use bevy::pbr::StandardMaterial;
    use bevy::render::mesh::Mesh;
    use bevy_garage_camera::CameraFollowView;
    use bevy_garage_world::{enter_exit_car_system, HijackRequest};

    fn test_app(camera: CameraConfig) -> App {
        let mut app = App::new();
        app.insert_resource(ButtonInput::<KeyCode>::default())
            .insert_resource(camera)
            .init_resource::<CarRes>()
            .insert_resource(bevy_rapier3d::render::DebugRenderContext::default())
            .add_message::<SpawnCarOnTrackEvent>()
            .add_systems(Update, input_system);
        app
    }

    fn driving_app() -> App {
        let mut app = test_app(CameraConfig::from_view(CameraFollowView::Near));
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<HijackRequest>()
            .add_systems(Update, enter_exit_car_system.after(input_system));
        app
    }

    fn spawn_player_car(app: &mut App) -> Entity {
        let wheels = std::array::from_fn(|_| app.world_mut().spawn_empty().id());
        app.world_mut()
            .spawn((
                Car::default(),
                CarWheels::new(wheels),
                Transform::IDENTITY,
                Player,
            ))
            .id()
    }

    fn pedals(app: &App, car: Entity) -> (f32, f32, f32) {
        let car = app.world().get::<Car>(car).expect("car component");
        (car.gas, car.brake, car.steering)
    }

    fn run_frame(app: &mut App) {
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn press(app: &mut App, keys: &[KeyCode]) {
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        for key in keys {
            input.press(*key);
        }
    }

    fn release(app: &mut App, keys: &[KeyCode]) {
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        for key in keys {
            input.release(*key);
        }
    }

    #[test]
    fn wasd_and_arrows_drive_the_car() {
        let mut app = test_app(CameraConfig::default());
        let car = spawn_player_car(&mut app);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (0., 0., 0.));

        for (key, expected) in [
            (KeyCode::KeyW, (1., 0., 0.)),
            (KeyCode::ArrowUp, (1., 0., 0.)),
            (KeyCode::KeyS, (0., 1., 0.)),
            (KeyCode::ArrowDown, (0., 1., 0.)),
            (KeyCode::KeyA, (0., 0., -1.)),
            (KeyCode::ArrowLeft, (0., 0., -1.)),
            (KeyCode::KeyD, (0., 0., 1.)),
            (KeyCode::ArrowRight, (0., 0., 1.)),
        ] {
            press(&mut app, &[key]);
            run_frame(&mut app);
            assert_eq!(pedals(&app, car), expected, "key {key:?}");
            release(&mut app, &[key]);
            run_frame(&mut app);
            assert_eq!(pedals(&app, car), (0., 0., 0.), "released {key:?}");
        }
    }

    #[test]
    fn holding_two_keys_together_keeps_the_remaining_side_in_control() {
        let mut app = test_app(CameraConfig::default());
        let car = spawn_player_car(&mut app);
        run_frame(&mut app);

        // Gas: W and ArrowUp are the same control; releasing one keeps the other.
        press(&mut app, &[KeyCode::KeyW, KeyCode::ArrowUp]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).0, 1.);
        release(&mut app, &[KeyCode::KeyW]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).0, 1.);
        release(&mut app, &[KeyCode::ArrowUp]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).0, 0.);

        // Brake: S and ArrowDown behave the same way.
        press(&mut app, &[KeyCode::KeyS, KeyCode::ArrowDown]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).1, 1.);
        release(&mut app, &[KeyCode::KeyS]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).1, 1.);
        release(&mut app, &[KeyCode::ArrowDown]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (0., 0., 0.));

        // Steering: A and D together cancel; releasing one steers that way.
        press(&mut app, &[KeyCode::KeyA, KeyCode::KeyD]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 0.);
        release(&mut app, &[KeyCode::KeyA]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 1.);
        release(&mut app, &[KeyCode::KeyD]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 0.);

        press(&mut app, &[KeyCode::KeyA, KeyCode::KeyD]);
        run_frame(&mut app);
        release(&mut app, &[KeyCode::KeyD]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, -1.);
        release(&mut app, &[KeyCode::KeyA]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 0.);

        // WASD and arrows mix: A with ArrowRight also cancels out.
        press(&mut app, &[KeyCode::KeyA, KeyCode::ArrowRight]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 0.);
        release(&mut app, &[KeyCode::KeyA]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 1.);
        release(&mut app, &[KeyCode::ArrowRight]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car).2, 0.);

        // Gas and brake are separate pedals and stay independent.
        press(&mut app, &[KeyCode::KeyW, KeyCode::ArrowDown]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 1., 0.));
        release(&mut app, &[KeyCode::KeyW, KeyCode::ArrowDown]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (0., 0., 0.));
    }

    #[test]
    fn free_camera_keeps_wasd_for_itself_and_arrows_still_drive() {
        let mut camera = CameraConfig::default();
        camera.free();
        let mut app = test_app(camera);
        let car = spawn_player_car(&mut app);
        run_frame(&mut app);

        press(
            &mut app,
            &[KeyCode::KeyW, KeyCode::KeyS, KeyCode::KeyA, KeyCode::KeyD],
        );
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (0., 0., 0.));
        release(
            &mut app,
            &[KeyCode::KeyW, KeyCode::KeyS, KeyCode::KeyA, KeyCode::KeyD],
        );
        run_frame(&mut app);

        for (key, expected) in [
            (KeyCode::ArrowUp, (1., 0., 0.)),
            (KeyCode::ArrowDown, (0., 1., 0.)),
            (KeyCode::ArrowLeft, (0., 0., -1.)),
            (KeyCode::ArrowRight, (0., 0., 1.)),
        ] {
            press(&mut app, &[key]);
            run_frame(&mut app);
            assert_eq!(pedals(&app, car), expected, "free camera {key:?}");
            release(&mut app, &[key]);
            run_frame(&mut app);
            assert_eq!(pedals(&app, car), (0., 0., 0.));
        }

        // An arrow still drives while WASD is held in free camera.
        press(&mut app, &[KeyCode::KeyW, KeyCode::ArrowUp]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 0., 0.));
        release(&mut app, &[KeyCode::KeyW, KeyCode::ArrowUp]);
        run_frame(&mut app);

        // Leaving free camera gives WASD back to the car.
        app.world_mut().resource_mut::<CameraConfig>().near();
        press(&mut app, &[KeyCode::KeyW]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 0., 0.));
    }

    #[test]
    fn wasd_while_walking_leaves_the_parked_car_alone() {
        let mut app = test_app(CameraConfig::default());
        // The parked car has no Player marker; the walking character holds it.
        let wheels = std::array::from_fn(|_| app.world_mut().spawn_empty().id());
        let parked = app
            .world_mut()
            .spawn((Car::default(), CarWheels::new(wheels), Transform::IDENTITY))
            .id();
        app.world_mut().spawn((Player, Transform::IDENTITY));
        run_frame(&mut app);

        press(
            &mut app,
            &[KeyCode::KeyW, KeyCode::KeyS, KeyCode::KeyA, KeyCode::KeyD],
        );
        run_frame(&mut app);
        assert_eq!(pedals(&app, parked), (0., 0., 0.));
    }

    #[test]
    fn f_exit_and_enter_clear_held_driving_keys() {
        let mut app = driving_app();
        let car = spawn_player_car(&mut app);
        run_frame(&mut app);

        // Drive with W and D held, then exit with F while still holding them.
        press(&mut app, &[KeyCode::KeyW, KeyCode::KeyD]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 0., 1.));

        press(&mut app, &[KeyCode::KeyF]);
        run_frame(&mut app);
        assert!(
            app.world().get::<Player>(car).is_none(),
            "exiting takes Player off the car"
        );
        assert_eq!(pedals(&app, car), (0., 0., 0.), "exit clears held pedals");
        release(&mut app, &[KeyCode::KeyF]);

        // Walking with W and D held must not move the parked car.
        run_frame(&mut app);
        assert_eq!(
            pedals(&app, car),
            (0., 0., 0.),
            "walking leaves the parked car neutral"
        );

        // Enter again with F while W and D are still held: entering starts neutral.
        press(&mut app, &[KeyCode::KeyF]);
        run_frame(&mut app);
        assert!(
            app.world().get::<Player>(car).is_some(),
            "entering puts Player on the car"
        );
        assert_eq!(pedals(&app, car), (0., 0., 0.), "enter clears held pedals");
    }

    #[test]
    fn window_focus_loss_clears_held_driving_input() {
        let mut app = test_app(CameraConfig::default());
        app.add_message::<WindowFocused>();
        let car = spawn_player_car(&mut app);
        let window = app.world_mut().spawn_empty().id();
        run_frame(&mut app);

        press(&mut app, &[KeyCode::KeyW, KeyCode::KeyD]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 0., 1.));

        app.world_mut().write_message(WindowFocused {
            window,
            focused: false,
        });
        app.update();
        assert_eq!(
            pedals(&app, car),
            (0., 0., 0.),
            "focus loss clears held pedals"
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();

        // While unfocused, keys that still look pressed do not reach the car.
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (0., 0., 0.));

        // Regaining focus with no keys held keeps the car neutral.
        release(&mut app, &[KeyCode::KeyW, KeyCode::KeyD]);
        app.world_mut().write_message(WindowFocused {
            window,
            focused: true,
        });
        app.update();
        assert_eq!(pedals(&app, car), (0., 0., 0.));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();

        // Driving works again after focus returns.
        press(&mut app, &[KeyCode::KeyW]);
        run_frame(&mut app);
        assert_eq!(pedals(&app, car), (1., 0., 0.));
    }

    #[test]
    fn debug_and_respawn_keys_are_unchanged() {
        let mut app = test_app(CameraConfig::default());
        let car = spawn_player_car(&mut app);
        run_frame(&mut app);

        let debug_before = app
            .world()
            .resource::<bevy_rapier3d::render::DebugRenderContext>()
            .enabled;
        press(&mut app, &[KeyCode::KeyR]);
        run_frame(&mut app);
        assert_eq!(
            app.world()
                .resource::<bevy_rapier3d::render::DebugRenderContext>()
                .enabled,
            !debug_before
        );
        assert_eq!(app.world().resource::<CarRes>().show_rays, !debug_before);
        release(&mut app, &[KeyCode::KeyR]);
        run_frame(&mut app);

        press(&mut app, &[KeyCode::ShiftLeft, KeyCode::Space]);
        run_frame(&mut app);
        assert!(
            app.world().get::<Car>(car).is_none(),
            "Shift+Space still despawns the player car"
        );
    }
}
