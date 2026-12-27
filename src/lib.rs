mod config;
mod dash;
pub mod font;
pub mod fps_limit;
mod input;
#[cfg(feature = "virtual_joystick")]
pub mod joystick;
mod spawn;

use bevy::{
    diagnostic::FrameTimeDiagnosticsPlugin, ecs::system::SystemParam,
    light::DirectionalLightShadowMap, prelude::*,
};
use bevy_garage_camera::{CameraConfig, CameraFollowScale, CameraFollowView};
use bevy_garage_car::{aero_system, car_start_system, esp_system, CarRes, CarSet};
use bevy_garage_light::{
    add_environment_lighting_to_cameras, animate_light_direction, light_start_system,
};
use bevy_garage_track::{track_polyline_start_system, SpawnCarOnTrackEvent, TrackPlugin};
use bevy_rapier3d::plugin::WriteRapierContext;
use bevy_rapier3d::prelude::*;
use config::*;
use dash::*;
use font::*;
use input::*;
use spawn::*;

fn rapier_config_start_system(mut c: WriteRapierContext) {
    // Configure RapierContext integration parameters
    let Ok(mut ctx) = c.single_mut() else {
        return;
    };
    ctx.simulation.integration_parameters.num_solver_iterations = 6;
    ctx.simulation.integration_parameters.warmstart_coefficient = 0.;
    ctx.simulation
        .integration_parameters
        .contact_softness
        .natural_frequency = 50.;
    ctx.simulation
        .integration_parameters
        .contact_softness
        .damping_ratio = 50.;
    // c.integration_parameters.num_internal_pgs_iterations = 16;
    // c.integration_parameters.num_additional_friction_iterations = 8;
    // dbg!(c.integration_parameters);
}

/// Race mode: closed track with progress tracking.
pub fn car_app(app: &mut App) -> &mut App {
    common_app(app)
        .add_plugins(TrackPlugin)
        .add_systems(
            Startup,
            (
                car_start_system.after(track_polyline_start_system),
                spawn_car_start_system.after(car_start_system),
            ),
        )
        .add_systems(Update, spawn_car_system)
}

/// Open-world mode: streamed street grid with traffic and on-foot player.
pub fn open_world_app(app: &mut App) -> &mut App {
    common_app(app)
        .add_plugins(bevy_garage_world::WorldPlugin)
        // Open-world default: a chase view high behind the car.
        .insert_resource(CameraConfig::from_view(CameraFollowView::Chase))
        .add_systems(
            Startup,
            (
                car_start_system,
                spawn_world_car_start_system.after(car_start_system),
            ),
        )
        .add_systems(
            Update,
            (respawn_world_car_system, camera_follow_scale_system),
        )
}

/// Chase-view distance per target: the on-foot character gets a closer view, and a
/// hijacked bus or truck a farther one so the whole vehicle stays in frame.
const FOOT_CAMERA_SCALE: f32 = 0.45;
/// Vehicle length that keeps the default chase distance (about a sedan).
const CAMERA_BASE_VEHICLE_LENGTH: f32 = 4.6;

/// Newly added player vehicles whose chase camera distance follows their size.
type ScaleVehiclesQuery<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static bevy_garage_world::VehicleKind),
    (
        Added<bevy_garage_world::VehicleKind>,
        With<bevy_garage_car::Car>,
    ),
>;

fn camera_follow_scale_system(
    mut cmd: Commands,
    feet: Query<Entity, Added<bevy_garage_world::FootCharacter>>,
    vehicles: ScaleVehiclesQuery,
) {
    for entity in &feet {
        cmd.entity(entity)
            .insert(CameraFollowScale(FOOT_CAMERA_SCALE));
    }
    for (entity, kind) in &vehicles {
        let scale = (kind.dims().length / CAMERA_BASE_VEHICLE_LENGTH).max(1.0);
        cmd.entity(entity).insert(CameraFollowScale(scale));
    }
}

/// Shift+Space in `input_system` despawns the player car and asks for a new one.
/// In the open world, put it back on the lane nearest to where it was.
fn respawn_world_car_system(
    mut events: MessageReader<SpawnCarOnTrackEvent>,
    mut cmd: Commands,
    car_res: Res<CarRes>,
    graph: Res<bevy_garage_world::RoadGraph>,
    player: Query<&Transform, With<bevy_garage_car::Player>>,
    mut last_position: Local<Vec3>,
) {
    if let Ok(tf) = player.single() {
        *last_position = tf.translation;
    }
    for _ in events.read() {
        bevy_garage_car::spawn_car(
            &mut cmd,
            car_res.car_scene.as_ref().unwrap(),
            car_res.wheel_scene.as_ref().unwrap(),
            true,
            graph.spawn_transform_near(*last_position),
        );
    }
}

fn spawn_world_car_start_system(
    mut cmd: Commands,
    car_res: Res<CarRes>,
    graph: Res<bevy_garage_world::RoadGraph>,
) {
    bevy_garage_car::spawn_car(
        &mut cmd,
        car_res.car_scene.as_ref().unwrap(),
        car_res.wheel_scene.as_ref().unwrap(),
        true,
        graph.player_spawn_transform(),
    );
}

/// Plugins, resources and systems shared by every game mode.
fn common_app(app: &mut App) -> &mut App {
    #[cfg(feature = "nn")]
    let esp_run_after: CarSet = CarSet::NeuralNetwork;
    #[cfg(not(feature = "nn"))]
    let esp_run_after: CarSet = CarSet::Input;

    app.init_resource::<FontHandle>()
        .insert_resource(Config::default())
        .insert_resource(CarRes::default())
        .insert_resource(DirectionalLightShadowMap::default())
        .insert_resource(TimestepMode::Interpolated {
            dt: 1. / 60.,
            time_scale: 1.,
            substeps: 20,
        })
        .add_plugins((
            FrameTimeDiagnosticsPlugin::default(),
            RapierPhysicsPlugin::<MyPhysicsHooks>::default(),
            RapierDebugRenderPlugin {
                enabled: false,
                style: DebugRenderStyle {
                    rigid_body_axes_length: 0.5,
                    ..default()
                },
                mode: DebugRenderMode::COLLIDER_SHAPES
                    | DebugRenderMode::RIGID_BODY_AXES
                    | DebugRenderMode::JOINTS
                    | DebugRenderMode::CONTACTS
                    | DebugRenderMode::SOLVER_CONTACTS,
                ..default()
            },
        ))
        .add_message::<SpawnCarOnTrackEvent>()
        .add_systems(
            Startup,
            (
                light_start_system,
                dash_start_system,
                rapier_config_start_system,
            ),
        )
        .add_systems(
            Update,
            (
                aero_system.in_set(CarSet::Input),
                input_system.in_set(CarSet::Input),
                esp_system.in_set(CarSet::Esp).after(esp_run_after),
                animate_light_direction,
                add_environment_lighting_to_cameras,
                dash_fps_system,
                dash_speed_update_system,
            ),
        );

    #[cfg(feature = "dsp")]
    {
        app.add_plugins(bevy_garage_dsp::EngineSoundPlugin);
    }
    #[cfg(feature = "nn")]
    {
        app.add_plugins(bevy_garage_nn::NeuralNetworkPlugin);
    }

    app
}

#[derive(SystemParam)]
struct MyPhysicsHooks;

impl BevyPhysicsHooks for MyPhysicsHooks {
    fn modify_solver_contacts(&self, context: ContactModificationContextView) {
        let Some(manifold) = context.raw.rigid_mut() else {
            return;
        };
        // *manifold.normal = -*manifold.normal;
        // println!("normal {:?}", context.raw.bodies);
        // if !manifold.solver_contacts.is_empty() {
        //     manifold.solver_contacts.swap_remove(0);
        // }
        // let manifold = manifold.manifold;
        // manifold.data;
        // println!("solver_contacts={:?}", &manifold.solver_contacts);
        for _solver_contact in &mut *manifold.solver_contacts {
            // println!("solver {:?}", solver_contact.tangent_velocity);
            // solver_contact.warmstart_impulse = 0.0;
            // solver_contact.warmstart_tangent_impulse =
            // bevy_rapier3d::rapier::math::TangentImpulse::zeros();

            // solver_contact.friction = 0.3;
            // solver_contact.restitution = 0.1;
            // solver_contact.tangent_velocity.x = 10.0;
        }

        // Use the persistent user-data to count the number of times
        // contact modification was called for this contact manifold
        // since its creation.
        // *context.raw.user_data += 1;
        // println!(
        //     "Contact manifold has been modified {} times since its creation.",
        //     *context.raw.user_data
        // );
    }
}
