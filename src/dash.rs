use bevy::{
    color::palettes::css,
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
    text::{FontSize, Justify},
};
use bevy_garage_car::Player;
use bevy_garage_track::CarTrack;
use bevy_rapier3d::prelude::*;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct FpsText;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct MpsText;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct KmphText;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct LapText;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct TrackPositionText;

#[derive(Component, Reflect)]
#[reflect(Component)]
pub struct RideDistanceText;

pub fn dash_fps_system(
    diagnostics: Res<DiagnosticsStore>,
    mut query: Query<&mut Text, With<FpsText>>,
) {
    for mut text in query.iter_mut() {
        if let Some(fps) = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS) {
            if let Some(average) = fps.average() {
                text.0 = format!("{:.0}fps", average);
            }
        }
    }
}

pub fn dash_start_system(mut cmd: Commands, asset_server: Res<AssetServer>) {
    let medium: Handle<Font> = asset_server.load("fonts/FiraMono-Medium.ttf");
    let height = Val::Px(90.);
    let width = Val::Px(150.);

    cmd.spawn(Node {
        width: Val::Percent(100.),
        height,
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..default()
    })
    .with_children(|parent| {
        let background_color: BackgroundColor = Color::srgba(0.15, 0.15, 0.15, 0.5).into();
        parent
            .spawn((
                Node {
                    width,
                    height,
                    padding: UiRect::all(Val::Px(4.0)),
                    justify_content: JustifyContent::End,
                    align_items: AlignItems::End,
                    flex_direction: FlexDirection::Column,
                    ..default()
                },
                background_color,
            ))
            .with_children(|parent| {
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(16.0),
                        ..default()
                    },
                    TextColor(css::YELLOW_GREEN.into()),
                    Node {
                        position_type: PositionType::Absolute,
                        top: Val::Px(4.),
                        left: Val::Px(4.),
                        ..default()
                    },
                    FpsText,
                ));
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(18.0),
                        ..default()
                    },
                    TextColor(css::SALMON.into()),
                    Node {
                        position_type: PositionType::Absolute,
                        top: Val::Px(20.),
                        left: Val::Px(4.),
                        ..default()
                    },
                    LapText,
                ));
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(16.0),
                        ..default()
                    },
                    TextColor(css::YELLOW.into()),
                    Node {
                        position_type: PositionType::Absolute,
                        top: Val::Px(4.),
                        right: Val::Px(4.),
                        ..default()
                    },
                    TrackPositionText,
                ));
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(18.0),
                        ..default()
                    },
                    TextColor(css::YELLOW.into()),
                    RideDistanceText,
                ));
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(18.0),
                        ..default()
                    },
                    TextColor(css::YELLOW_GREEN.into()),
                    TextLayout::justify(Justify::Right),
                    MpsText,
                ));
                parent.spawn((
                    Text::new(""),
                    TextFont {
                        font: medium.clone().into(),
                        font_size: FontSize::Px(18.0),
                        ..default()
                    },
                    TextColor(css::YELLOW.into()),
                    KmphText,
                ));

                #[cfg(feature = "nn")]
                {
                    use bevy_garage_nn::dash::{
                        TrainerEpsilonText, TrainerGenerationText, TrainerRewardsText,
                    };
                    parent.spawn((
                        Text::new(""),
                        TextFont {
                            font: medium.clone().into(),
                            font_size: FontSize::Px(14.0),
                            ..default()
                        },
                        TextColor(Color::BLACK),
                        TextLayout::justify(Justify::Right),
                        Node {
                            position_type: PositionType::Absolute,
                            margin: UiRect {
                                left: Val::Px(4.),
                                ..default()
                            },
                            top: Val::Px(4.),
                            left: Val::Percent(100.),
                            ..default()
                        },
                        TrainerGenerationText,
                    ));
                    parent.spawn((
                        Text::new(""),
                        TextFont {
                            font: medium.clone().into(),
                            font_size: FontSize::Px(14.0),
                            ..default()
                        },
                        TextColor(Color::DARK_GRAY),
                        TextLayout::justify(Justify::Right),
                        Node {
                            position_type: PositionType::Absolute,
                            margin: UiRect {
                                left: Val::Px(4.),
                                ..default()
                            },
                            top: Val::Px(20.),
                            left: Val::Percent(100.),
                            ..default()
                        },
                        TrainerEpsilonText,
                    ));
                    parent.spawn((
                        Text::new(""),
                        TextFont {
                            font: medium.clone().into(),
                            font_size: FontSize::Px(14.0),
                            ..default()
                        },
                        TextColor(Color::DARK_GRAY),
                        TextLayout::justify(Justify::Right),
                        Node {
                            position_type: PositionType::Absolute,
                            margin: UiRect {
                                left: Val::Px(4.),
                                ..default()
                            },
                            top: Val::Px(36.),
                            left: Val::Percent(100.),
                            ..default()
                        },
                        TrainerRewardsText,
                    ));
                }
            });
    });
}

// The ParamSet type cannot be factored into a type alias here: doing so triggers
// a higher-ranked lifetime error when Bevy converts the system in the plugin.
#[allow(clippy::type_complexity)]
pub fn dash_speed_update_system(
    // mut texts: ParamSet<(
    //     Query<Query<&mut Text,mut Text, With<LapText>>,
    //     Query<Query<&mut Text,mut Text, With<TrackPositionText>>,
    //     Query<Query<&mut Text,mut Text, With<RideDistanceText>>,
    //     Query<Query<&mut Text,mut Text, With<MpsText>>,
    //     Query<Query<&mut Text,mut Text, With<KmphText>>,
    // )>,
    mut texts: ParamSet<(
        Query<&mut Text, With<MpsText>>,
        Query<&mut Text, With<KmphText>>,
        Query<&mut Text, With<TrackPositionText>>,
        Query<&mut Text, With<RideDistanceText>>,
        Query<&mut Text, With<LapText>>,
    )>,
    mut cars: Query<(&Velocity, Option<&CarTrack>), With<Player>>,
) {
    let mut driving = false;
    for (velocity, car_track) in cars.iter_mut() {
        driving = true;
        let mps = velocity.linear.length();
        let kmph = mps * 3.6;

        if let Ok(mut text) = texts.p0().single_mut() {
            text.0 = format!("{:.1}m/s", mps);
        }
        if let Ok(mut text) = texts.p1().single_mut() {
            text.0 = format!("{:.1}km/h", kmph);
        }

        // Open-world cars have no track progress.
        let Some(car_track) = car_track else {
            continue;
        };

        if let Ok(mut text) = texts.p2().single_mut() {
            text.0 = format!("{:.1}m", car_track.track_position);
        }

        let sign: &str = if car_track.ride_distance.is_sign_negative() {
            "-"
        } else {
            "+"
        };
        if let Ok(mut text) = texts.p3().single_mut() {
            text.0 = format!("{sign}{:.1}m", car_track.ride_distance.abs());
        }

        if let Ok(mut text) = texts.p4().single_mut() {
            text.0 = format!("lap {}", car_track.lap);
        }

        // // Lap text
        // texts.p0().single_mut().unwrap().0 = format!("lap {}", car_track.lap);

        // // Track position
        // texts.p1().single_mut().unwrap().0 = format!("{:.1}m", car_track.track_position);

        // // Ride distance
        // let sign: &str = if car_track.ride_distance.is_sign_negative() {
        //     "-"
        // } else {
        //     "+"
        // };
        // texts.p2().single_mut().unwrap().0 = format!("{sign}{:.1}m", car_track.ride_distance.abs());

        // // MPS (meters per second)
        // texts.p3().single_mut().unwrap().0 = format!("{:.1}m/s", mps);

        // // KMPH (kilometers per hour)
        // texts.p4().single_mut().unwrap().0 = format!("{:.1}km/h", kmph);
    }

    // 차에서 내려 걷는 동안에는 운전 중인 차가 없으므로 마지막 속도가 남지 않도록 비운다.
    if !driving {
        clear_texts(&mut texts.p0());
        clear_texts(&mut texts.p1());
        clear_texts(&mut texts.p2());
        clear_texts(&mut texts.p3());
        clear_texts(&mut texts.p4());
    }
}

fn clear_texts(query: &mut Query<&mut Text, impl bevy::ecs::query::QueryFilter>) {
    for mut text in query.iter_mut() {
        if !text.0.is_empty() {
            text.0.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speed_app() -> App {
        let mut app = App::new();
        app.add_systems(Update, dash_speed_update_system);
        app
    }

    fn spawn_readouts(app: &mut App) -> (Entity, Entity) {
        let mps = app.world_mut().spawn((Text::new("0.0m/s"), MpsText)).id();
        let kmph = app.world_mut().spawn((Text::new("0.0km/h"), KmphText)).id();
        (mps, kmph)
    }

    #[test]
    fn driving_car_shows_its_speed() {
        let mut app = speed_app();
        let (mps, kmph) = spawn_readouts(&mut app);
        app.world_mut().spawn((
            Player,
            Velocity { linear: Vec3::new(2.2, 0.0, 0.0), angular: Vec3::ZERO },
        ));
        app.update();
        assert_eq!(app.world().get::<Text>(mps).unwrap().0, "2.2m/s");
        assert_eq!(app.world().get::<Text>(kmph).unwrap().0, "7.9km/h");
    }

    #[test]
    fn walking_after_exit_clears_the_last_car_speed() {
        let mut app = speed_app();
        let (mps, kmph) = spawn_readouts(&mut app);
        let car = app
            .world_mut()
            .spawn((Player, Velocity { linear: Vec3::new(2.2, 0.0, 0.0), angular: Vec3::ZERO }))
            .id();
        app.update();
        assert_eq!(app.world().get::<Text>(mps).unwrap().0, "2.2m/s");

        // 차에서 내리면 Player가 차에서 떨어진다 (world/src/player.rs의 exit 경로)
        app.world_mut().entity_mut(car).remove::<Player>();
        app.update();
        assert_eq!(app.world().get::<Text>(mps).unwrap().0, "");
        assert_eq!(app.world().get::<Text>(kmph).unwrap().0, "");
    }
}
