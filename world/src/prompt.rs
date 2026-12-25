// 차량 근처에서 탑승·탈취·하차 키 안내 문구를 화면에 표시하는 UI 시스템
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy_garage_car::{Car, Player};
use bevy_rapier3d::prelude::*;

use crate::player::vehicle_entry_distance;
use crate::{FootCharacter, NpcCar, VehicleKind, ENTER_RANGE};

/// Mirrors the private `MAX_EXIT_SPEED` in `player.rs`; keep both in sync.
const MAX_EXIT_SPEED: f32 = 3.0;
const ENTER_PROMPT: &str = "[F] Enter car";
const STEAL_PROMPT: &str = "[F] Steal car";
const EXIT_PROMPT: &str = "[F] Exit car";
/// On-foot key hint for sprint and jump (the default font has no Hangul glyphs).
const RUN_HINT: &str = "[Shift] Run  [Space] Jump";
/// Marker for the single on-screen key hint text node.
#[derive(Component)]
pub struct InteractionPrompt;
/// Marker for the on-foot key hint text node.
#[derive(Component)]
pub struct RunHint;

/// Whether the player is walking or driving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerState {
    OnFoot,
    Driving,
}

/// Picks the key hint for the current player state and nearby cars.
///
/// `nearest_car` and `nearest_npc` are horizontal distances from the on-foot
/// player; values beyond `ENTER_RANGE` are ignored. On a tie the physical car
/// wins, matching the entry rule. While driving, `speed` is the horizontal
/// car speed and exiting is offered only at or below `MAX_EXIT_SPEED`.
fn prompt_for(
    state: PlayerState,
    nearest_car: Option<f32>,
    nearest_npc: Option<f32>,
    speed: f32,
) -> Option<&'static str> {
    match state {
        PlayerState::OnFoot => {
            let car = nearest_car.filter(|d| *d <= ENTER_RANGE);
            let npc = nearest_npc.filter(|d| *d <= ENTER_RANGE);
            match (car, npc) {
                (Some(cd), Some(nd)) if nd < cd => Some(STEAL_PROMPT),
                (Some(_), _) => Some(ENTER_PROMPT),
                (None, Some(_)) => Some(STEAL_PROMPT),
                (None, None) => None,
            }
        }
        PlayerState::Driving => (speed <= MAX_EXIT_SPEED).then_some(EXIT_PROMPT),
    }
}

/// Lazily spawns the bottom-center hint text nodes, hidden until a prompt applies.
/// The F prompt sits above the bottom edge, centered. The sprint hint sits in the
/// bottom-left corner: the on-foot character stands at bottom center, so a centered
/// hint would cover its feet.
fn spawn_prompt(commands: &mut Commands) {
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            bottom: Val::Px(56.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|parent| {
            parent.spawn((
                InteractionPrompt,
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(22.0),
                    ..default()
                },
                TextColor(Color::WHITE),
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.55)),
                Node {
                    padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                    ..default()
                },
                Visibility::Hidden,
            ));
        });
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            left: Val::Px(16.0),
            bottom: Val::Px(12.0),
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|parent| {
            parent.spawn((
                RunHint,
                Text::new(RUN_HINT),
                TextFont {
                    font_size: FontSize::Px(18.0),
                    ..default()
                },
                TextColor(Color::WHITE),
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.55)),
                Node {
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                    ..default()
                },
                Visibility::Hidden,
            ));
        });
}

/// Query for the single interaction prompt text node.
type PromptQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Text, &'static mut Visibility),
    (With<InteractionPrompt>, Without<RunHint>),
>;
/// Query for the driven car transform and its optional velocity.
type DriversQuery<'w, 's> =
    Query<'w, 's, (&'static Transform, Option<&'static Velocity>), (With<Player>, With<Car>)>;

/// Shows the F key hint for entering, stealing or exiting a car.
pub fn interaction_prompt_system(
    mut commands: Commands,
    mut prompt: PromptQuery,
    mut run_hint: Query<&mut Visibility, (With<RunHint>, Without<InteractionPrompt>)>,
    characters: Query<&Transform, (With<Player>, With<FootCharacter>)>,
    drivers: DriversQuery,
    cars: Query<(&Transform, Option<&VehicleKind>), With<Car>>,
    npcs: Query<(&Transform, Option<&VehicleKind>), With<NpcCar>>,
) {
    let Some((mut text, mut visibility)) = prompt.iter_mut().next() else {
        spawn_prompt(&mut commands);
        return;
    };

    let (prompt_text, on_foot) = if let Ok(character) = characters.single() {
        let origin = character.translation;
        let nearest_car = cars
            .iter()
            .map(|(tf, kind)| vehicle_entry_distance(origin, tf, kind.copied()))
            .min_by(f32::total_cmp);
        let nearest_npc = npcs
            .iter()
            .map(|(tf, kind)| {
                vehicle_entry_distance(
                    origin,
                    tf,
                    Some(kind.copied().unwrap_or(VehicleKind::Sedan)),
                )
            })
            .min_by(f32::total_cmp);
        (
            prompt_for(PlayerState::OnFoot, nearest_car, nearest_npc, 0.0),
            true,
        )
    } else if let Ok((_, velocity)) = drivers.single() {
        let speed = velocity.map_or(0.0, |v| v.linear.xz().length());
        (prompt_for(PlayerState::Driving, None, None, speed), false)
    } else {
        (None, false)
    };

    let desired_visibility = if prompt_text.is_some() {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if *visibility != desired_visibility {
        *visibility = desired_visibility;
    }
    if let Some(prompt_text) = prompt_text {
        if text.0 != prompt_text {
            text.0 = prompt_text.to_string();
        }
    }
    let run_visibility = if on_foot {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if let Ok(mut run_visibility_state) = run_hint.single_mut() {
        if *run_visibility_state != run_visibility {
            *run_visibility_state = run_visibility;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_foot_without_nearby_cars_shows_nothing() {
        assert_eq!(prompt_for(PlayerState::OnFoot, None, None, 0.0), None);
    }

    #[test]
    fn on_foot_near_physical_car_prompts_enter() {
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(2.0), None, 0.0),
            Some("[F] Enter car")
        );
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(ENTER_RANGE), None, 0.0),
            Some("[F] Enter car")
        );
    }

    #[test]
    fn on_foot_near_npc_car_prompts_steal() {
        assert_eq!(
            prompt_for(PlayerState::OnFoot, None, Some(1.5), 0.0),
            Some("[F] Steal car")
        );
        assert_eq!(
            prompt_for(PlayerState::OnFoot, None, Some(ENTER_RANGE), 0.0),
            Some("[F] Steal car")
        );
    }

    #[test]
    fn on_foot_picks_nearest_and_prefers_physical_car_on_ties() {
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(1.0), Some(2.0), 0.0),
            Some("[F] Enter car")
        );
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(2.0), Some(1.0), 0.0),
            Some("[F] Steal car")
        );
        // Tie: the physical car wins, same as the entry rule.
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(2.0), Some(2.0), 0.0),
            Some("[F] Enter car")
        );
    }

    #[test]
    fn on_foot_ignores_cars_outside_enter_range() {
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(ENTER_RANGE + 0.01), None, 0.0),
            None
        );
        assert_eq!(
            prompt_for(PlayerState::OnFoot, None, Some(ENTER_RANGE + 0.01), 0.0),
            None
        );
        // An out-of-range NPC does not hide a nearby physical car, and vice versa.
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(1.0), Some(ENTER_RANGE + 1.0), 0.0),
            Some("[F] Enter car")
        );
        assert_eq!(
            prompt_for(PlayerState::OnFoot, Some(ENTER_RANGE + 1.0), Some(1.0), 0.0),
            Some("[F] Steal car")
        );
    }

    #[test]
    fn driving_prompts_exit_only_at_or_below_max_exit_speed() {
        assert_eq!(
            prompt_for(PlayerState::Driving, None, None, 0.0),
            Some("[F] Exit car")
        );
        assert_eq!(
            prompt_for(PlayerState::Driving, None, None, MAX_EXIT_SPEED),
            Some("[F] Exit car")
        );
        assert_eq!(
            prompt_for(PlayerState::Driving, None, None, MAX_EXIT_SPEED + 0.01),
            None
        );
        // While driving, nearby car distances never turn the hint into enter/steal.
        assert_eq!(
            prompt_for(PlayerState::Driving, Some(0.5), Some(0.5), 1.0),
            Some("[F] Exit car")
        );
        assert_eq!(
            prompt_for(
                PlayerState::Driving,
                Some(0.5),
                Some(0.5),
                MAX_EXIT_SPEED + 0.01
            ),
            None
        );
    }

    /// Prompt and run-hint texts with their visibility.
    type UiTexts = (Option<(String, Visibility)>, Option<(String, Visibility)>);

    fn ui_texts(app: &mut App) -> UiTexts {
        let world = app.world_mut();
        let mut prompt_q = world.query_filtered::<(&Text, &Visibility), With<InteractionPrompt>>();
        let prompt = prompt_q.iter(world).next().map(|(t, v)| (t.0.clone(), *v));
        let mut run_q = world.query_filtered::<(&Text, &Visibility), With<RunHint>>();
        let run = run_q.iter(world).next().map(|(t, v)| (t.0.clone(), *v));
        (prompt, run)
    }

    #[test]
    fn run_hint_is_visible_only_on_foot() {
        let mut app = App::new();
        app.add_systems(Update, interaction_prompt_system);
        app.update(); // spawns hidden hint nodes
        app.update();

        // On foot: the sprint hint shows even with no car nearby.
        let character = app
            .world_mut()
            .spawn((Player, FootCharacter, Transform::from_xyz(0., 0.9, 0.)))
            .id();
        app.update();
        let (prompt, run) = ui_texts(&mut app);
        assert_eq!(
            run,
            Some(("[Shift] Run  [Space] Jump".to_string(), Visibility::Visible))
        );
        assert_eq!(prompt.map(|(_, v)| v), Some(Visibility::Hidden));

        // Near a car both hints are shown as separate nodes.
        let car_tf = Transform::from_xyz(1.5, 0.47, 0.);
        app.world_mut().spawn((Car::new(car_tf), car_tf));
        app.update();
        let (prompt, run) = ui_texts(&mut app);
        assert_eq!(
            prompt,
            Some(("[F] Enter car".to_string(), Visibility::Visible))
        );
        assert_eq!(
            run,
            Some(("[Shift] Run  [Space] Jump".to_string(), Visibility::Visible))
        );

        // Driving: the sprint hint hides while the exit prompt shows.
        app.world_mut().entity_mut(character).despawn();
        let car_tf = Transform::from_xyz(0., 0.47, 0.);
        app.world_mut().spawn((Car::new(car_tf), car_tf, Player));
        app.update();
        let (prompt, run) = ui_texts(&mut app);
        assert_eq!(
            run,
            Some(("[Shift] Run  [Space] Jump".to_string(), Visibility::Hidden))
        );
        assert_eq!(
            prompt,
            Some(("[F] Exit car".to_string(), Visibility::Visible))
        );
    }
}
