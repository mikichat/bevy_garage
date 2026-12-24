// 메뉴가 열린 동안 게임 쪽 키보드·마우스 입력을 한 곳에서 비우고, Esc로 메뉴를 여닫는다
use super::{
    flow::{Event, Screen},
    ui::UiRequest,
    Menu,
};
use bevy::{
    ecs::message::Messages,
    input::mouse::{MouseMotion, MouseWheel},
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

/// Runs in `PreUpdate` after input is read, so the game's `Update` systems see empty input.
/// Escape is read here too, before it is cleared, and turned into a menu request.
pub fn gate_game_input(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut buttons: ResMut<ButtonInput<MouseButton>>,
    mut motion: ResMut<Messages<MouseMotion>>,
    mut wheel: ResMut<Messages<MouseWheel>>,
    menu: Res<Menu>,
    mut requests: MessageWriter<UiRequest>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        match menu.0.screen {
            Screen::Playing => {
                requests.write(UiRequest(Event::Pause));
            }
            Screen::Paused => {
                requests.write(UiRequest(Event::Resume));
            }
            _ => {}
        }
    }
    if menu.0.screen == Screen::Playing {
        return;
    }
    keys.reset_all();
    buttons.reset_all();
    motion.clear();
    wheel.clear();
    // The game locks and hides the cursor on a click or Escape. While a menu is shown, the
    // pointer must stay free to press menu buttons.
    for mut options in &mut cursor {
        if !options.visible {
            options.visible = true;
        }
        if !matches!(options.grab_mode, CursorGrabMode::None) {
            options.grab_mode = CursorGrabMode::None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::flow::{Flow, Role};
    use super::*;

    fn gate_app(screen: Screen) -> App {
        let mut app = App::new();
        let mut flow = Flow::new();
        flow.show(screen, Role::Solo, 0, None);
        app.insert_resource(Menu(flow))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<Messages<MouseMotion>>()
            .init_resource::<Messages<MouseWheel>>()
            .add_message::<UiRequest>()
            .add_systems(PreUpdate, gate_game_input);
        app
    }

    fn pressed_drive_keys(app: &mut App) {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        for key in [
            KeyCode::KeyW,
            KeyCode::KeyA,
            KeyCode::KeyS,
            KeyCode::KeyD,
            KeyCode::KeyF,
            KeyCode::KeyR,
        ] {
            keys.press(key);
        }
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.world_mut()
            .resource_mut::<Messages<MouseMotion>>()
            .write(MouseMotion {
                delta: Vec2::new(5.0, 0.0),
            });
    }

    #[test]
    fn menu_screens_clear_driving_keys_and_mouse() {
        for screen in [Screen::Start, Screen::Join, Screen::Room, Screen::Paused] {
            let mut app = gate_app(screen);
            pressed_drive_keys(&mut app);
            app.update();
            let keys = app.world().resource::<ButtonInput<KeyCode>>();
            assert!(!keys.just_pressed(KeyCode::KeyW), "{screen:?}");
            assert!(!keys.pressed(KeyCode::KeyR), "{screen:?}");
            let buttons = app.world().resource::<ButtonInput<MouseButton>>();
            assert!(!buttons.just_pressed(MouseButton::Left), "{screen:?}");
        }
    }

    #[test]
    fn playing_keeps_input_for_the_game() {
        let mut app = gate_app(Screen::Playing);
        pressed_drive_keys(&mut app);
        app.update();
        let keys = app.world().resource::<ButtonInput<KeyCode>>();
        assert!(keys.just_pressed(KeyCode::KeyW));
    }

    #[test]
    fn escape_opens_and_closes_the_pause_menu() {
        let mut app = gate_app(Screen::Playing);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        let requests: Vec<UiRequest> = app
            .world_mut()
            .resource_mut::<Messages<UiRequest>>()
            .drain()
            .collect();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0, Event::Pause);

        let mut app = gate_app(Screen::Start);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        let requests: Vec<UiRequest> = app
            .world_mut()
            .resource_mut::<Messages<UiRequest>>()
            .drain()
            .collect();
        assert!(requests.is_empty());
    }
}
