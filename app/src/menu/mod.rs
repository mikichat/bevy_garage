// 시작 메뉴와 방 화면 플러그인: 상태 기계, 입력 차단, 네트워크 실행, 화면을 순서대로 묶는다
pub mod flow;
mod gate;
mod net;
mod notice;
mod rules;
mod ui;

pub use net::Network;
pub use ui::{Drafts, UiRequest};

use crate::files;
use bevy::{input::InputSystems, prelude::*};
use flow::Flow;
use gate::gate_game_input;
use net::menu_flow_system;
use ui::{
    load_korean_font, load_saved_nickname, on_menu_button, rebuild_menu, spawn_hud, sync_drafts,
    update_hud, update_start_controls, DataDir, KoreanFont,
};

/// The flow state, held as a resource so every system reads the same screen.
#[derive(Resource, Default)]
pub struct Menu(pub Flow);

/// Ordering of the menu's `Update` work. Drafts first, then flow, then drawing.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MenuSet {
    Drafts,
    Flow,
    Build,
    Controls,
}

pub struct MenuPlugin;

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Menu>()
            .init_resource::<Drafts>()
            .init_resource::<KoreanFont>()
            .insert_resource(DataDir(files::data_dir()))
            .insert_non_send(Network::default())
            .add_message::<UiRequest>()
            .add_observer(on_menu_button)
            .add_systems(
                Startup,
                (load_korean_font, spawn_hud, load_saved_nickname).chain(),
            )
            // Input is cleared before any game system reads it, while a menu is open.
            .add_systems(PreUpdate, gate_game_input.after(InputSystems))
            .configure_sets(
                Update,
                (
                    MenuSet::Drafts,
                    MenuSet::Flow,
                    MenuSet::Build,
                    MenuSet::Controls,
                )
                    .chain(),
            )
            .add_systems(
                Update,
                (
                    sync_drafts.in_set(MenuSet::Drafts),
                    menu_flow_system.in_set(MenuSet::Flow),
                    rebuild_menu.in_set(MenuSet::Build),
                    (update_start_controls, update_hud).in_set(MenuSet::Controls),
                ),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::NormalizedRenderTarget;
    use bevy::picking::{
        backend::HitData,
        events::{Pointer, PointerClick, PointerPress, PointerRelease},
        pointer::{Location, PointerButton, PointerId},
    };
    use bevy::window::WindowCloseRequested;
    use bevy_garage_net_client::{NetCommand, NetStatus};
    use bevy_garage_p2p::RoomCode;
    use flow::{Role, Screen};
    use ui::MenuButton;

    /// The menu systems wired the way the plugin wires them, without the rest of the game.
    fn menu_app(screen: Screen, role: Role) -> App {
        let mut app = App::new();
        app.init_resource::<Menu>()
            .init_resource::<Drafts>()
            .init_resource::<KoreanFont>()
            .init_resource::<NetStatus>()
            .insert_resource(DataDir(None))
            .insert_non_send(Network::default())
            .add_message::<UiRequest>()
            .add_message::<NetCommand>()
            .add_message::<WindowCloseRequested>()
            .add_systems(Update, (net::menu_flow_system, ui::rebuild_menu).chain());
        app.world_mut()
            .resource_mut::<Menu>()
            .0
            .show(screen, role, 1, Some(RoomCode::generate()));
        app
    }

    fn button_entities(app: &mut App) -> Vec<Entity> {
        let mut query = app.world_mut().query_filtered::<Entity, With<MenuButton>>();
        let mut entities: Vec<Entity> = query.iter(app.world()).collect();
        entities.sort();
        entities
    }

    /// Runs frames where the network keeps rewriting `NetStatus` and the player count
    /// changes. Buttons must stay the same entities, or a press and its release would
    /// land on different buttons.
    fn assert_buttons_stable(screen: Screen, role: Role) {
        let mut app = menu_app(screen, role);
        app.update();
        let first = button_entities(&mut app);
        assert!(!first.is_empty(), "{screen:?} shows no buttons");
        for frame in 0..10 {
            // net_client writes the status every frame once welcomed.
            *app.world_mut().resource_mut::<NetStatus>() = NetStatus::Connected {
                players: 2 + frame % 3,
            };
            if frame % 2 == 1 {
                let count = 2 + frame % 4;
                app.world_mut()
                    .resource_mut::<Menu>()
                    .0
                    .step(flow::Event::Players(count));
            }
            app.update();
            assert_eq!(button_entities(&mut app), first, "{screen:?} frame {frame}");
        }
    }

    /// Pointer events the way bevy_picking sends them: a press on the button, then a
    /// click and a release on the same button, which may be frames later.
    fn press(app: &mut App, entity: Entity) {
        let pointer = pointer_at();
        app.world_mut().trigger(PointerPress {
            entity,
            pointer,
            button: PointerButton::Primary,
            hit: hit(),
            count: 1,
        });
    }

    fn click_and_release(app: &mut App, entity: Entity) {
        let pointer = pointer_at();
        app.world_mut().trigger(PointerClick {
            entity,
            pointer: pointer.clone(),
            button: PointerButton::Primary,
            hit: hit(),
            duration: std::time::Duration::from_millis(80),
            count: 1,
        });
        app.world_mut().trigger(PointerRelease {
            entity,
            pointer,
            button: PointerButton::Primary,
            hit: hit(),
        });
    }

    fn pointer_at() -> Pointer {
        Pointer::new(
            PointerId::Mouse,
            Location {
                target: NormalizedRenderTarget::None {
                    width: 1280,
                    height: 720,
                },
                position: Vec2::new(10.0, 10.0),
            },
        )
    }

    fn hit() -> HitData {
        HitData {
            camera: Entity::PLACEHOLDER,
            depth: 0.0,
            position: None,
            normal: None,
            extra: None,
        }
    }

    fn button_of(app: &mut App, wanted: MenuButton) -> Entity {
        let mut query = app.world_mut().query::<(Entity, &MenuButton)>();
        query
            .iter(app.world())
            .find(|(_, button)| **button == wanted)
            .map(|(entity, _)| entity)
            .expect("button is on screen")
    }

    #[test]
    fn tool_written_nickname_reaches_the_field() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        app.update();
        app.world_mut()
            .resource_mut::<Drafts>()
            .write_from_tool("차고지기", "");
        app.update();
        let mut query = app
            .world_mut()
            .query_filtered::<&bevy::text::EditableText, With<ui::NicknameField>>();
        let field = query.single(app.world()).expect("one nickname field");
        assert_eq!(field.value().to_string(), "차고지기");
    }

    #[test]
    fn press_then_click_and_release_in_later_frames_still_activates() {
        let mut app = menu_app(Screen::Room, Role::Host);
        app.add_plugins(bevy::ui_widgets::ButtonPlugin)
            .add_observer(ui::on_menu_button);
        app.update();
        let start = button_of(&mut app, MenuButton::StartGame);

        press(&mut app, start);
        // The network rewrites its status while the button is held.
        *app.world_mut().resource_mut::<NetStatus>() = NetStatus::Connected { players: 2 };
        app.update();
        *app.world_mut().resource_mut::<NetStatus>() = NetStatus::Connected { players: 3 };
        app.update();
        click_and_release(&mut app, start);
        app.update();

        let requests: Vec<UiRequest> = app
            .world_mut()
            .resource_mut::<Messages<UiRequest>>()
            .drain()
            .collect();
        assert!(
            requests
                .iter()
                .any(|request| request.0 == flow::Event::StartGame),
            "no StartGame request after press, click and release"
        );
    }

    /// Clicks the text field, then types. A click on an entity that cannot take focus clears
    /// the focus, and the typed keys are lost.
    #[test]
    fn clicked_fields_take_keyboard_focus() {
        use bevy::input_focus::{pointer_focus::PointerFocusPlugin, InputFocus, InputFocusPlugin};

        for screen in [Screen::Start, Screen::Join] {
            let mut app = menu_app(screen, Role::Solo);
            app.add_plugins((InputFocusPlugin, PointerFocusPlugin));
            app.world_mut()
                .spawn((Window::default(), bevy::window::PrimaryWindow));
            app.update();
            let mut query = app
                .world_mut()
                .query_filtered::<Entity, With<bevy::ui_widgets::TextInput>>();
            let fields: Vec<Entity> = query.iter(app.world()).collect();
            assert!(!fields.is_empty(), "{screen:?} shows no text field");
            for field in fields {
                press(&mut app, field);
                app.update();
                assert_eq!(
                    app.world().resource::<InputFocus>().get(),
                    Some(field),
                    "{screen:?}"
                );
            }
        }
    }

    /// Without the `ui_picking` feature this does not compile. In that case real mouse clicks
    /// reach the window only, never a menu button or a text field.
    #[test]
    fn ui_receives_mouse_clicks() {
        use bevy::ui::picking_backend::{UiPickingPlugin, UiPickingSettings};

        let mut app = App::new();
        app.add_plugins(UiPickingPlugin);
        assert!(app.world().contains_resource::<UiPickingSettings>());
    }

    #[test]
    fn room_buttons_stay_while_status_and_players_change() {
        assert_buttons_stable(Screen::Room, Role::Host);
    }

    #[test]
    fn pause_buttons_stay_while_status_and_players_change() {
        assert_buttons_stable(Screen::Paused, Role::Host);
        assert_buttons_stable(Screen::Paused, Role::Guest);
    }
}
