// 시작 메뉴와 방 화면 플러그인: 상태 기계, 입력 차단, 네트워크 실행, 화면을 순서대로 묶는다
pub mod flow;
mod gate;
mod net;
mod notice;
mod rules;
pub mod ui;

pub use net::Network;
pub use ui::{Drafts, UiRequest};

use crate::files;
use bevy::{input::InputSystems, prelude::*};
use flow::Flow;
use gate::gate_game_input;
use net::menu_flow_system;
use ui::{
    load_korean_font, load_saved_nickname, on_menu_button, rebuild_menu, spawn_hud, sync_drafts,
    update_hud, update_start_controls, update_start_status, DataDir, KoreanFont,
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
                    (update_start_controls, update_start_status, update_hud)
                        .in_set(MenuSet::Controls),
                ),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update::{InstallUpdate, UpdateStatus};
    use bevy::camera::NormalizedRenderTarget;
    use bevy::picking::{
        backend::HitData,
        events::{Pointer, PointerClick, PointerPress, PointerRelease},
        pointer::{Location, PointerButton, PointerId},
    };
    use bevy::window::WindowCloseRequested;
    use bevy_garage_net_client::{NetCommand, NetStatus};
    use bevy_garage_p2p::RoomCode;
    use flow::{Role, Screen, Step};
    use ui::{MenuButton, UpdateSlot};

    /// The menu systems wired the way the plugin wires them, without the rest of the game.
    fn menu_app(screen: Screen, role: Role) -> App {
        let mut app = App::new();
        app.init_resource::<Menu>()
            .init_resource::<Drafts>()
            .init_resource::<KoreanFont>()
            .init_resource::<NetStatus>()
            .init_resource::<UpdateStatus>()
            .insert_resource(DataDir(None))
            .insert_non_send(Network::default())
            .add_message::<UiRequest>()
            .add_message::<NetCommand>()
            .add_message::<WindowCloseRequested>()
            .add_message::<InstallUpdate>()
            .add_systems(
                Update,
                (
                    net::menu_flow_system,
                    ui::rebuild_menu,
                    ui::update_start_controls,
                    ui::update_start_status,
                    ui::update_hud,
                )
                    .chain(),
            );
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

    fn visible_update_texts(app: &mut App) -> Vec<String> {
        let mut query = app
            .world_mut()
            .query_filtered::<(&Text, &Node), With<UpdateSlot>>();
        let mut texts: Vec<String> = query
            .iter(app.world())
            .filter(|(_, node)| node.display != Display::None)
            .map(|(text, _)| text.0.clone())
            .collect();
        texts.sort();
        texts
    }

    fn install_button_shown(app: &mut App) -> bool {
        let button = button_of(app, MenuButton::InstallUpdate);
        app.world()
            .get::<Node>(button)
            .is_some_and(|node| node.display != Display::None)
    }

    fn update_slot_ticks(app: &mut App) -> Vec<(Entity, u32, Option<u32>)> {
        let mut query = app.world_mut().query_filtered::<Entity, With<UpdateSlot>>();
        let mut entities: Vec<Entity> = query.iter(app.world()).collect();
        entities.sort();
        entities
            .into_iter()
            .map(|entity| {
                let entity_ref = app.world().entity(entity);
                let node = entity_ref
                    .get_ref::<Node>()
                    .expect("update slot has a node")
                    .last_changed()
                    .get();
                let text = entity_ref
                    .get_ref::<Text>()
                    .map(|text| text.last_changed().get());
                (entity, node, text)
            })
            .collect()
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

    #[test]
    fn update_status_none_shows_nothing_on_the_start_screen() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        app.update();
        assert!(visible_update_texts(&mut app).is_empty());
        assert!(!install_button_shown(&mut app));
        let mut query = app.world_mut().query_filtered::<&Node, With<UpdateSlot>>();
        assert!(query
            .iter(app.world())
            .all(|node| node.display == Display::None));
    }

    #[test]
    fn update_status_shows_its_words_and_install_button() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        app.update();
        let cases: Vec<(UpdateStatus, Vec<&str>, bool)> = vec![
            (
                UpdateStatus::Downloading {
                    version: "0.1.2".to_string(),
                    percent: 37,
                },
                vec!["새 버전(0.1.2)을 받는 중입니다. 37%"],
                false,
            ),
            (
                UpdateStatus::Ready {
                    version: "0.1.2".to_string(),
                },
                vec![
                    "0.1.2 버전으로 업데이트",
                    "게임이 닫히고 설치가 끝나면 다시 켜집니다.",
                ],
                true,
            ),
            (
                UpdateStatus::InstallFailed {
                    version: "0.1.2".to_string(),
                },
                vec!["업데이트하지 못했습니다. 게임을 다시 켜 주세요."],
                false,
            ),
            (UpdateStatus::None, vec![], false),
        ];
        for (status, mut expected, shows_install) in cases {
            *app.world_mut().resource_mut::<UpdateStatus>() = status;
            app.update();
            expected.sort();
            assert_eq!(visible_update_texts(&mut app), expected);
            assert_eq!(install_button_shown(&mut app), shows_install);
        }
    }

    #[test]
    fn update_status_changes_keep_the_start_menu_entities() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        app.update();
        let field = {
            let mut query = app
                .world_mut()
                .query_filtered::<Entity, With<ui::NicknameField>>();
            query.iter(app.world()).next().expect("one nickname field")
        };
        let buttons = button_entities(&mut app);
        let statuses = vec![
            UpdateStatus::Downloading {
                version: "0.1.2".to_string(),
                percent: 37,
            },
            UpdateStatus::Downloading {
                version: "0.1.2".to_string(),
                percent: 38,
            },
            UpdateStatus::Ready {
                version: "0.1.2".to_string(),
            },
            UpdateStatus::InstallFailed {
                version: "0.1.2".to_string(),
            },
            UpdateStatus::None,
            UpdateStatus::Ready {
                version: "0.1.3".to_string(),
            },
        ];
        for status in statuses {
            *app.world_mut().resource_mut::<UpdateStatus>() = status;
            app.update();
            let current_field = {
                let mut query = app
                    .world_mut()
                    .query_filtered::<Entity, With<ui::NicknameField>>();
                query.iter(app.world()).next().expect("one nickname field")
            };
            assert_eq!(current_field, field);
            assert_eq!(button_entities(&mut app), buttons);
        }
    }

    #[test]
    fn install_button_sends_one_install_update_with_empty_nickname() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        app.add_plugins(bevy::ui_widgets::ButtonPlugin)
            .add_observer(ui::on_menu_button);
        *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Ready {
            version: "0.1.2".to_string(),
        };
        app.update();
        assert!(app.world().resource::<Drafts>().nickname.is_empty());
        let install = button_of(&mut app, MenuButton::InstallUpdate);
        assert!(app
            .world()
            .get::<bevy::ui::InteractionDisabled>(install)
            .is_none());

        press(&mut app, install);
        app.update();
        click_and_release(&mut app, install);
        app.update();

        let installs: Vec<InstallUpdate> = app
            .world_mut()
            .resource_mut::<Messages<InstallUpdate>>()
            .drain()
            .collect();
        assert_eq!(installs.len(), 1);
        let requests: Vec<UiRequest> = app
            .world_mut()
            .resource_mut::<Messages<UiRequest>>()
            .drain()
            .collect();
        assert!(requests.is_empty());
    }

    #[test]
    fn update_controls_are_absent_outside_the_start_screen() {
        let screens = [
            (Screen::Join, Role::Guest),
            (Screen::Connecting(Step::Finding), Role::Guest),
            (Screen::Room, Role::Host),
            (Screen::Paused, Role::Host),
            (Screen::Playing, Role::Host),
        ];
        for (screen, role) in screens {
            let mut app = menu_app(screen, role);
            *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Ready {
                version: "0.1.2".to_string(),
            };
            app.update();
            let mut query = app.world_mut().query_filtered::<Entity, With<UpdateSlot>>();
            assert_eq!(query.iter(app.world()).count(), 0, "{screen:?}");
        }

        let mut app = menu_app(Screen::Start, Role::Solo);
        *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Ready {
            version: "0.1.2".to_string(),
        };
        app.update();
        assert!(install_button_shown(&mut app));
        app.world_mut().resource_mut::<Menu>().0.show(
            Screen::Room,
            Role::Host,
            1,
            Some(RoomCode::generate()),
        );
        app.update();
        let mut query = app.world_mut().query_filtered::<Entity, With<UpdateSlot>>();
        assert_eq!(query.iter(app.world()).count(), 0);
    }

    #[test]
    fn a_rebuilt_start_screen_shows_the_current_update_status() {
        let mut app = menu_app(Screen::Room, Role::Host);
        *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Downloading {
            version: "0.1.2".to_string(),
            percent: 37,
        };
        app.update();
        app.world_mut().resource_mut::<Menu>().0.show(
            Screen::Start,
            Role::Solo,
            1,
            Some(RoomCode::generate()),
        );
        app.update();
        assert_eq!(
            visible_update_texts(&mut app),
            vec!["새 버전(0.1.2)을 받는 중입니다. 37%"]
        );
    }

    #[test]
    fn an_equal_update_status_does_not_change_any_update_component() {
        let mut app = menu_app(Screen::Start, Role::Solo);
        *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Ready {
            version: "0.1.2".to_string(),
        };
        app.update();
        let before = update_slot_ticks(&mut app);
        app.update();
        assert_eq!(update_slot_ticks(&mut app), before);
        *app.world_mut().resource_mut::<UpdateStatus>() = UpdateStatus::Ready {
            version: "0.1.2".to_string(),
        };
        app.update();
        assert_eq!(update_slot_ticks(&mut app), before);
    }
}
