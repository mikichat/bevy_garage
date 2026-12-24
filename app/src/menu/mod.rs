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

