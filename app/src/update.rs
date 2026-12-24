// GitHub Releases에서 새 판을 찾아 받고, 해시를 확인한 뒤 설치 프로그램을 실행한다
use bevy::prelude::*;

/// What the start menu shows about updates.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub enum UpdateStatus {
    /// No newer version, not checked yet, or the check failed (the log has the reason).
    #[default]
    None,
    Downloading {
        version: String,
        percent: u8,
    },
    /// The installer is on disk and its SHA-256 matches.
    Ready {
        version: String,
    },
    /// The player pressed the button, but the installer did not start.
    InstallFailed {
        version: String,
    },
}

/// Sent by the start menu. Starts the downloaded installer and closes the game.
#[derive(Message, Clone, Copy, Debug)]
pub struct InstallUpdate;

pub struct UpdatePlugin;

impl Plugin for UpdatePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UpdateStatus>()
            .add_message::<InstallUpdate>();
    }
}
