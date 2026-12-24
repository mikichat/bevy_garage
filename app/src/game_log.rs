// 콘솔이 없는 배포판에서도 로그와 패닉을 %LOCALAPPDATA%\BevyGarage\game.log에 남긴다
use crate::files;
use bevy::log::{tracing_subscriber, BoxedLayer};
use bevy::prelude::*;
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::Mutex,
};

const LOG_FILE: &str = "game.log";

fn log_path() -> Option<PathBuf> {
    files::data_dir().map(|dir| dir.join(LOG_FILE))
}

/// Creates `game.log` fresh for this run, so each run starts with an empty file.
/// Used as `LogPlugin::custom_layer`; the default console output stays as it is.
pub fn log_file_layer(_app: &mut App) -> Option<BoxedLayer> {
    let path = log_path()?;
    let dir = path.parent()?;
    fs::create_dir_all(dir).ok()?;
    let file = File::create(&path).ok()?;
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(Mutex::new(file));
    Some(Box::new(layer))
}

/// Appends every panic message to `game.log` before the default hook runs.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if let Some(path) = log_path() {
            if let Ok(mut file) = OpenOptions::new().append(true).create(true).open(path) {
                let _ = writeln!(file, "PANIC: {info}");
            }
        }
        previous(info);
    }));
}
