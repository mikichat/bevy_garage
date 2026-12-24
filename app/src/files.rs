// 설치 폴더의 assets 위치와 %LOCALAPPDATA%\BevyGarage의 닉네임 파일을 다룬다
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

/// Longest nickname kept on disk, in characters.
const NICKNAME_MAX_CHARS: usize = 24;
const NICKNAME_FILE: &str = "nickname.txt";

/// `%LOCALAPPDATA%\BevyGarage`, or `None` when Windows does not set the variable.
pub fn data_dir() -> Option<PathBuf> {
    env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("BevyGarage"))
}

/// The `assets` folder next to the executable. Bevy's own lookup would use
/// `CARGO_MANIFEST_DIR` under cargo, so the path is set explicitly. A debug run without
/// that folder (`cargo run`) uses the repository's `assets`; the release build never
/// refers to the development folder.
pub fn asset_dir() -> PathBuf {
    let beside_exe = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("assets")))
        .unwrap_or_else(|| PathBuf::from("assets"));
    #[cfg(debug_assertions)]
    if !beside_exe.is_dir() {
        return Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("assets");
    }
    beside_exe
}

/// The saved nickname, or an empty string when there is none.
pub fn load_nickname(dir: &Path) -> String {
    fs::read_to_string(dir.join(NICKNAME_FILE))
        .map(|text| text.trim().chars().take(NICKNAME_MAX_CHARS).collect())
        .unwrap_or_default()
}

pub fn save_nickname(dir: &Path, name: &str) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join(NICKNAME_FILE), name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("bevy_garage_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn missing_file_gives_empty_nickname() {
        let dir = temp_dir("missing");
        assert_eq!(load_nickname(&dir), "");
    }

    #[test]
    fn nickname_round_trips_korean_text() {
        let dir = temp_dir("roundtrip");
        save_nickname(&dir, "차고지기").unwrap();
        assert_eq!(load_nickname(&dir), "차고지기");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loaded_nickname_is_trimmed_and_capped() {
        let dir = temp_dir("capped");
        let long = format!("  {}  ", "가".repeat(30));
        save_nickname(&dir, &long).unwrap();
        assert_eq!(load_nickname(&dir), "가".repeat(NICKNAME_MAX_CHARS));
        let _ = fs::remove_dir_all(&dir);
    }
}
