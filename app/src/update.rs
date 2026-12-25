// GitHub Releases에서 새 판을 찾아 받고, 해시를 확인한 뒤 설치 프로그램을 실행한다
use bevy::{log::warn, prelude::*};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        mpsc::{self, Receiver, Sender},
        Mutex,
    },
    thread,
    time::Duration,
};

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
            .init_resource::<PendingInstaller>()
            .add_message::<InstallUpdate>()
            .add_systems(Startup, start_update_check)
            .add_systems(Update, (apply_update_events, handle_install_update).chain());
    }
}

const RELEASES_URL: &str = "https://api.github.com/repos/mikichat/bevy_garage/releases?per_page=30";
const DOWNLOAD_URL_PREFIX: &str = "https://github.com/mikichat/bevy_garage/releases/download/";
const USER_AGENT: &str = "BevyGarage-Updater";
const INSTALLER_PREFIX: &str = "BevyGarage-Setup-";
const MAX_INSTALLER_BYTES: u64 = 300 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_REDIRECTS: usize = 10;

/// One message from the update thread to the Bevy world.
enum UpdateEvent {
    Status(UpdateStatus),
    Ready(ReadyUpdate),
}

/// A verified installer on disk, kept so InstallUpdate can check it again.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ReadyUpdate {
    version: String,
    path: PathBuf,
    sha256: [u8; 32],
}

#[derive(Resource)]
struct UpdateChannel(Mutex<Receiver<UpdateEvent>>);

#[derive(Resource, Default)]
struct PendingInstaller(Option<ReadyUpdate>);

struct UpdateJob {
    feed_url: String,
    allow_any_download_url: bool,
}

/// Starts the one update check the game ever runs.
fn start_update_check(mut commands: Commands) {
    let Some(job) = update_job() else {
        return;
    };
    let Some(data_dir) = crate::files::data_dir() else {
        warn!("update check failed: no data directory");
        return;
    };
    let UpdateJob {
        feed_url,
        allow_any_download_url,
    } = job;
    let update_dir = data_dir.join("update");
    let (sender, receiver) = mpsc::channel();
    let spawned = thread::Builder::new()
        .name("bevy-garage-update".to_string())
        .spawn(move || run_update_worker(feed_url, update_dir, allow_any_download_url, sender));
    match spawned {
        Ok(_handle) => {
            commands.insert_resource(UpdateChannel(Mutex::new(receiver)));
        }
        Err(error) => warn!("update check failed: cannot start the thread: {error}"),
    }
}

/// A debug run may point the updater at a local test server.
#[cfg(debug_assertions)]
fn debug_update_feed() -> Option<String> {
    std::env::var("BEVY_GARAGE_UPDATE_FEED")
        .ok()
        .filter(|value| !value.is_empty())
}

fn update_job() -> Option<UpdateJob> {
    #[cfg(debug_assertions)]
    if let Some(feed_url) = debug_update_feed() {
        return Some(UpdateJob {
            feed_url,
            allow_any_download_url: true,
        });
    }
    if !installed_game() {
        return None;
    }
    Some(UpdateJob {
        feed_url: RELEASES_URL.to_string(),
        allow_any_download_url: false,
    })
}

/// Installed builds carry the Inno Setup uninstaller beside the executable.
fn installed_game() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("unins000.exe").is_file()))
        .unwrap_or(false)
}

/// Reads the update thread's channel and applies what arrived.
fn apply_update_events(
    channel: Option<Res<UpdateChannel>>,
    mut status: ResMut<UpdateStatus>,
    mut installer: ResMut<PendingInstaller>,
) {
    let Some(channel) = channel else {
        return;
    };
    let Ok(receiver) = channel.0.lock() else {
        return;
    };
    while let Ok(event) = receiver.try_recv() {
        match event {
            UpdateEvent::Status(next) => {
                installer.0 = None;
                status.set_if_neq(next);
            }
            UpdateEvent::Ready(ready) => {
                let version = ready.version.clone();
                installer.0 = Some(ready);
                status.set_if_neq(UpdateStatus::Ready { version });
            }
        }
    }
}

/// Runs the installer the player asked for, only while its file is still trusted.
fn handle_install_update(
    mut requests: MessageReader<InstallUpdate>,
    mut status: ResMut<UpdateStatus>,
    mut installer: ResMut<PendingInstaller>,
    mut exit: MessageWriter<AppExit>,
) {
    if requests.read().next().is_none() {
        return;
    }
    let UpdateStatus::Ready { version } = status.clone() else {
        return;
    };
    let Some(ready) = installer.0.take() else {
        return;
    };
    if ready.version != version {
        return;
    }
    if !matches!(sha256_file(&ready.path), Ok(actual) if actual == ready.sha256) {
        warn!("update not installed: the installer file changed or cannot be read");
        status.set_if_neq(UpdateStatus::InstallFailed { version });
        return;
    }
    match Command::new(&ready.path)
        .args(["/SILENT", "/NORESTART", "/RELAUNCH=1"])
        .spawn()
    {
        Ok(_child) => {
            exit.write(AppExit::Success);
        }
        Err(error) => {
            warn!("update not installed: the installer did not start: {error}");
            status.set_if_neq(UpdateStatus::InstallFailed { version });
        }
    }
}

/// One update check on its own thread, so a slow network never stops a frame.
fn run_update_worker(
    feed_url: String,
    update_dir: PathBuf,
    allow_any_download_url: bool,
    sender: Sender<UpdateEvent>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            fail_update(&sender, format!("cannot start an async runtime: {error}"));
            return;
        }
    };
    let report_sender = sender.clone();
    let mut report = move |status: UpdateStatus| {
        let _ = report_sender.send(UpdateEvent::Status(status));
    };
    let outcome = runtime.block_on(check_and_download(
        &feed_url,
        &update_dir,
        Version::current(),
        allow_any_download_url,
        &mut report,
    ));
    match outcome {
        Ok(Some(ready)) => {
            let _ = sender.send(UpdateEvent::Ready(ready));
        }
        Ok(None) => {
            let _ = sender.send(UpdateEvent::Status(UpdateStatus::None));
        }
        Err(error) => fail_update(&sender, error),
    }
}

fn fail_update(sender: &Sender<UpdateEvent>, message: String) {
    let message = message.replace(['\n', '\r'], " ");
    warn!("update check failed: {message}");
    let _ = sender.send(UpdateEvent::Status(UpdateStatus::None));
}

/// A release version, compared as three numbers rather than text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Version {
    major: u64,
    minor: u64,
    patch: u64,
}

impl Version {
    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split('.');
        let major = parse_version_part(parts.next()?)?;
        let minor = parse_version_part(parts.next()?)?;
        let patch = parse_version_part(parts.next()?)?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            major,
            minor,
            patch,
        })
    }

    fn current() -> Self {
        Self::parse(env!("CARGO_PKG_VERSION")).expect("CARGO_PKG_VERSION is X.Y.Z")
    }

    fn text(self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_version_part(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    part.parse().ok()
}

/// An update tag must look exactly like openworld-vX.Y.Z.
fn parse_release_tag(tag: &str) -> Option<Version> {
    Version::parse(tag.strip_prefix("openworld-v")?)
}

/// The chosen release's installer facts, all checked against the list.
struct UpdateChoice {
    version: Version,
    url: String,
    size: u64,
    sha256: [u8; 32],
}

/// Picks the highest real release and validates its installer asset.
fn choose_update(
    releases: &[serde_json::Value],
    current: Version,
    allow_any_download_url: bool,
) -> Result<Option<UpdateChoice>, String> {
    let mut best: Option<(Version, &serde_json::Value)> = None;
    for release in releases {
        if release
            .get("draft")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let Some(tag) = release.get("tag_name").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(version) = parse_release_tag(tag) else {
            continue;
        };
        if best.as_ref().is_some_and(|(known, _)| *known >= version) {
            continue;
        }
        best = Some((version, release));
    }

    let Some((version, release)) = best else {
        return Ok(None);
    };
    if version <= current {
        return Ok(None);
    }

    let expected_name = format!("{INSTALLER_PREFIX}{}.exe", version.text());
    let assets = release
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("release {version:?} has no assets"))?;
    let asset = assets
        .iter()
        .find(|asset| {
            asset.get("name").and_then(serde_json::Value::as_str) == Some(expected_name.as_str())
        })
        .ok_or_else(|| format!("release {} has no {expected_name}", version.text()))?;

    let digest = asset
        .get("digest")
        .and_then(serde_json::Value::as_str)
        .and_then(parse_sha256_digest)
        .ok_or_else(|| format!("release {} has no valid sha256 digest", version.text()))?;
    let url = asset
        .get("browser_download_url")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("release {} has no download address", version.text()))?;
    if !allow_any_download_url && !url.starts_with(DOWNLOAD_URL_PREFIX) {
        return Err(format!(
            "release {} has a download address outside GitHub",
            version.text()
        ));
    }
    let size = asset
        .get("size")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("release {} has no installer size", version.text()))?;
    if size == 0 || size > MAX_INSTALLER_BYTES {
        return Err(format!(
            "release {} has an installer size outside the allowed range",
            version.text()
        ));
    }
    Ok(Some(UpdateChoice {
        version,
        url: url.to_string(),
        size,
        sha256: digest,
    }))
}

fn parse_sha256_digest(text: &str) -> Option<[u8; 32]> {
    let hex = text.strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut digest = [0u8; 32];
    for (index, slot) in digest.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

/// Checks the list, then downloads, verifies, and keeps at most one installer.
async fn check_and_download(
    feed_url: &str,
    update_dir: &Path,
    current: Version,
    allow_any_download_url: bool,
    mut report: impl FnMut(UpdateStatus),
) -> Result<Option<ReadyUpdate>, String> {
    let client = build_client()?;
    let response = client
        .get(feed_url)
        .send()
        .await
        .map_err(|error| format!("cannot read the release list: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("release list answered {}", response.status()));
    }
    let body = response
        .bytes()
        .await
        .map_err(|error| format!("cannot read the release list: {error}"))?;
    let document: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|error| format!("release list is not valid JSON: {error}"))?;
    let releases = document
        .as_array()
        .ok_or_else(|| "release list is not a JSON array".to_string())?;

    let Some(choice) = choose_update(releases, current, allow_any_download_url)? else {
        cleanup_old_installers(update_dir, None)
            .map_err(|error| format!("cannot remove old installers: {error}"))?;
        return Ok(None);
    };

    let version = choice.version.text();
    let file_name = format!("{INSTALLER_PREFIX}{version}.exe");
    let final_path = update_dir.join(&file_name);
    let part_path = update_dir.join(format!("{file_name}.part"));
    fs::create_dir_all(update_dir)
        .map_err(|error| format!("cannot create the update folder: {error}"))?;
    cleanup_old_installers(update_dir, Some(&final_path))
        .map_err(|error| format!("cannot remove old installers: {error}"))?;

    if final_path.is_file() && installer_matches(&final_path, choice.size, &choice.sha256) {
        return Ok(Some(ReadyUpdate {
            version,
            path: final_path,
            sha256: choice.sha256,
        }));
    }
    if final_path.exists() {
        fs::remove_file(&final_path)
            .map_err(|error| format!("cannot remove a bad installer: {error}"))?;
    }

    report(UpdateStatus::Downloading {
        version: version.clone(),
        percent: 0,
    });
    if let Err(error) =
        download_installer(&client, &choice, &part_path, &version, &mut report).await
    {
        let _ = fs::remove_file(&part_path);
        return Err(error);
    }

    fs::rename(&part_path, &final_path)
        .map_err(|error| format!("cannot finish the installer download: {error}"))?;
    Ok(Some(ReadyUpdate {
        version,
        path: final_path,
        sha256: choice.sha256,
    }))
}

fn build_client() -> Result<reqwest::Client, String> {
    install_crypto_provider();
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .redirect(redirect_policy())
        .build()
        .map_err(|error| format!("cannot build the HTTP client: {error}"))
}

// rustls-no-provider needs a process-wide provider; iroh's TLS already uses ring.
#[allow(deprecated)]
fn install_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// Follows redirects only to HTTPS addresses, with a bounded chain.
fn redirect_policy() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() > MAX_REDIRECTS {
            attempt.error("too many redirects")
        } else if attempt.url().scheme() == "https" {
            attempt.follow()
        } else {
            attempt.error("a redirect to a non-https address is not allowed")
        }
    })
}

async fn download_installer(
    client: &reqwest::Client,
    choice: &UpdateChoice,
    part_path: &Path,
    version: &str,
    report: &mut impl FnMut(UpdateStatus),
) -> Result<(), String> {
    let mut response = client
        .get(&choice.url)
        .send()
        .await
        .map_err(|error| format!("cannot start the installer download: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("installer download answered {}", response.status()));
    }
    let mut file = File::create(part_path)
        .map_err(|error| format!("cannot create the partial installer: {error}"))?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_percent: u8 = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("cannot read the installer download: {error}"))?
    {
        downloaded = downloaded
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| "the installer size overflowed".to_string())?;
        if downloaded > choice.size {
            return Err("the installer download is larger than the release list says".to_string());
        }
        file.write_all(&chunk)
            .map_err(|error| format!("cannot write the partial installer: {error}"))?;
        hasher.update(&chunk);
        let percent = (downloaded * 100 / choice.size) as u8;
        if percent != last_percent {
            last_percent = percent;
            report(UpdateStatus::Downloading {
                version: version.to_string(),
                percent,
            });
        }
    }
    file.flush()
        .map_err(|error| format!("cannot write the partial installer: {error}"))?;
    drop(file);
    if downloaded != choice.size {
        return Err(format!(
            "the installer download ended at {downloaded} of {} bytes",
            choice.size
        ));
    }
    let digest = hasher.finalize();
    let actual: [u8; 32] = digest
        .as_slice()
        .try_into()
        .map_err(|_| "bad SHA-256 length".to_string())?;
    if actual != choice.sha256 {
        return Err("the installer SHA-256 does not match the release list".to_string());
    }
    Ok(())
}

fn installer_matches(path: &Path, size: u64, sha256: &[u8; 32]) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if metadata.len() != size {
        return false;
    }
    matches!(sha256_file(path), Ok(actual) if actual == *sha256)
}

fn sha256_file(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let digest = hasher.finalize();
    let mut result = [0u8; 32];
    result.copy_from_slice(digest.as_slice());
    Ok(result)
}

/// Deletes only old BevyGarage-Setup-*.exe and .part files in the update folder.
fn cleanup_old_installers(dir: &Path, keep: Option<&Path>) -> io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !is_installer_name(name) {
            continue;
        }
        let path = entry.path();
        if keep == Some(path.as_path()) {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn is_installer_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(INSTALLER_PREFIX) else {
        return false;
    };
    rest.ends_with(".exe") || rest.ends_with(".part")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::{
        io::{BufRead, BufReader, Write},
        net::{SocketAddr, TcpListener, TcpStream},
        sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc,
        },
    };

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "bevy_garage_update_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const TEST_DIGEST: &str =
        "sha256:0000000000000000000000000000000000000000000000000000000000000000";
    const TEST_DOWNLOAD_URL: &str = "https://github.com/mikichat/bevy_garage/releases/download/openworld-v0.1.2/BevyGarage-Setup-0.1.2.exe";

    fn asset(name: &str, url: &str, size: u64, digest: &str) -> Value {
        json!({
            "name": name,
            "browser_download_url": url,
            "size": size,
            "digest": digest,
        })
    }

    fn valid_asset(version: &str) -> Value {
        asset(
            &format!("BevyGarage-Setup-{version}.exe"),
            TEST_DOWNLOAD_URL,
            1234,
            TEST_DIGEST,
        )
    }

    fn release(tag: &str, draft: bool, prerelease: bool, assets: Vec<Value>) -> Value {
        json!({
            "tag_name": tag,
            "draft": draft,
            "prerelease": prerelease,
            "assets": assets,
        })
    }

    fn valid_release(version: &str) -> Value {
        release(
            &format!("openworld-v{version}"),
            false,
            false,
            vec![valid_asset(version)],
        )
    }

    fn choose(
        releases: &[Value],
        current: &str,
        allow_any: bool,
    ) -> Result<Option<UpdateChoice>, String> {
        choose_update(releases, Version::parse(current).unwrap(), allow_any)
    }

    #[test]
    fn chooses_the_highest_numeric_release() {
        let releases = vec![
            valid_release("0.1.9"),
            valid_release("0.1.10"),
            valid_release("0.1.2"),
        ];
        let choice = choose(&releases, "0.1.0", false).unwrap().unwrap();
        assert_eq!(choice.version.text(), "0.1.10");
    }

    #[test]
    fn version_order_is_numeric_not_textual() {
        assert!(Version::parse("0.1.10").unwrap() > Version::parse("0.1.9").unwrap());
        assert!(Version::parse("0.2.0").unwrap() > Version::parse("0.1.99").unwrap());
        assert_eq!(
            parse_release_tag("openworld-v1.2.3"),
            Version::parse("1.2.3")
        );
    }

    #[test]
    fn skips_drafts_and_includes_prereleases() {
        let releases = vec![
            release("openworld-v9.9.9", true, false, vec![valid_asset("9.9.9")]),
            release("openworld-v0.1.3", false, true, vec![valid_asset("0.1.3")]),
        ];
        let choice = choose(&releases, "0.1.0", false).unwrap().unwrap();
        assert_eq!(choice.version.text(), "0.1.3");
    }

    #[test]
    fn ignores_tags_that_are_not_exactly_openworld_v_three_numbers() {
        for tag in [
            "openworld-v1.2",
            "v1.2.3",
            "openworld-1.2.3",
            "openworld-v1.2.3-beta",
            "openworld-v1.2.3.4",
            "openworld-v1..3",
            "openworld-v1.2.x",
            "openworld-v1.2.3 ",
            "Openworld-v1.2.3",
        ] {
            let releases = vec![release(tag, false, false, Vec::new())];
            assert!(
                choose(&releases, "0.1.0", false).unwrap().is_none(),
                "{tag}"
            );
        }
    }

    #[test]
    fn an_older_or_equal_version_is_not_an_update() {
        let releases = vec![valid_release("0.1.2")];
        assert!(choose(&releases, "0.1.2", false).unwrap().is_none());
        assert!(choose(&releases, "0.1.3", false).unwrap().is_none());
        assert!(choose(&releases, "0.1.1", false).unwrap().is_some());
    }

    #[test]
    fn rejects_an_invalid_digest() {
        let bad = vec![
            String::new(),
            "sha256:".to_string(),
            "md5:0000000000000000000000000000000000000000000000000000000000000000".to_string(),
            format!("sha256:{}", "0".repeat(63)),
            format!("sha256:{}", "0".repeat(65)),
            format!("sha256:{}", "z".repeat(64)),
            format!("sha256:{} ", "0".repeat(64)),
        ];
        for digest in &bad {
            let release = release(
                "openworld-v0.1.2",
                false,
                false,
                vec![asset(
                    "BevyGarage-Setup-0.1.2.exe",
                    TEST_DOWNLOAD_URL,
                    1234,
                    digest,
                )],
            );
            assert!(choose(&[release], "0.1.0", false).is_err(), "{digest:?}");
        }

        let missing = json!({
            "name": "BevyGarage-Setup-0.1.2.exe",
            "browser_download_url": TEST_DOWNLOAD_URL,
            "size": 1234,
        });
        let release = release("openworld-v0.1.2", false, false, vec![missing]);
        assert!(choose(&[release], "0.1.0", false).is_err());
    }

    #[test]
    fn parses_the_digest_as_32_bytes() {
        let digest = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let parsed = parse_sha256_digest(digest).unwrap();
        assert_eq!(parsed[0], 0xba);
        assert_eq!(parsed[31], 0xad);
        assert!(parse_sha256_digest(&digest.to_uppercase()).is_none());
        let upper_hex = format!("sha256:{}", "AB".repeat(32));
        assert!(parse_sha256_digest(&upper_hex).is_some());
    }

    #[test]
    fn rejects_a_download_address_outside_github() {
        for url in [
            "http://github.com/mikichat/bevy_garage/releases/download/x.exe",
            "https://github.com/someone/else/releases/download/x.exe",
            "https://github.com/mikichat/bevy_garage/releases/download-more/x.exe",
            "https://evil.example/mikichat/bevy_garage/releases/download/x.exe",
        ] {
            let release = release(
                "openworld-v0.1.2",
                false,
                false,
                vec![asset("BevyGarage-Setup-0.1.2.exe", url, 1234, TEST_DIGEST)],
            );
            assert!(choose(&[release], "0.1.0", false).is_err(), "{url}");
        }
    }

    #[test]
    fn debug_feed_may_use_any_download_address() {
        let local = release(
            "openworld-v0.1.2",
            false,
            false,
            vec![asset(
                "BevyGarage-Setup-0.1.2.exe",
                "http://127.0.0.1:8099/installer.exe",
                1234,
                TEST_DIGEST,
            )],
        );
        assert!(choose(std::slice::from_ref(&local), "0.1.0", false).is_err());
        assert!(choose(&[local], "0.1.0", true).unwrap().is_some());
    }

    #[test]
    fn rejects_any_other_asset_name() {
        for name in [
            "BevyGarage-Setup-0.1.3.exe",
            "bevygarage-setup-0.1.2.exe",
            "BevyGarage-Setup-0.1.2.exe.part",
            "BevyGarage-Setup-0.1.2",
            "BevyGarage-Setup-0.1.2.exe ",
        ] {
            let release = release(
                "openworld-v0.1.2",
                false,
                false,
                vec![asset(name, TEST_DOWNLOAD_URL, 1234, TEST_DIGEST)],
            );
            assert!(choose(&[release], "0.1.0", false).is_err(), "{name}");
        }
    }

    #[test]
    fn rejects_installer_sizes_outside_the_limit() {
        for size in [0, MAX_INSTALLER_BYTES + 1] {
            let release = release(
                "openworld-v0.1.2",
                false,
                false,
                vec![asset(
                    "BevyGarage-Setup-0.1.2.exe",
                    TEST_DOWNLOAD_URL,
                    size,
                    TEST_DIGEST,
                )],
            );
            assert!(choose(&[release], "0.1.0", false).is_err(), "{size}");
        }
        let release = release(
            "openworld-v0.1.2",
            false,
            false,
            vec![asset(
                "BevyGarage-Setup-0.1.2.exe",
                TEST_DOWNLOAD_URL,
                MAX_INSTALLER_BYTES,
                TEST_DIGEST,
            )],
        );
        assert_eq!(
            choose(&[release], "0.1.0", false).unwrap().unwrap().size,
            MAX_INSTALLER_BYTES
        );
    }

    #[test]
    fn cleanup_removes_only_installer_shaped_files() {
        let dir = TempDir::new("cleanup");
        for name in [
            "BevyGarage-Setup-0.1.0.exe",
            "BevyGarage-Setup-0.1.0.exe.part",
            "BevyGarage-Setup-next.exe",
            "notes.txt",
            "BevyGarage-Setup-0.1.0.msi",
        ] {
            fs::write(dir.path().join(name), b"x").unwrap();
        }
        cleanup_old_installers(dir.path(), None).unwrap();
        assert!(!dir.path().join("BevyGarage-Setup-0.1.0.exe").exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.0.exe.part").exists());
        assert!(!dir.path().join("BevyGarage-Setup-next.exe").exists());
        assert!(dir.path().join("notes.txt").exists());
        assert!(dir.path().join("BevyGarage-Setup-0.1.0.msi").exists());
    }

    #[test]
    fn cleanup_keeps_the_installer_it_was_told_to_keep() {
        let dir = TempDir::new("cleanup-keep");
        let keep = dir.path().join("BevyGarage-Setup-0.1.2.exe");
        fs::write(&keep, b"x").unwrap();
        fs::write(dir.path().join("BevyGarage-Setup-0.1.1.exe"), b"x").unwrap();
        cleanup_old_installers(dir.path(), Some(&keep)).unwrap();
        assert!(keep.exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.1.exe").exists());
    }

    type Handler = dyn Fn(&str, SocketAddr) -> (u16, Vec<u8>) + Send + Sync;

    struct TestServer {
        addr: SocketAddr,
        hits: Arc<std::sync::Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    impl TestServer {
        fn start(
            handler: impl Fn(&str, SocketAddr) -> (u16, Vec<u8>) + Send + Sync + 'static,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let hits = Arc::new(std::sync::Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let handler: Arc<Handler> = Arc::new(handler);
            let worker_hits = Arc::clone(&hits);
            let worker_stop = Arc::clone(&stop);
            let worker = std::thread::Builder::new()
                .name("update-test-server".to_string())
                .spawn(move || {
                    while !worker_stop.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                let handler = Arc::clone(&handler);
                                let hits = Arc::clone(&worker_hits);
                                std::thread::spawn(move || {
                                    serve_connection(stream, addr, handler.as_ref(), &hits);
                                });
                            }
                            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Err(_) => break,
                        }
                    }
                })
                .unwrap();
            Self {
                addr,
                hits,
                stop,
                worker: Some(worker),
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.addr)
        }

        fn hits(&self) -> Vec<String> {
            self.hits.lock().unwrap().clone()
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }

    fn serve_connection(
        mut stream: TcpStream,
        addr: SocketAddr,
        handler: &Handler,
        hits: &std::sync::Mutex<Vec<String>>,
    ) {
        // On Windows the accepted socket inherits the listener's non-blocking mode.
        if stream.set_nonblocking(false).is_err() {
            return;
        }
        let Ok(clone) = stream.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(clone);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() {
            return;
        }
        let path = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or("/")
            .to_string();
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) if line == "\r\n" || line == "\n" => break,
                Ok(_) => {}
                Err(_) => return,
            }
        }
        hits.lock().unwrap().push(path.clone());
        let (status, body) = handler(&path, addr);
        let reason = if status == 200 { "OK" } else { "Error" };
        let head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&body);
        let _ = stream.flush();
    }

    fn digest_text(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut text = String::from("sha256:");
        for byte in digest.as_slice() {
            text.push_str(&format!("{byte:02x}"));
        }
        text
    }

    fn feed_bytes(addr: SocketAddr, version: &str, size: u64, digest: &str) -> Vec<u8> {
        let name = format!("BevyGarage-Setup-{version}.exe");
        let url = format!("http://{addr}/installer/{name}");
        serde_json::to_vec(&json!([{
            "tag_name": format!("openworld-v{version}"),
            "draft": false,
            "prerelease": false,
            "assets": [{
                "name": name,
                "browser_download_url": url,
                "size": size,
                "digest": digest,
            }],
        }]))
        .unwrap()
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    fn run_check(
        feed_url: &str,
        dir: &Path,
        current: &str,
        allow_any_download_url: bool,
        reports: &mut Vec<UpdateStatus>,
    ) -> Result<Option<ReadyUpdate>, String> {
        runtime().block_on(check_and_download(
            feed_url,
            dir,
            Version::parse(current).unwrap(),
            allow_any_download_url,
            |status| reports.push(status),
        ))
    }

    fn reported_percents(reports: &[UpdateStatus]) -> Vec<u8> {
        reports
            .iter()
            .map(|status| match status {
                UpdateStatus::Downloading { percent, .. } => *percent,
                other => panic!("unexpected update report: {other:?}"),
            })
            .collect()
    }

    #[test]
    fn local_http_download_succeeds() {
        let payload = b"bevy garage installer payload".to_vec();
        let digest = digest_text(&payload);
        let served = payload.clone();
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", served.len() as u64, &digest)),
            "/installer/BevyGarage-Setup-0.1.2.exe" => (200, served.clone()),
            _ => (404, Vec::new()),
        });
        let dir = TempDir::new("normal");
        let mut reports = Vec::new();
        let ready = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.1.0",
            true,
            &mut reports,
        )
        .unwrap()
        .unwrap();

        assert_eq!(ready.version, "0.1.2");
        assert_eq!(ready.path, dir.path().join("BevyGarage-Setup-0.1.2.exe"));
        assert_eq!(fs::read(&ready.path).unwrap(), payload);
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe.part").exists());

        assert_eq!(
            reports.first(),
            Some(&UpdateStatus::Downloading {
                version: "0.1.2".to_string(),
                percent: 0,
            })
        );
        let percents = reported_percents(&reports);
        assert_eq!(percents.last(), Some(&100));
        assert!(percents.windows(2).all(|pair| pair[0] < pair[1]));

        let hits = server.hits();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().any(|hit| hit == "/releases.json"));
        assert!(hits
            .iter()
            .any(|hit| hit == "/installer/BevyGarage-Setup-0.1.2.exe"));
    }

    #[test]
    fn local_http_download_rejects_a_wrong_hash() {
        let payload = b"correct installer".to_vec();
        let digest = digest_text(b"some other installer");
        let served = payload.clone();
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", served.len() as u64, &digest)),
            "/installer/BevyGarage-Setup-0.1.2.exe" => (200, served.clone()),
            _ => (404, Vec::new()),
        });
        let dir = TempDir::new("wrong-hash");
        let mut reports = Vec::new();
        let error = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.1.0",
            true,
            &mut reports,
        )
        .unwrap_err();
        assert!(error.contains("SHA-256"), "{error}");
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe").exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe.part").exists());
    }

    #[test]
    fn local_http_download_stops_at_a_response_longer_than_the_list() {
        let served = b"0123456789".to_vec();
        let digest = digest_text(&served);
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", 5, &digest)),
            "/installer/BevyGarage-Setup-0.1.2.exe" => (200, served.clone()),
            _ => (404, Vec::new()),
        });
        let dir = TempDir::new("too-long");
        let mut reports = Vec::new();
        let error = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.1.0",
            true,
            &mut reports,
        )
        .unwrap_err();
        assert!(error.contains("larger than"), "{error}");
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe").exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe.part").exists());
    }

    #[test]
    fn local_http_download_rejects_a_short_response() {
        let served = b"123".to_vec();
        let digest = digest_text(&served);
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", 6, &digest)),
            "/installer/BevyGarage-Setup-0.1.2.exe" => (200, served.clone()),
            _ => (404, Vec::new()),
        });
        let dir = TempDir::new("short");
        let mut reports = Vec::new();
        let error = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.1.0",
            true,
            &mut reports,
        )
        .unwrap_err();
        assert!(error.contains("ended at"), "{error}");
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe").exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.2.exe.part").exists());
    }

    #[test]
    fn an_already_downloaded_installer_is_reused() {
        let payload = b"already downloaded installer".to_vec();
        let digest = digest_text(&payload);
        let served = payload.clone();
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", served.len() as u64, &digest)),
            _ => (500, Vec::new()),
        });
        let dir = TempDir::new("reuse");
        let final_path = dir.path().join("BevyGarage-Setup-0.1.2.exe");
        fs::write(&final_path, &payload).unwrap();
        let mut reports = Vec::new();
        let ready = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.1.0",
            true,
            &mut reports,
        )
        .unwrap()
        .unwrap();

        assert_eq!(ready.version, "0.1.2");
        assert_eq!(ready.path, final_path);
        assert_eq!(fs::read(&final_path).unwrap(), payload);
        assert!(reports.is_empty());
        assert_eq!(server.hits(), vec!["/releases.json".to_string()]);
    }

    #[test]
    fn no_newer_release_removes_old_installers() {
        let digest = format!("sha256:{}", "0".repeat(64));
        let server = TestServer::start(move |path, addr| match path {
            "/releases.json" => (200, feed_bytes(addr, "0.1.2", 1234, &digest)),
            _ => (500, Vec::new()),
        });
        let dir = TempDir::new("no-update");
        fs::write(dir.path().join("BevyGarage-Setup-0.1.0.exe"), b"old").unwrap();
        fs::write(dir.path().join("BevyGarage-Setup-0.1.0.exe.part"), b"old").unwrap();
        fs::write(dir.path().join("keep.txt"), b"keep").unwrap();
        let mut reports = Vec::new();
        let result = run_check(
            &server.url("/releases.json"),
            dir.path(),
            "0.2.0",
            true,
            &mut reports,
        )
        .unwrap();

        assert!(result.is_none());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.0.exe").exists());
        assert!(!dir.path().join("BevyGarage-Setup-0.1.0.exe.part").exists());
        assert!(dir.path().join("keep.txt").exists());
        assert!(reports.is_empty());
        assert_eq!(server.hits(), vec!["/releases.json".to_string()]);
    }

    #[test]
    #[ignore = "reads the real GitHub release list"]
    fn real_github_list_has_a_readable_0_1_0_digest() {
        let document = runtime().block_on(async {
            let response = build_client()
                .unwrap()
                .get(RELEASES_URL)
                .send()
                .await
                .unwrap();
            assert!(response.status().is_success());
            response.bytes().await.unwrap()
        });
        let releases: Vec<Value> = serde_json::from_slice(&document).unwrap();
        let release = releases
            .iter()
            .find(|release| release["tag_name"] == "openworld-v0.1.0")
            .expect("openworld-v0.1.0 is in the release list");
        let asset = release["assets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|asset| asset["name"] == "BevyGarage-Setup-0.1.0.exe")
            .expect("the 0.1.0 installer asset is listed");
        let digest = asset["digest"].as_str().expect("the asset has a digest");
        assert!(
            parse_sha256_digest(digest).is_some(),
            "unreadable digest: {digest}"
        );
    }
}
