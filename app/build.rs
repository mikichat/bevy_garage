// Windows 실행 파일에 설치 아이콘과 버전 정보를 넣는 빌드 스크립트
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../installer/icon.ico");
    // Only Windows targets have resources to embed.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let icon = Path::new(env!("CARGO_MANIFEST_DIR")).join("../installer/icon.ico");
    // FileVersion and ProductVersion come from CARGO_PKG_VERSION by default.
    winresource::WindowsResource::new()
        .set_icon(icon.to_str().expect("icon path is valid UTF-8"))
        .set("ProductName", "Bevy Garage")
        .set("FileDescription", "Bevy Garage")
        .set("InternalName", "BevyGarage")
        .set("OriginalFilename", "BevyGarage.exe")
        .compile()
        .expect("failed to embed Windows resources");
}
