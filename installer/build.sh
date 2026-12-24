#!/usr/bin/env bash
# 윈도우 설치 파일을 만드는 스크립트: release 빌드, 필요한 파일 모으기, ISCC 실행, SHA-256 출력
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DIST="$REPO/target/dist"
STAGE="$DIST/BevyGarage"
ISCC="$(cygpath -u "${LOCALAPPDATA:?LOCALAPPDATA is not set}")/Programs/Inno Setup 6/ISCC.exe"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' app/Cargo.toml | head -n 1)"

# Assets the game loads at runtime (car, track, src/font.rs, world/src/npc_models.rs).
# npc/*.glb is copied as a whole: 16 person models and 12 car models, all in use.
# Not shipped: assets/assets (self link), npc/README.md, car-race.glb, wheelRacing.glb,
# track-polyline.obj, track-positions.ron (track-convert only), joystick/ (feature off).
ASSETS=(
  race_car.glb
  race_wheel.glb
  overheadLights.glb
  ground_material_ext.wesl
  asphalt_material_ext.wesl
  fonts/FiraMono-Medium.ttf
  fonts/FiraSans-Bold.ttf
)

echo "== 1/5 release 빌드 (정적 CRT, 버전 $VERSION)"
CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release -p bevy_garage_app

echo "== 2/5 파일 모으기: $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE/assets/npc" "$STAGE/assets/fonts"
cp "$REPO/target/release/BevyGarage.exe" "$STAGE/"
for file in "${ASSETS[@]}"; do
  cp "assets/$file" "$STAGE/assets/$file"
done
cp assets/npc/*.glb "$STAGE/assets/npc/"
cp LICENSE-MIT LICENSE-APACHE CREDITS.md "$STAGE/"
cp installer/licenses/FONTS-LICENSE.txt "$STAGE/"
python -X utf8 installer/gen_third_party.py "$STAGE/THIRD_PARTY.txt"

echo "== 3/5 의존성 확인 (VCRUNTIME140.dll, MSVCP140.dll에 기대지 않아야 함)"
DUMPBIN=""
for candidate in "/c/Program Files (x86)/Microsoft Visual Studio"/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe; do
  [ -f "$candidate" ] && DUMPBIN="$candidate" # the last match is the newest MSVC version
done
[ -n "$DUMPBIN" ] || { echo "dumpbin.exe를 찾지 못했다 (Visual Studio Build Tools 필요)" >&2; exit 1; }
DEPS="$(MSYS_NO_PATHCONV=1 "$DUMPBIN" /dependents "$(cygpath -w "$STAGE/BevyGarage.exe")")"
grep -qi "\.dll" <<< "$DEPS" || { echo "dumpbin 출력에서 DLL 목록을 읽지 못했다" >&2; exit 1; }
if grep -i "VCRUNTIME140\|MSVCP140" <<< "$DEPS"; then
  echo "재배포 패키지 DLL에 기댄다. 위 줄을 확인하라." >&2
  exit 1
fi
echo "의존성 OK"

echo "== 4/5 ISCC로 설치 파일 만들기"
[ -f "$ISCC" ] || { echo "ISCC.exe를 찾지 못했다: $ISCC" >&2; exit 1; }
MSYS_NO_PATHCONV=1 "$ISCC" "/DAppVersion=$VERSION" "$(cygpath -w "$REPO/installer/bevy_garage.iss")"

echo "== 5/5 결과"
EXE="$DIST/BevyGarage-Setup-$VERSION.exe"
[ -f "$EXE" ] || { echo "설치 파일이 생기지 않았다: $EXE" >&2; exit 1; }
BYTES="$(stat -c %s "$EXE")"
SHA="$(sha256sum "$EXE" | cut -d ' ' -f 1)"
echo "경로: $EXE"
echo "크기: $BYTES 바이트 ($(awk "BEGIN { printf \"%.1f\", $BYTES / 1048576 }") MB)"
echo "SHA-256: $SHA"
