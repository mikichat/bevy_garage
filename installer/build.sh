#!/usr/bin/env bash
# 윈도우 설치 파일을 만드는 스크립트: release 빌드, 필요한 파일 모으기, 경로 검사, ISCC 실행, SHA-256 출력
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DIST="$REPO/target/dist"
STAGE="$DIST/BevyGarage"
ISCC="$(cygpath -u "${LOCALAPPDATA:?LOCALAPPDATA is not set}")/Programs/Inno Setup 6/ISCC.exe"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' app/Cargo.toml | head -n 1)"

# 주캐릭터 모델은 설치 파일에 꼭 들어가므로 빌드를 시작하기 전에 있는지 확인한다.
HERO_GLB="$REPO/assets/hero/hero.glb"
[ -f "$HERO_GLB" ] || { echo "주캐릭터 모델이 없다 ($HERO_GLB). H3 산출물을 이 경로에 두고 다시 실행하라." >&2; exit 1; }

# Assets the game loads at runtime (car, track, src/font.rs, world/src/npc_models.rs).
# npc/*.glb is copied as a whole: 16 person models and 12 car models, all in use.
# hero/hero.glb is the main character (tools/hero, checked by tools/hero/check_hero.py).
# props/*.glb is copied as a whole: 7 street props made by tools/simready.
# Not shipped: assets/assets (self link), simready/ (raw USD), npc/README.md, car-race.glb, wheelRacing.glb,
# track-polyline.obj, track-positions.ron (track-convert only), joystick/ (feature off).
ASSETS=(
  sedan.glb
  sedan_wheel.glb
  overheadLights.glb
  hero/hero.glb
  ground_material_ext.wesl
  asphalt_material_ext.wesl
  fonts/FiraMono-Medium.ttf
  fonts/FiraSans-Bold.ttf
)

# Release flags: static CRT, PDB path replaced by a literal, and developer paths remapped.
# They go in as a TOML array through --config, so a home folder with spaces stays one argument.
add_remap() { # $1 = directory, $2 = name that replaces it in the binary
  local form
  while IFS= read -r form; do
    REMAP+=("--remap-path-prefix=$form=$2")
  done < <(cygpath -w "$1"; cygpath -m "$1")
}
toml_string() {
  local s="${1//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '"%s"' "$s"
}
REMAP=()
add_remap "${CARGO_HOME:-$USERPROFILE/.cargo}" cargo
add_remap "${RUSTUP_HOME:-$USERPROFILE/.rustup}" rust
add_remap "$REPO" src
FLAGS=(-C target-feature=+crt-static -C "link-arg=/PDBALTPATH:%_PDB%" "${REMAP[@]}")
RUSTFLAGS_TOML=""
for flag in "${FLAGS[@]}"; do
  RUSTFLAGS_TOML+="${RUSTFLAGS_TOML:+, }$(toml_string "$flag")"
done

echo "== 1/5 release 빌드 (정적 CRT, 버전 $VERSION)"
MSYS_NO_PATHCONV=1 cargo build --release -p bevy_garage_app \
  --config "target.x86_64-pc-windows-msvc.rustflags=[$RUSTFLAGS_TOML]"

echo "== 2/5 파일 모으기: $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE/assets/npc" "$STAGE/assets/fonts" "$STAGE/assets/hero" "$STAGE/assets/props"
cp "$REPO/target/release/BevyGarage.exe" "$STAGE/"
for file in "${ASSETS[@]}"; do
  cp "assets/$file" "$STAGE/assets/$file"
done
cp assets/npc/*.glb "$STAGE/assets/npc/"
cp assets/props/*.glb "$STAGE/assets/props/"
cp LICENSE-MIT LICENSE-APACHE CREDITS.md "$STAGE/"
cp installer/licenses/FONTS-LICENSE.txt "$STAGE/"
python -X utf8 installer/gen_third_party.py "$STAGE/THIRD_PARTY.txt"

echo "== 3/5 의존성 확인 (VCRUNTIME140.dll, MSVCP140.dll에 기대지 않아야 함)과 경로 확인"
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

# Fails when the user's home folder survives in the exe (either slash form, any letter case).
# The PDB path is covered too, because the linker writes it into the exe.
python -X utf8 - "$(cygpath -w "$STAGE/BevyGarage.exe")" <<'PY' || { echo "실행 파일에 사용자 홈 경로가 남았다. 위 문자열을 확인하라." >&2; exit 1; }
import os, sys

raw = open(sys.argv[1], "rb").read()
low = raw.lower()
home = os.environ["USERPROFILE"].lower()
printable_ascii = lambda b: 0x20 <= b <= 0x7E

def run_around(at, n, width):
    # Widen the hit to the printable text it sits in, reading one character at a time.
    def ok(pos):
        if width == 1:
            return printable_ascii(raw[pos])
        return printable_ascii(raw[pos]) and raw[pos + 1] == 0
    lo = at
    while lo - width >= 0 and ok(lo - width):
        lo -= width
    hi = at + n
    while hi + width <= len(raw) and ok(hi):
        hi += width
    return raw[lo:hi].decode("utf-8" if width == 1 else "utf-16-le", "replace")

leaks = set()
for form in {home, home.replace("\\", "/")}:
    for width, enc in ((1, "utf-8"), (2, "utf-16-le")):
        needle = form.encode(enc)
        at = low.find(needle)
        while at != -1:
            leaks.add(run_around(at, len(needle), width))
            at = low.find(needle, at + 1)
if leaks:
    print(f"남은 문자열 {len(leaks)}개 (앞 40개):", file=sys.stderr)
    for text in sorted(leaks)[:40]:
        print("  " + text[:200], file=sys.stderr)
    sys.exit(1)
print("경로 OK (사용자 홈 경로 없음)")
PY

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
