#!/usr/bin/env bash
# 설치 파일을 임시 폴더에 무인 설치하고 게임 실행, 로그, 무인 제거까지 검증하는 스크립트

set -euo pipefail

# A Git Bash process started outside a login shell may lack /usr/bin in PATH.
export PATH="/usr/bin:/bin:$PATH"

# MSYS would turn Windows option arguments such as /VERYSILENT and /DIR=...
# into paths without these two settings.
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL='*'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
STAGE_DIR=""
APP_ID="{7636297A-9AD6-4992-A531-9F3610C6037B}"
UNINSTALL_KEY="${APP_ID}_is1"

WORK_DIR=""
INSTALL_DIR=""
GAME_PID=""
GAME_EXE_WIN=""
UNINSTALL_DONE=0
OWN_USER_DATA=0
LOCAL_APPDATA_DIR=""
USER_DATA_DIR=""


log() { printf '%s\n' "$*"; }
die() { printf 'verify_install: %s\n' "$*" >&2; exit 1; }


uninstall_registry_key_exists() {
    local key
    for key in \
        'HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\'"$UNINSTALL_KEY" \
        'HKCU\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\'"$UNINSTALL_KEY" \
        'HKLM\Software\Microsoft\Windows\CurrentVersion\Uninstall\'"$UNINSTALL_KEY" \
        'HKLM\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\'"$UNINSTALL_KEY"
    do
        if reg.exe query "$key" >/dev/null 2>&1; then
            return 0
        fi
    done
    return 1
}


bevygarage_running() {
    powershell.exe -NoProfile -NonInteractive -Command \
        'if (Get-Process -Name BevyGarage -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }' \
        >/dev/null 2>&1
}


start_game() {
    local pid
    pid="$(
        BEVY_GARAGE_FPS=60 VERIFY_GAME_EXE="$GAME_EXE_WIN" \
            powershell.exe -NoProfile -NonInteractive -Command '
$ErrorActionPreference = "Stop"
$p = Start-Process -FilePath $env:VERIFY_GAME_EXE -WorkingDirectory (Split-Path -Parent $env:VERIFY_GAME_EXE) -WindowStyle Hidden -PassThru
Write-Output $p.Id
' | tr -d '\r' | tail -n 1
    )"
    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
        die "게임 프로세스를 시작하지 못했다: '$pid'"
    fi
    GAME_PID="$pid"
}


wait_game_alive() {
    local seconds="${1:-20}"
    VERIFY_PID="$GAME_PID" VERIFY_GAME_EXE="$GAME_EXE_WIN" VERIFY_SECONDS="$seconds" \
        powershell.exe -NoProfile -NonInteractive -Command '
$end = [DateTime]::UtcNow.AddSeconds([int]$env:VERIFY_SECONDS)
while ([DateTime]::UtcNow -lt $end) {
    $p = Get-Process -Id ([int]$env:VERIFY_PID) -ErrorAction SilentlyContinue
    if (-not $p) { exit 1 }
    Start-Sleep -Milliseconds 500
}
$p = Get-Process -Id ([int]$env:VERIFY_PID) -ErrorAction SilentlyContinue
if ($p -and $p.Path -ieq $env:VERIFY_GAME_EXE) { exit 0 }
exit 1
'
}


stop_game() {
    [[ -n "$GAME_PID" ]] || return 0
    VERIFY_PID="$GAME_PID" VERIFY_GAME_EXE="$GAME_EXE_WIN" \
        powershell.exe -NoProfile -NonInteractive -Command '
$p = Get-Process -Id ([int]$env:VERIFY_PID) -ErrorAction SilentlyContinue
if (-not $p) { exit 0 }
if ($p.Path -ine $env:VERIFY_GAME_EXE) { exit 2 }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
for ($i = 0; $i -lt 50; $i++) {
    if (-not (Get-Process -Id ([int]$env:VERIFY_PID) -ErrorAction SilentlyContinue)) { exit 0 }
    Start-Sleep -Milliseconds 100
}
exit 1
'
}


wait_for_new_game() {
    local old_pid="$1"
    local found=""
    local i
    for ((i = 0; i < 40; i++)); do
        found="$(
            VERIFY_OLD_PID="$old_pid" VERIFY_GAME_EXE="$GAME_EXE_WIN" \
                powershell.exe -NoProfile -NonInteractive -Command '
$p = Get-Process -Name BevyGarage -ErrorAction SilentlyContinue | Where-Object {
    if ($_.Id -eq [int]$env:VERIFY_OLD_PID) { return $false }
    try { return ($_.Path -ieq $env:VERIFY_GAME_EXE) } catch { return $false }
} | Select-Object -First 1
if ($p) { Write-Output $p.Id }
' | tr -d '\r' | tail -n 1
        )"
        if [[ "$found" =~ ^[0-9]+$ ]]; then
            printf '%s\n' "$found"
            return 0
        fi
        sleep 0.25
    done
    return 1
}


check_game_log() {
    local log_file="$USER_DATA_DIR/game.log"
    if [[ ! -f "$log_file" ]]; then
        die "게임 로그가 없다: $log_file"
    fi
    local hits="$WORK_DIR/game-log-hits.txt"
    if grep -nE 'ERROR|PANIC' "$log_file" > "$hits"; then
        head -n 20 "$hits" >&2
        die "game.log에 ERROR 또는 PANIC이 있다: $log_file"
    fi
    log "game.log에 ERROR·PANIC 없음: $log_file"
}


compare_installed_files() {
    local expected="$WORK_DIR/expected-files.txt"
    local actual="$WORK_DIR/actual-files.txt"
    (cd "$STAGE_DIR" && find . -type f -printf '%P\n') | LC_ALL=C sort > "$expected"
    (cd "$INSTALL_DIR" && find . -type f -printf '%P\n') | LC_ALL=C sort \
        | grep -Ev '^unins[0-9]{3}\.(exe|dat|msg)$' > "$actual" || true
    if ! diff -u -- "$expected" "$actual"; then
        die "설치된 파일 목록이 기준 폴더와 다르다"
    fi
    local count=0
    local rel
    while IFS= read -r rel; do
        if ! cmp -s -- "$STAGE_DIR/$rel" "$INSTALL_DIR/$rel"; then
            die "파일 내용이 기준과 다르다: $rel"
        fi
        count=$((count + 1))
    done < "$expected"
    log "설치 파일 목록 일치: $count개 (Inno 제거 프로그램 파일은 제외)"
}


cleanup() {
    local status=$?
    trap - EXIT
    if [[ -n "$GAME_PID" ]]; then
        stop_game >/dev/null 2>&1 || true
        GAME_PID=""
    fi
    if [[ "$UNINSTALL_DONE" -eq 0 && -n "$INSTALL_DIR" && -f "$INSTALL_DIR/unins000.exe" ]]; then
        "$INSTALL_DIR/unins000.exe" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART >/dev/null 2>&1 || true
        local i
        for ((i = 0; i < 30; i++)); do
            [[ ! -e "$INSTALL_DIR" ]] && break
            sleep 1
        done
    fi
    if [[ -n "$WORK_DIR" && -d "$WORK_DIR" ]]; then
        rm -rf -- "$WORK_DIR" || true
    fi
    if [[ "$OWN_USER_DATA" -eq 1 && -e "$USER_DATA_DIR" ]]; then
        rm -rf -- "$USER_DATA_DIR" || true
    fi
    exit "$status"
}


main() {
    if [[ $# -ne 1 ]]; then
        echo "사용법: bash installer/verify_install.sh <BevyGarage-Setup-*.exe>" >&2
        exit 2
    fi

    local installer_arg="$1"
    [[ -f "$installer_arg" ]] || die "설치 파일이 없다: $installer_arg"
    local installer_win
    installer_win="$(cygpath -a -w -- "$installer_arg")"
    local installer_path
    installer_path="$(cygpath -u "$installer_win")"
    # build.sh writes the installer and the staged files side by side. The
    # installer path may point at another worktree's target/dist.
    STAGE_DIR="$(dirname "$installer_path")/BevyGarage"
    [[ -d "$STAGE_DIR" ]] || STAGE_DIR="$REPO_ROOT/target/dist/BevyGarage"
    [[ -n "${LOCALAPPDATA:-}" ]] || die "LOCALAPPDATA가 없다"
    LOCAL_APPDATA_DIR="$(cygpath -u "$LOCALAPPDATA")"
    USER_DATA_DIR="$LOCAL_APPDATA_DIR/BevyGarage"
    local default_install_dir="$LOCAL_APPDATA_DIR/Programs/BevyGarage"

    # Refuse before touching anything: uninstall deletes %LOCALAPPDATA%\BevyGarage,
    # where the user nickname lives, along with the logs.
    local reasons=()
    if [[ -e "$default_install_dir" ]]; then
        reasons+=("이미 설치된 게임 폴더가 있다: $default_install_dir")
    fi
    if uninstall_registry_key_exists; then
        reasons+=("레지스트리에 이미 설치된 Bevy Garage 제거 항목이 있다: $UNINSTALL_KEY")
    fi
    if [[ -e "$USER_DATA_DIR" ]]; then
        reasons+=("$USER_DATA_DIR 폴더가 이미 있다")
    fi
    if bevygarage_running; then
        reasons+=("BevyGarage.exe가 이미 실행 중이다")
    fi
    if (( ${#reasons[@]} > 0 )); then
        printf '%s\n' "설치 검증을 시작하지 않는다." >&2
        printf '  - %s\n' "${reasons[@]}" >&2
        printf '%s\n' "무인 제거가 %LOCALAPPDATA%\\BevyGarage(사용자 닉네임과 로그)를 지우므로 기존 데이터가 있으면 시작할 수 없다." >&2
        exit 2
    fi

    [[ -d "$STAGE_DIR" ]] || die "기준 폴더가 없다: $STAGE_DIR (installer/build.sh를 먼저 실행한다)"
    OWN_USER_DATA=1

    WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bevygarage-verify.XXXXXX")"
    INSTALL_DIR="$WORK_DIR/BevyGarage"
    local install_dir_win
    install_dir_win="$(cygpath -w "$INSTALL_DIR")"

    log "== 1/6 무인 설치: $install_dir_win"
    local rc=0
    "$installer_path" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART "/DIR=$install_dir_win" || rc=$?
    if (( rc != 0 )); then
        die "무인 설치가 실패했다 (exit $rc)"
    fi
    [[ -f "$INSTALL_DIR/BevyGarage.exe" ]] || die "설치 뒤 BevyGarage.exe가 없다: $INSTALL_DIR"

    log "== 2/6 설치 파일 목록 비교"
    compare_installed_files

    log "== 3/6 게임 실행 (BEVY_GARAGE_FPS=60, 20초)"
    GAME_EXE_WIN="$(cygpath -w "$INSTALL_DIR/BevyGarage.exe")"
    start_game
    log "게임 시작: PID $GAME_PID"
    if ! wait_game_alive; then
        die "게임이 20초 동안 살아 있지 않았다 (PID $GAME_PID)"
    fi
    log "게임이 20초 동안 살아 있었다: PID $GAME_PID"
    check_game_log

    local stopped_pid="$GAME_PID"
    if ! stop_game; then
        die "게임 프로세스를 종료하지 못했다 (PID $GAME_PID)"
    fi
    GAME_PID=""
    log "게임 프로세스를 종료했다: PID $stopped_pid"

    log "== 4/6 업데이트: 게임이 곧 꺼지면 기다렸다가 설치하고 다시 켠다"
    printf 'verify-nickname\n' > "$USER_DATA_DIR/nickname.txt"
    cp "$USER_DATA_DIR/nickname.txt" "$WORK_DIR/nickname-before.txt"

    start_game
    local old_pid="$GAME_PID"
    log "업데이트 전 게임 시작: PID $old_pid"

    (
        sleep 4
        stop_game
    ) &
    local stopper_pid=$!

    local update_start=$SECONDS
    rc=0
    "$installer_path" /SILENT /NORESTART /RELAUNCH=1 || rc=$?
    local update_elapsed=$((SECONDS - update_start))
    if ! wait "$stopper_pid"; then
        die "업데이트 전 게임 프로세스를 종료하지 못했다 (PID $old_pid)"
    fi
    if (( rc != 0 )); then
        die "업데이트 설치가 실패했다 (exit $rc)"
    fi
    if (( update_elapsed < 3 )); then
        die "설치 프로그램이 게임이 꺼지기를 기다리지 않았다 (${update_elapsed}초)"
    fi
    log "게임이 꺼진 뒤 업데이트 설치가 끝났다: ${update_elapsed}초"

    GAME_PID=""
    compare_installed_files

    local relaunched_pid
    if ! relaunched_pid="$(wait_for_new_game "$old_pid")"; then
        die "업데이트 뒤 게임이 다시 켜지지 않았다"
    fi
    GAME_PID="$relaunched_pid"
    log "업데이트 뒤 게임을 다시 켰다: PID $GAME_PID"
    if ! wait_game_alive 3; then
        die "다시 켠 게임이 3초 동안 살아 있지 않았다 (PID $GAME_PID)"
    fi
    if ! cmp -s "$WORK_DIR/nickname-before.txt" "$USER_DATA_DIR/nickname.txt"; then
        die "업데이트가 닉네임 파일을 지우거나 바꿨다: $USER_DATA_DIR/nickname.txt"
    fi
    log "닉네임 파일이 업데이트 뒤에도 그대로다: $USER_DATA_DIR/nickname.txt"
    check_game_log

    stopped_pid="$GAME_PID"
    if ! stop_game; then
        die "다시 켠 게임 프로세스를 종료하지 못했다 (PID $GAME_PID)"
    fi
    GAME_PID=""
    log "다시 켠 게임 프로세스를 종료했다: PID $stopped_pid"

    log "== 5/6 무인 제거"
    local uninstaller="$INSTALL_DIR/unins000.exe"
    [[ -f "$uninstaller" ]] || die "제거 프로그램이 없다: $uninstaller"
    rc=0
    "$uninstaller" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART || rc=$?
    if (( rc != 0 )); then
        die "무인 제거가 실패했다 (exit $rc)"
    fi
    UNINSTALL_DONE=1

    local i
    for ((i = 0; i < 30; i++)); do
        if [[ ! -e "$INSTALL_DIR" ]] && ! uninstall_registry_key_exists; then
            break
        fi
        sleep 1
    done

    log "== 6/6 남은 파일과 레지스트리 확인"
    if [[ -e "$INSTALL_DIR" ]]; then
        find "$INSTALL_DIR" -maxdepth 3 -print >&2 || true
        die "설치 폴더가 남았다: $INSTALL_DIR"
    fi
    if uninstall_registry_key_exists; then
        die "제거 항목이 레지스트리에 남았다: $UNINSTALL_KEY"
    fi
    if [[ -e "$USER_DATA_DIR" ]]; then
        die "사용자 데이터 폴더가 남았다: $USER_DATA_DIR"
    fi

    log "검증 성공: 설치, 20초 실행, game.log, 업데이트 뒤 다시 켜기, 무인 제거가 모두 통과했다 (${SECONDS}초)"
}


trap cleanup EXIT
trap 'exit 130' INT TERM
main "$@"
