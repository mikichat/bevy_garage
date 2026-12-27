#!/usr/bin/env bash
# 배포가 끝난 작업 폴더(Orca worktree)와 그 브랜치를 지운다. publish.sh가 공개 직후 부른다.
#
# 사용법: installer/cleanup_worktrees.sh <배포 태그> [--dry-run]
# 지우는 조건: 커밋이 모두 그 태그에 들어 있고, 커밋하지 않은 파일이 없고, 일하는 에이전트가 없다.
# 하나라도 어긋나면 그대로 두고 이유를 적는다. target 같은 무시 파일은 함께 지워진다.
set -uo pipefail
export MSYS2_ARG_CONV_EXCL='*'
TAG="${1:?배포 태그가 필요합니다. 예: openworld-v0.1.2}"
DRY="${2:-}"
[ -z "$DRY" ] || [ "$DRY" = "--dry-run" ] || { echo "모르는 인자: $DRY" >&2; exit 2; }
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT" || exit 1
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null || { echo "태그가 없습니다: $TAG" >&2; exit 1; }

# Orca가 답하지 않으면 일하는 에이전트를 가릴 수 없으므로 아무것도 지우지 않는다.
STATE="$(timeout 60 orca worktree ps --json 2>/dev/null | python -I -c '
import json, sys
def rows(o):
    if isinstance(o, list):
        return o if o and isinstance(o[0], dict) and "path" in o[0] else None
    if isinstance(o, dict):
        return next((r for r in map(rows, o.values()) if r), None)
for w in rows(json.load(sys.stdin)):
    busy = w["liveTerminalCount"] or w.get("isPinned") or any(a.get("state") != "done" for a in w.get("agents") or [])
    print(("busy" if busy else "idle") + "\t" + w["path"].replace("\\", "/"))
' | tr -d '\r')"
[ -n "$STATE" ] || { echo "Orca 상태를 읽지 못해 정리를 건너뜁니다." >&2; exit 1; }

removed=0 kept=0
keep() { echo "남김  $(basename "$1")  ($2)"; kept=$((kept + 1)); }

while IFS= read -r wt; do
  [ "$wt" = "$ROOT" ] && continue
  case "$wt" in */orca/workspaces/*) ;; *) keep "$wt" "Orca 작업 폴더가 아님"; continue ;; esac
  [ -d "$wt" ] || { keep "$wt" "폴더가 없음"; continue; }
  git -C "$wt" merge-base --is-ancestor HEAD "$TAG" || { keep "$wt" "$TAG 에 들어가지 않은 커밋이 있음"; continue; }
  # 옛 브랜치에는 없는 무시 규칙도 지금 저장소의 .gitignore로 판단한다.
  if ! changed="$(git -C "$wt" status --porcelain --untracked-files=no)" ||
    ! extra="$(git -C "$wt" ls-files --others --exclude-standard --exclude-from="$ROOT/.gitignore")"; then
    keep "$wt" "상태를 읽지 못함"
    continue
  fi
  [ -z "$changed$extra" ] || { keep "$wt" "커밋하지 않은 파일: $(printf '%s %s' "$changed" "$extra" | tr '\n' ' ' | cut -c1-120)"; continue; }
  case "$(printf '%s\n' "$STATE" | awk -F'\t' -v p="$wt" '$2 == p { print $1 }')" in
    idle) ;;
    busy) keep "$wt" "에이전트나 터미널이 열려 있음"; continue ;;
    *) keep "$wt" "Orca 목록에 없음"; continue ;;
  esac
  # 폴더 밖으로 이어진 링크가 있으면 원본까지 지워질 수 있다.
  link="$(find "$wt" -type l -print -quit)"
  [ -z "$link" ] || { keep "$wt" "링크가 있음: ${link#"$wt"/}"; continue; }

  if [ -n "$DRY" ]; then
    echo "지울 것  $(basename "$wt")"
    removed=$((removed + 1))
    continue
  fi
  # 옛 브랜치에서 무시되지 않던 생성 파일이 남으면 git이 삭제를 거부한다. 위에서 생성 파일뿐임을 확인했다.
  git -C "$wt" ls-files -z --others --exclude-standard | (cd "$wt" && xargs -0 -r rm -f --)
  if out="$(timeout 300 orca worktree rm --environment local --worktree "path:$wt" --delete-branch 2>&1)"; then
    echo "지움  $(basename "$wt")"
    removed=$((removed + 1))
  else
    keep "$wt" "삭제 실패: $(printf '%s' "$out" | grep -v crashpad | tr '\n' ' ' | cut -c1-200)"
  fi
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')

echo "정리 결과: ${DRY:+(미리 보기) }지움 $removed, 남김 $kept"
