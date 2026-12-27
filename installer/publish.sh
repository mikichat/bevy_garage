#!/usr/bin/env bash
# 만들어 둔 설치 파일을 GitHub Releases에 사전 공개하고, 배포가 끝난 작업 폴더를 자동으로 지운다.
#
# 사용법: installer/build.sh 뒤에 installer/publish.sh
set -euo pipefail
REPO="mikichat/bevy_garage" # gh의 기본값은 원본 저장소이므로 항상 지정한다
cd "$(dirname "$0")/.."
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' app/Cargo.toml | head -n 1)"
TAG="openworld-v$VERSION"
FILE="BevyGarage-Setup-$VERSION.exe"
SETUP="target/dist/$FILE"

fail() { echo "공개 중단: $*" >&2; exit 1; }
[ -f "$SETUP" ] || fail "설치 파일이 없습니다. installer/build.sh를 먼저 실행하세요: $SETUP"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "커밋하지 않은 변경이 있습니다."
git fetch -q origin main --tags
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || fail "HEAD가 origin/main과 다릅니다."
[ "$(stat -c %Y "$SETUP")" -ge "$(git log -1 --format=%ct)" ] || fail "설치 파일이 마지막 커밋보다 오래됐습니다."
grep -q "^## $VERSION" installer/RELEASE_NOTES.md || fail "RELEASE_NOTES.md에 '## $VERSION' 절이 없습니다."
! gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 || fail "이미 공개된 태그입니다: $TAG"

SHA="$(sha256sum "$SETUP" | cut -d' ' -f1)"
NOTES="target/dist/notes-$VERSION.md"
sed -e "s/{{FILE}}/$FILE/g" -e "s/{{SHA256}}/$SHA/g" installer/RELEASE_NOTES.md > "$NOTES"
gh release create "$TAG" "$SETUP" -R "$REPO" --target "$(git rev-parse HEAD)" --prerelease \
  --title "Bevy Garage $VERSION (Windows 설치 파일)" --notes-file "$NOTES"

DIGEST="$(gh release view "$TAG" -R "$REPO" --json assets --jq ".assets[] | select(.name == \"$FILE\") | .digest")"
[ "$DIGEST" = "sha256:$SHA" ] || fail "올라간 파일의 해시가 다릅니다: $DIGEST"
echo "공개 완료: $TAG ($SHA)"

git fetch -q origin "refs/tags/$TAG:refs/tags/$TAG"
installer/cleanup_worktrees.sh "$TAG" || echo "작업 폴더 정리는 끝나지 않았습니다. 공개는 정상입니다." >&2
