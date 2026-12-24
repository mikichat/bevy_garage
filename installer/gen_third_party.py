# cargo metadata로 BevyGarage.exe에 들어가는 외부 Rust 크레이트의 라이선스 고지와 전문을 모아 THIRD_PARTY.txt를 쓰는 스크립트
"""Write THIRD_PARTY.txt for the registry crates linked into BevyGarage.exe.

Usage: python -X utf8 gen_third_party.py <output-path>

The walk starts at the bevy_garage_app package and follows normal dependencies
(not dev or build dependencies) for the Windows MSVC target. Path crates that
belong to this project are skipped. For each registry crate, every LICENSE,
COPYING and NOTICE file in its package folder (subfolders included) is read as
a whole. Identical texts are printed once with every crate that uses them.
Crates whose folder has no such file are listed separately; no text is made up.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "bevy_garage_app"
TARGET = "x86_64-pc-windows-msvc"
LICENSE_PREFIXES = ("LICENSE", "COPYING", "NOTICE")
RULE = "=" * 79


def linked_packages(meta):
    nodes = {node["id"]: node for node in meta["resolve"]["nodes"]}
    packages = {pkg["id"]: pkg for pkg in meta["packages"]}
    root = next(pkg["id"] for pkg in meta["packages"] if pkg["name"] == APP)
    seen, stack = set(), [root]
    while stack:
        for dep in nodes[stack.pop()]["deps"]:
            normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
            if normal and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                stack.append(dep["pkg"])
    return sorted(
        (packages[pid] for pid in seen if packages[pid]["source"] is not None),
        key=lambda pkg: (pkg["name"], pkg["version"]),
    )


def license_files(pkg):
    folder = Path(pkg["manifest_path"]).parent
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.name.upper().startswith(LICENSE_PREFIXES)
    )


def normalized(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def source_name(pkg, path):
    folder = Path(pkg["manifest_path"]).parent
    return f"{folder.name}/{path.relative_to(folder).as_posix()}"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -X utf8 gen_third_party.py <output-path>")
    out = Path(sys.argv[1])
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--filter-platform", TARGET],
            cwd=ROOT,
        )
    )
    packages = linked_packages(meta)

    text_index = {}
    texts = []
    uses = []
    crate_ids = {}
    missing = []
    file_total = 0

    for pkg in packages:
        files = license_files(pkg)
        file_total += len(files)
        ids = []
        for path in files:
            text = normalized(path.read_text(encoding="utf-8-sig", errors="replace"))
            if not text:
                continue
            if text not in text_index:
                text_index[text] = len(texts)
                texts.append(text)
                uses.append([])
            index = text_index[text]
            uses[index].append((pkg, path))
            text_id = f"L{index + 1:04d}"
            if text_id not in ids:
                ids.append(text_id)
        crate_ids[pkg["id"]] = ids
        if not ids:
            missing.append(pkg)

    parts = [
        "Bevy Garage 실행 파일(BevyGarage.exe)에 들어가는 외부 Rust 크레이트 라이선스",
        f"생성: installer/gen_third_party.py (cargo metadata, 대상 {TARGET})",
        f"크레이트 {len(packages)}개 / 라이선스 전문 {len(texts)}종 / "
        f"전문을 찾지 못한 크레이트 {len(missing)}개 / 라이선스 파일 {file_total}개",
        "",
        "일반 의존성(개발·빌드 의존성 제외) 중 레지스트리 크레이트만 모았다. 각 크레이트 폴더와 하위 폴더에서"
        " 이름이 LICENSE, COPYING, NOTICE로 시작하는 파일을 모두 읽었다.",
        "같은 내용의 전문은 한 번만 쓰고 그 전문을 쓰는 크레이트를 함께 적었다."
        " 줄바꿈과 줄 끝 공백만 정리했고 전문 내용은 그대로 옮겼다.",
        "라이선스 파일에서 전문을 찾지 못한 크레이트는 맨 끝에 적었다. 그 크레이트의 원문은 지어 넣지 않았다.",
        "",
        "== 크레이트별 라이선스 ==",
        "이름\t버전\t라이선스 표시\t전문\t저장소",
    ]
    for pkg in packages:
        ids = ",".join(crate_ids[pkg["id"]]) or "(전문 없음)"
        parts.append(
            f"{pkg['name']}\t{pkg['version']}\t{pkg.get('license') or '(표시 없음)'}\t{ids}\t"
            f"{pkg.get('repository') or '-'}"
        )

    parts += ["", "== 라이선스 전문 =="]
    for index, text in enumerate(texts):
        entries = uses[index]
        crate_names = sorted({f"{pkg['name']} {pkg['version']}" for pkg, _ in entries})
        sources = [source_name(pkg, path) for pkg, path in entries]
        parts += [
            "",
            RULE,
            f"L{index + 1:04d}  사용 크레이트 {len(crate_names)}개  파일 {len(entries)}개",
            "크레이트: " + ", ".join(crate_names),
            "출처: " + ", ".join(sources),
            "",
            text,
        ]

    parts += [
        "",
        "== 라이선스 전문을 찾지 못한 크레이트 ==",
        f"{len(missing)}개: 크레이트 폴더에 LICENSE, COPYING, NOTICE 파일이 없거나 빈 파일뿐이라 전문을 넣지 못했다.",
        "cargo 메타데이터의 라이선스 표시만 적는다. 이 크레이트들의 라이선스 원문은 이 파일에 없다.",
        "",
    ]
    for pkg in missing:
        parts.append(f"{pkg['name']}\t{pkg['version']}\t{pkg.get('license') or '(표시 없음)'}")

    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(
        f"wrote {out} ({len(packages)} crates, {len(texts)} license texts, {len(missing)} without text)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
