# cargo metadata로 BevyGarage.exe에 들어가는 외부 Rust 크레이트 목록과 라이선스를 적은 THIRD_PARTY.txt를 쓰는 스크립트
"""Write THIRD_PARTY.txt for the registry crates linked into BevyGarage.exe.

Usage: python -X utf8 gen_third_party.py <output-path>

The walk starts at the bevy_garage_app package and follows normal dependencies
(not dev or build dependencies) for the Windows MSVC target. Path crates that
belong to this project are skipped. Licenses that require their full text
(CDLA-Permissive-2.0, Unicode-3.0) are copied from a crate that ships them.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "bevy_garage_app"
TARGET = "x86_64-pc-windows-msvc"
FULL_TEXT_LICENSES = ("CDLA-Permissive-2.0", "Unicode-3.0")
NOTICE = re.compile(r"^(Copyright\b|\(c\)|\(C\)|©)")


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
        for path in folder.iterdir()
        if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))
    )


def copyright_lines(files):
    lines = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            # Skip the "[yyyy] [name of copyright owner]" template in the Apache text.
            if NOTICE.match(line) and "[" not in line and line not in lines:
                lines.append(line)
    return lines


def main():
    out = Path(sys.argv[1])
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--filter-platform", TARGET],
            cwd=ROOT,
        )
    )
    packages = linked_packages(meta)
    parts = [
        "Bevy Garage 실행 파일(BevyGarage.exe)에 들어가는 외부 Rust 크레이트 목록",
        f"생성: installer/gen_third_party.py (cargo metadata, 대상 {TARGET})",
        "",
        "이름 버전 라이선스 저장소",
    ]
    for pkg in packages:
        parts.append(
            f"{pkg['name']} {pkg['version']} {pkg.get('license') or '(라이선스 표시 없음)'} "
            f"{pkg.get('repository') or '-'}"
        )

    parts += ["", "저작권 고지 (각 크레이트의 LICENSE 파일에서 가져온 줄)", ""]
    for pkg in packages:
        notices = copyright_lines(license_files(pkg))
        if notices:
            parts.append(f"[{pkg['name']} {pkg['version']}]")
            parts += notices
            parts.append("")

    parts += ["라이선스 전문", ""]
    for license_id in FULL_TEXT_LICENSES:
        source = next(
            (
                path
                for pkg in packages
                if (pkg.get("license") or "").find(license_id) >= 0
                for path in license_files(pkg)
            ),
            None,
        )
        if source is None:
            raise SystemExit(f"{license_id} 전문을 가진 크레이트를 찾지 못했다")
        parts += [f"----- {license_id} (출처: {source.parent.name}/{source.name}) -----", ""]
        parts.append(source.read_text(encoding="utf-8", errors="replace").rstrip())
        parts.append("")

    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(packages)} crates)", file=sys.stderr)


if __name__ == "__main__":
    main()
