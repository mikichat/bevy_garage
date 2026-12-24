# 게임 아이콘을 코드로 그려 installer/icon.ico(16~256px)를 만드는 스크립트 (외부 그림 없이 PNG와 ICO를 직접 씀)
"""Draw the Bevy Garage icon in code and write installer/icon.ico.

Only the Python standard library is used. Each size is drawn with a small
supersampling grid, then written as a PNG inside the ICO container (PNG
entries are supported by Windows Vista and later).
"""

import struct
import sys
import zlib
from pathlib import Path

SIZES = [16, 24, 32, 48, 64, 128, 256]
SUPERSAMPLE = 4
OUT = Path(__file__).resolve().parent / "icon.ico"


def in_rrect(u, v, x0, y0, x1, y1, r):
    if not (x0 <= u <= x1 and y0 <= v <= y1):
        return False
    cx = min(max(u, x0 + r), x1 - r)
    cy = min(max(v, y0 + r), y1 - r)
    return (u - cx) ** 2 + (v - cy) ** 2 <= r * r


def in_circle(u, v, cx, cy, r):
    return (u - cx) ** 2 + (v - cy) ** 2 <= r * r


def sample_color(u, v):
    """Return (r, g, b, a) for one point in unit coordinates, back to front."""
    if not in_rrect(u, v, 0.0, 0.0, 1.0, 1.0, 0.22):
        return (0, 0, 0, 0)
    # Night-blue background, lighter at the top.
    t = v
    color = (
        round(30 + (11 - 30) * t),
        round(42 + (16 - 42) * t),
        round(68 + (32 - 68) * t),
        255,
    )
    layers = [
        (in_rrect(u, v, 0.08, 0.77, 0.92, 0.81, 0.02), (60, 68, 88)),  # road
        (in_rrect(u, v, 0.14, 0.46, 0.86, 0.66, 0.06), (255, 90, 54)),  # body
        (in_rrect(u, v, 0.30, 0.31, 0.70, 0.50, 0.10), (255, 90, 54)),  # cabin
        (in_rrect(u, v, 0.35, 0.35, 0.485, 0.46, 0.02), (160, 216, 255)),  # front glass
        (in_rrect(u, v, 0.515, 0.35, 0.65, 0.46, 0.02), (160, 216, 255)),  # rear glass
        (in_circle(u, v, 0.85, 0.54, 0.03), (255, 236, 140)),  # headlight
        (in_circle(u, v, 0.30, 0.66, 0.115), (20, 20, 26)),  # tyres
        (in_circle(u, v, 0.70, 0.66, 0.115), (20, 20, 26)),
        (in_circle(u, v, 0.30, 0.66, 0.05), (200, 208, 222)),  # hubs
        (in_circle(u, v, 0.70, 0.66, 0.05), (200, 208, 222)),
    ]
    for inside, rgb in layers:
        if inside:
            color = (*rgb, 255)
    return color


def render(size):
    """Return RGBA bytes (row-major, top to bottom) for one size."""
    rows = []
    n = SUPERSAMPLE * SUPERSAMPLE
    for py in range(size):
        row = bytearray()
        for px in range(size):
            sr = sg = sb = sa = 0
            for sy in range(SUPERSAMPLE):
                for sx in range(SUPERSAMPLE):
                    u = (px + (sx + 0.5) / SUPERSAMPLE) / size
                    v = (py + (sy + 0.5) / SUPERSAMPLE) / size
                    r, g, b, a = sample_color(u, v)
                    sr += r * a
                    sg += g * a
                    sb += b * a
                    sa += a
            if sa == 0:
                row += b"\x00\x00\x00\x00"
            else:
                row += bytes(
                    (round(sr / sa), round(sg / sa), round(sb / sa), round(sa / n))
                )
        rows.append(bytes(row))
    return rows


def png_bytes(size, rows):
    raw = b"".join(b"\x00" + row for row in rows)

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main():
    images = []
    for size in SIZES:
        print(f"render {size}px", file=sys.stderr)
        images.append((size, png_bytes(size, render(size))))

    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    directory = b""
    body = b""
    for size, data in images:
        dim = 0 if size >= 256 else size
        directory += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        body += data
    OUT.write_bytes(header + directory + body)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
