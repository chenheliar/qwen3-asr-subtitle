"""Generate the app icon PNG with only the Python standard library.

CI runs this, then `cargo tauri icon` expands it into the .ico and other
sizes the bundler needs, so no binary icon files live in the repository.
"""
import struct
import zlib
from pathlib import Path

SIZE = 512


def pixel(x: int, y: int) -> tuple[int, int, int, int]:
    # Rounded-square blue background.
    r = 104
    in_x = r <= x < SIZE - r or r <= y < SIZE - r
    corners = [(r, r), (SIZE - r, r), (r, SIZE - r), (SIZE - r, SIZE - r)]
    inside = in_x or any((x - cx) ** 2 + (y - cy) ** 2 <= r * r for cx, cy in corners)
    if not inside:
        return (0, 0, 0, 0)
    base = (59, 130, 246) if y < SIZE // 2 else (37, 99, 235)
    # Play triangle.
    if 192 <= x <= 352 and abs(y - 212) <= (x - 192) * 88 // 160:
        return (255, 255, 255, 255)
    # Subtitle lines.
    if 364 <= y < 396 and 104 <= x < 408:
        return (255, 255, 255, 255)
    if 420 <= y < 452 and 152 <= x < 360:
        return (191, 219, 254, 255)
    return (*base, 255)


def write_png(path: Path) -> None:
    raw = bytearray()
    for y in range(SIZE):
        raw.append(0)  # filter: none
        for x in range(SIZE):
            raw.extend(pixel(x, y))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    print(f"wrote {path} ({len(png)} bytes)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    write_png(root / "src-tauri" / "icons" / "icon.png")
