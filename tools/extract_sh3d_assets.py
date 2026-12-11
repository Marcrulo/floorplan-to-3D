"""Copy the door/window models used by the exporter out of Sweet Home 3D's Furniture.jar.

Usage: python tools/extract_sh3d_assets.py <path/to/Furniture.jar> src/floorplan/assets
"""
import sys
import zipfile
from pathlib import Path

NAMES = ["door", "frontDoor", "doubleFrenchWindow126x200", "window85x123"]
PREFIX = "com/eteks/sweethome3d/io/resources/"


def main(jar: str, out: str) -> None:
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(jar) as z:
        for name in NAMES:
            for ext in ("obj", "png"):
                (dest / f"{name}.{ext}").write_bytes(z.read(f"{PREFIX}{name}.{ext}"))
                print(f"{name}.{ext}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
