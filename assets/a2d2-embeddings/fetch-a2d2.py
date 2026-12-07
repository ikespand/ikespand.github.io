"""Fetch sparse front-left frames around the local A2D2 preview from the public mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

SEQUENCE = "20190401_145936"
PREFIX = "20190401145936_camera_frontleft"
ANCHOR = 17990
MIRROR = "https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com"
CAMERA = f"camera_lidar/{SEQUENCE}/camera/cam_front_left"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", type=Path, help="Reuse matching files from this local camera folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        out = args.output / name
        if out.exists():
            return
        local = args.preview / name if args.preview else None
        if local and local.is_file():
            data = local.read_bytes()
        else:
            for attempt in range(3):
                try:
                    with urlopen(f"{MIRROR}/{CAMERA}/{name}", timeout=25) as response:
                        data = response.read()
                    break
                except (OSError, IncompleteRead):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)

        with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as pending:
            temp = Path(pending.name)
            try:
                pending.write(data)
                pending.close()
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)

    names = [f"{PREFIX}_{frame:09d}.{extension}"
             for frame in range(ANCHOR - 1110, ANCHOR + 1111, 6)
             for extension in ("png", "json")]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for index, _ in enumerate(pool.map(fetch, names), start=1):
            if index % 100 == 0 or index == len(names):
                print(f"{index}/{len(names)} files", flush=True)


if __name__ == "__main__":
    main()
