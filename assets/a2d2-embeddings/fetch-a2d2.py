"""Download sparse A2D2 front-center frame and timestamp pairs from the public mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

MIRROR = "https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com"


def frame_name(scene, frame_id):
    return f"{scene.replace('_', '')}_camera_frontcenter_{frame_id:09d}"


def download_frames(output, scenes, preview=None, workers=16):
    files = []
    for scene, spec in scenes.items():
        remote = f"camera_lidar/{scene}/camera/cam_front_center"
        folder = output / scene
        folder.mkdir(parents=True, exist_ok=True)
        start, stop = spec["sample_offsets"]
        for offset in range(start, stop + 1, 6):
            name = frame_name(scene, spec["anchor_frame"] + offset)
            files.extend((folder / f"{name}.{extension}", remote) for extension in ("png", "json"))

    def fetch(item):
        out, remote = item
        if out.exists():
            return
        local = preview / remote / out.name if preview else None
        if local and local.is_file():
            data = local.read_bytes()
        else:
            for attempt in range(4):
                try:
                    with urlopen(f"{MIRROR}/{remote}/{out.name}", timeout=60) as response:
                        data = response.read()
                    break
                except (OSError, IncompleteRead):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as pending:
            temp = Path(pending.name)
            try:
                pending.write(data)
                pending.close()
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(fetch, files), start=1):
            if index % 100 == 0 or index == len(files):
                print(f"{index}/{len(files)} files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=Path, default=Path(__file__).with_name("scenes.json"))
    parser.add_argument("--preview", type=Path, help="Local a2d2-preview root, if available")
    args = parser.parse_args()
    download_frames(args.output, json.loads(args.scenes.read_text()), args.preview)
