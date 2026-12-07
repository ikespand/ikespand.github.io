"""Rank timestamped A2D2 front-left clips by cosine similarity to text queries."""
import argparse
from bisect import bisect_left
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer

ANCHOR = 17990
CENTERS = list(range(-32, 33, 2))
MODELS = {
    "cosmos": "nvidia/Cosmos-Embed1-448p",
    "clipstral": "mistralai/Mistral-Multimodal-Embed-1B",
}
SETTINGS = [(2, 8, "forward"), (4, 8, "forward"), (8, 8, "forward"),
            (4, 8, "still"), (4, 8, "reverse")]


def load_frames(camera_dir):
    records = []
    for path in camera_dir.glob("*_camera_frontleft_*.png"):
        metadata = json.loads(path.with_suffix(".json").read_text())
        records.append((metadata["cam_tstamp"], path))
    records.sort()
    anchor = next(t for t, path in records if int(path.stem.split("_")[-1]) == ANCHOR)
    return [(round((t - anchor) / 1e6, 6), path) for t, path in records]


@lru_cache(maxsize=32)
def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def sample_frames(records, center, duration, count, order):
    times = [t for t, _ in records]
    # Midpoint of each time bin. Leave an equal margin at both window edges.
    offsets = (np.arange(count) + 0.5) / count - 0.5
    targets = center + duration * offsets
    if order == "still":
        targets.fill(center)
    elif order == "reverse":
        targets = targets[::-1]
    result = []
    for target in targets:
        index = bisect_left(times, target)
        nearby = range(max(0, index - 1), min(len(times), index + 1))
        nearest = min(nearby, key=lambda i: abs(times[i] - target))
        if abs(times[nearest] - target) > 0.15:
            raise ValueError(f"No sampled frame within 150 ms of {target:.3f}s")
        result.append(records[nearest][1])
    return result


class Encoder:
    def __init__(self, backend, revision, device):
        self.backend = backend
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        repo = MODELS[backend]
        options = {"trust_remote_code": True, "revision": revision}
        self.model = AutoModel.from_pretrained(repo, dtype=self.dtype, **options).eval().to(device)
        if backend == "cosmos":
            # Cast the remaining floating-point buffers as in NVIDIA's CUDA example.
            self.model.to(dtype=self.dtype)
            self.processor = AutoProcessor.from_pretrained(repo, **options)
        else:
            self.processor = AutoImageProcessor.from_pretrained(repo, size=448, **options)
            self.tokenizer = AutoTokenizer.from_pretrained(repo, **options)

    def text(self, phrases):
        if self.backend == "cosmos":
            inputs = self.processor(text=phrases).to(self.device)
            embeddings = self.model.get_text_embeddings(**inputs).text_proj
        else:
            inputs = self.tokenizer(phrases, padding=True, return_tensors="pt").to(self.device)
            embeddings = self.model.get_text_features(inputs.input_ids, inputs.attention_mask)
        return F.normalize(embeddings.float())

    def video(self, frames):
        if self.backend == "cosmos":
            video = np.stack([np.asarray(frame) for frame in frames])[None].transpose(0, 1, 4, 2, 3)
            inputs = self.processor(videos=video).to(self.device, dtype=self.dtype)
            embeddings = self.model.get_video_embeddings(**inputs).visual_proj
        else:
            pixels = self.processor(frames)["pixel_values"]
            video = torch.stack(pixels).to(self.device, dtype=self.dtype)
            embeddings = self.model.get_video_features([video])
        return F.normalize(embeddings.float())


def score(cosines, positive_centers):
    if not positive_centers or not set(positive_centers) <= set(CENTERS):
        raise ValueError(f"Invalid positives: {positive_centers}")
    ranked = sorted(zip(CENTERS, cosines), key=lambda pair: (-pair[1], pair[0]))
    hits = [rank for rank, (center, _) in enumerate(ranked, 1) if center in positive_centers]
    return {
        "ap": sum(index / rank for index, rank in enumerate(hits, 1)) / len(hits),
        "first_rank": hits[0],
        "hit_at_5": int(hits[0] <= 5),
        "recall_at_5": sum(rank <= 5 for rank in hits) / len(hits),
        "top5": [{"center": center, "cosine": cosine} for center, cosine in ranked[:5]],
        "cosines": cosines,
    }


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def run(args):
    records = load_frames(args.camera_dir)
    queries = json.loads(args.queries.read_text())
    encoder = Encoder(args.backend, args.revision, args.device)
    texts = encoder.text([query["text"] for query in queries])
    configs = SETTINGS + ([(4, 16, "forward"), (8, 16, "forward")]
                          if args.backend == "clipstral" else [])
    result = {
        "model": MODELS[args.backend],
        "revision": encoder.model.config._commit_hash or args.revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "dtype": str(encoder.dtype),
        "centers_seconds": CENTERS,
        "settings": [],
    }
    # Warm the model once before measuring each frame-count shape. Decode happens outside timing.
    for duration, count, order in configs:
        clips = []
        timings = []
        samples = {center: sample_frames(records, center, duration, count, order) for center in CENTERS}
        warm_frames = [load_image(path) for path in samples[0]]
        encoder.video(warm_frames)
        sync(args.device)
        for center in CENTERS:
            frames = [load_image(path) for path in samples[center]]
            start = perf_counter()
            clips.append(encoder.video(frames))
            sync(args.device)
            timings.append((perf_counter() - start) * 1000)
        similarities = (texts @ torch.cat(clips).T).cpu().tolist()
        items = [{**query, **score(row, query["positive_centers"])}
                 for query, row in zip(queries, similarities)]
        setting = {
            "duration_seconds": duration, "frames": count, "order": order,
            "median_encode_ms": median(timings),
            "sampled_frame_ids": {str(center): [int(path.stem.split("_")[-1]) for path in paths]
                                  for center, paths in samples.items()},
            "map": float(np.mean([item["ap"] for item in items])),
            "mrr": float(np.mean([1 / item["first_rank"] for item in items])),
            "hit_at_5": float(np.mean([item["hit_at_5"] for item in items])),
            "recall_at_5": float(np.mean([item["recall_at_5"] for item in items])),
            "queries": items,
        }
        result["settings"].append(setting)
        print(f"{duration}s {count} frames {order}: mAP {setting['map']:.3f}", flush=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=MODELS)
    parser.add_argument("camera_dir", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
