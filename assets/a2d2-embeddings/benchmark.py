"""Rank timestamped A2D2 front-center clips by cosine similarity to text queries."""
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
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer, Qwen3VLModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel

MODELS = {
    "cosmos": "nvidia/Cosmos-Embed1-448p",
    "clipstral": "mistralai/Mistral-Multimodal-Embed-1B",
    "qwen": "Qwen/Qwen3-VL-Embedding-2B",
}
WINDOWS = (2, 4, 8)
FRAMES = 8
QWEN_QUERY = "Given a driving-scene description, retrieve a video that matches it."


def load_frames(camera_dir, anchor_frame):
    records = []
    for path in camera_dir.glob("*_camera_frontcenter_*.png"):
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["cam_name"] != "front_center":
            raise ValueError(f"{path} does not contain front-center camera metadata")
        records.append((metadata["cam_tstamp"], path))
    records.sort()
    anchor = next((t for t, path in records if int(path.stem.split("_")[-1]) == anchor_frame), None)
    if anchor is None:
        raise ValueError(f"Front-center anchor frame {anchor_frame} is missing in {camera_dir}")
    return [(round((t - anchor) / 1e6, 6), path) for t, path in records]


@lru_cache(maxsize=96)
def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def sample_frames(records, center, duration, count):
    times = [t for t, _ in records]
    # Midpoint of each time bin. Leave an equal margin at both window edges.
    offsets = (np.arange(count) + 0.5) / count - 0.5
    targets = center + duration * offsets
    result = []
    for target in targets:
        index = bisect_left(times, target)
        nearby = range(max(0, index - 1), min(len(times), index + 1))
        nearest = min(nearby, key=lambda i: abs(times[i] - target))
        if abs(times[nearest] - target) > 0.15:
            raise ValueError(f"No sampled frame within 150 ms of {target:.3f}s")
        result.append(records[nearest][1])
    if len(set(result)) != count:
        raise ValueError(f"{center}s clip has fewer than {count} distinct sampled frames")
    return result


class QwenEmbeddingWeights(Qwen3VLPreTrainedModel):
    # The checkpoint stores the embedding backbone under the "model." prefix.
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()


class Encoder:
    def __init__(self, backend, revision, device):
        self.backend = backend
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        repo = MODELS[backend]
        options = {"trust_remote_code": True, "revision": revision}
        if backend == "qwen":
            checkpoint, info = QwenEmbeddingWeights.from_pretrained(
                repo, revision=revision, dtype=self.dtype, output_loading_info=True
            )
            if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
                raise RuntimeError(f"Qwen weights did not match the embedding backbone: {info}")
            self.model = checkpoint.model.eval().to(device)
            self.processor = AutoProcessor.from_pretrained(repo, revision=revision, padding_side="right")
            return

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
        elif self.backend == "clipstral":
            inputs = self.tokenizer(phrases, padding=True, return_tensors="pt").to(self.device)
            embeddings = self.model.get_text_features(inputs.input_ids, inputs.attention_mask)
        else:
            embeddings = self.qwen_embed(
                [[{"type": "text", "text": phrase}] for phrase in phrases],
                instruction=QWEN_QUERY,
            )
        return F.normalize(embeddings.float())

    def qwen_embed(self, contents, instruction="Represent the user's input.", **video_inputs):
        conversations = [
            [
                {"role": "system", "content": [{"type": "text", "text": instruction}]},
                {"role": "user", "content": content},
            ]
            for content in contents
        ]
        prompts = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(text=prompts, padding=True, return_tensors="pt", **video_inputs)
        inputs = inputs.to(self.device, dtype=self.dtype)
        hidden = self.model(**inputs, use_cache=False).last_hidden_state
        positions = inputs.attention_mask.shape[1] - 1 - inputs.attention_mask.flip(1).argmax(1)
        return hidden[torch.arange(hidden.shape[0], device=self.device), positions]

    def video(self, frames, duration):
        if self.backend == "cosmos":
            video = np.stack([np.asarray(frame) for frame in frames])[None].transpose(0, 1, 4, 2, 3)
            inputs = self.processor(videos=video).to(self.device, dtype=self.dtype)
            embeddings = self.model.get_video_embeddings(**inputs).visual_proj
        elif self.backend == "clipstral":
            pixels = self.processor(frames)["pixel_values"]
            video = torch.stack(pixels).to(self.device, dtype=self.dtype)
            embeddings = self.model.get_video_features([video])
        else:
            scaled = [frame.resize(self.qwen_size(frame.size), Image.Resampling.BICUBIC) for frame in frames]
            embeddings = self.qwen_embed(
                [[{"type": "video"}]],
                videos=[np.stack([np.asarray(frame) for frame in scaled])],
                do_sample_frames=False,
                video_metadata=[{
                    "fps": len(frames) / duration,
                    "frames_indices": list(range(len(frames))),
                    "total_num_frames": len(frames),
                    "duration": duration,
                }],
            )
        return F.normalize(embeddings.float())

    @staticmethod
    def qwen_size(size):
        scale = 448 / max(size)
        return tuple(max(32, round(side * scale / 32) * 32) for side in size)


def score(cosines, candidates, labels):
    positives = {(scene, second) for scene, seconds in labels.items() for second in seconds}
    if not positives or not positives <= set(candidates):
        raise ValueError(f"Unknown or empty positive timestamps: {labels}")
    ranked = sorted(zip(candidates, cosines), key=lambda pair: (-pair[1], pair[0]))
    hits = [rank for rank, (key, _) in enumerate(ranked, 1) if key in positives]
    return {
        "ap": sum(index / rank for index, rank in enumerate(hits, 1)) / len(hits),
        "first_rank": hits[0],
        "hit_at_5": int(hits[0] <= 5),
        "recall_at_5": sum(rank <= 5 for rank in hits) / len(hits),
        "top5": [
            {"scene": key[0], "center_seconds": key[1], "relevant": key in positives, "cosine": cosine}
            for key, cosine in ranked[:5]
        ],
        "cosines": cosines,
    }


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def run(args):
    scenes = json.loads(args.scenes.read_text())
    queries = json.loads(args.queries.read_text())
    records = {scene: load_frames(args.camera_dir / scene, spec["anchor_frame"])
               for scene, spec in scenes.items()}
    candidates = [(scene, center) for scene, spec in scenes.items() for center in spec["centers_seconds"]]
    result = {
        "model": MODELS[args.backend],
        "camera": "cam_front_center",
        "revision": args.revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "dtype": None,
        "candidates": [{"scene": scene, "center_seconds": center} for scene, center in candidates],
        "settings": [],
    }
    encoder = Encoder(args.backend, args.revision, args.device)
    result["dtype"] = str(encoder.dtype)
    texts = encoder.text([query["text"] for query in queries])

    for duration in args.windows:
        samples = [sample_frames(records[scene], center, duration, FRAMES) for scene, center in candidates]
        encoder.video([load_image(path) for path in samples[0]], duration)
        sync(args.device)
        clips = []
        timings = []
        for paths in samples:
            frames = [load_image(path) for path in paths]
            start = perf_counter()
            clips.append(encoder.video(frames, duration))
            sync(args.device)
            timings.append((perf_counter() - start) * 1000)
        similarities = (texts @ torch.cat(clips).T).cpu().tolist()
        items = [{**query, **score(row, candidates, query["positive_centers"])}
                 for query, row in zip(queries, similarities)]
        setting = {
            "duration_seconds": duration,
            "frames": FRAMES,
            "median_encode_ms": median(timings),
            "sampled_frame_ids": [[int(path.stem.split("_")[-1]) for path in paths] for paths in samples],
            "map": float(np.mean([item["ap"] for item in items])),
            "mrr": float(np.mean([1 / item["first_rank"] for item in items])),
            "hit_at_5": float(np.mean([item["hit_at_5"] for item in items])),
            "recall_at_5": float(np.mean([item["recall_at_5"] for item in items])),
            "queries": items,
        }
        result["settings"].append(setting)
        print(f"{duration}s {FRAMES} frames: mAP {setting['map']:.3f}", flush=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=MODELS)
    parser.add_argument("camera_dir", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=Path, default=Path(__file__).with_name("scenes.json"))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--windows", nargs="+", type=int, choices=WINDOWS, default=WINDOWS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
