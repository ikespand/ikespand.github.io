---
title: "Trying video embeddings for driving data search"
date: 2026-12-07
permalink: /posts/a2d2-video-embedding-search/
tags:
  - Autonomous Driving
  - Embeddings
  - A2D2
excerpt: "Can we find the moment a car drives past a bus just by typing a sentence? Let's try Cosmos-Embed1 and Clipstral on a city drive."
---

## Introduction

In the [vLLM post]({{ '/posts/vllm-win-docker/' | relative_url }}), we used a few A2D2 camera frames to ask a model what was happening on the road. This time, let's try it the other way around. If we have a driving log and type “The ego car drives past an articulated city bus on its left,” can we jump to the right moment?

The setup is simple. We cut the drive into short clips, turn each clip into an embedding, and do the same for the text query. A cosine similarity search gives us timestamps to open and review. For a small trial, a list of vectors is enough.

---

## Setting up the sample drive

I used the front-left camera from A2D2 sequence `20190401_145936`. The preview contains 40 frames, just over a second of driving, so I pulled nearby frames from the same recording. That gives us about 74 seconds to look through, including a stop at a traffic light, a pass by a bus, and a stretch with parked cars on both sides. [Audi A2D2 dataset](https://a2d2-dataset.github.io/) · [AWS Open Data mirror](https://registry.opendata.aws/aev-a2d2/)

<figure>
  <img src="{{ '/assets/a2d2-embeddings/a2d2-front-left.png' | relative_url }}" alt="Front-left camera view with an articulated bus on the left, parked cars on the right, and people on the sidewalk." loading="lazy">
  <figcaption>At +2 s, the camera car is alongside the bus. Original frame 18050 from the Audi Autonomous Driving Dataset, by Audi AG and Geyer et al. <a href="https://creativecommons.org/licenses/by-nd/4.0/">CC BY-ND 4.0</a>.</figcaption>
</figure>

| Model | What it can embed | What I tried |
| :-- | :-- | :-- |
| **NVIDIA Cosmos-Embed1-448p** | Text and video | Eight frames per clip, using the default 448 × 448 resize |
| **Mistral Clipstral** | Multilingual text, images and video | Eight frames for the comparison, then 16 on the longer clips, preserving aspect ratio |
| **Uber EmbedAnythingAV** | Text, video, LiDAR, radar and ego trajectory in the paper | The project still lists its code as coming soon, so I looked at how it uses the extra sensors |

[NVIDIA model card](https://huggingface.co/nvidia/Cosmos-Embed1-448p) · [Mistral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [EmbedAnythingAV project](https://github.com/jacobson15p/EmbedAnythingAV-code)

## Trying a search

Let's start with 2-second clips. I placed their centers two seconds apart and used the same 33 timestamps again for the 4- and 8-second runs. To follow along, grab the [frame fetcher]({{ '/assets/a2d2-embeddings/fetch-a2d2.py' | relative_url }}), [search script]({{ '/assets/a2d2-embeddings/benchmark.py' | relative_url }}) and [queries]({{ '/assets/a2d2-embeddings/queries.json' | relative_url }}), then set up the Python environment in the [run instructions]({{ '/assets/a2d2-embeddings/reproduce.txt' | relative_url }}).

```bash
python fetch-a2d2.py ./front-left

OMP_NUM_THREADS=2 python benchmark.py cosmos ./front-left queries.json cosmos.json \
  --revision f60ec73636eb7c9cc25267367713b7b1b0cffaf3

OMP_NUM_THREADS=2 python benchmark.py clipstral ./front-left queries.json clipstral.json \
  --revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff
```

For the bus query, both models gave me the same first three results with 2-second clips. The timestamps are relative to frame 17990, just before the pass.

```text
1. +2 s   Alongside the bus
2. +4 s   Finishing the pass
3.  0 s   Approaching the bus
```

The other searches were more mixed. Clipstral put the close pedestrian at the top. Cosmos put the moment when the car ahead pulls away at rank 2, compared with rank 11 for Clipstral. For the oncoming car passing on the left, I had to go past the first five results with either model.

## What happens if we use a longer clip?

With eight frames spread over eight seconds, both models put the bus approach first. The bus pass is visible later in that clip, so this is a reasonable result if we want some context. If we want the timestamp to land alongside the bus, the shorter clip is handier. Giving Clipstral 16 frames over the same eight seconds brought the pass back to the top.

Here's how the window sizes compared across all six searches. Higher mAP means the clips I marked as relevant tended to appear earlier in the results.

| Video input | 2 s mAP | 4 s mAP | 8 s mAP |
| :-- | --: | --: | --: |
| Cosmos-Embed1-448p, 8 frames | **0.686** | 0.555 | 0.532 |
| Clipstral, 8 frames | **0.677** | 0.666 | 0.481 |
| Clipstral, 16 frames | — | 0.665 | 0.573 |

<figure>
  <img src="{{ '/assets/a2d2-embeddings/window-sweep.png' | relative_url }}" alt="Mean average precision at 2, 4 and 8 seconds for Cosmos and Clipstral. Both eight-frame runs scored highest at two seconds." loading="lazy">
  <figcaption>The dashed line shows what happens when Clipstral gets 16 frames over the longer clips.</figcaption>
</figure>

I also tried replacing the eight frames of each 4-second clip with eight copies of the middle frame. The score actually improved for both models. A single picture can already tell us a lot about buses, parked cars and red lights. I'd like to try more prompts where the order matters, such as a vehicle pulling away versus pulling up to the same stop line.

On my RTX 5060 Ti under WSL, encoding a 2-second clip took a median of **363 ms for Clipstral** and **806 ms for Cosmos**, including model preprocessing and excluding image decode. Both the worked examples and the timing come from one camera on one drive. I'd start with 2-second clips for this footage and open a little extra video on either side when reviewing a hit. [Cosmos results]({{ '/assets/a2d2-embeddings/cosmos.json' | relative_url }}) · [Clipstral results]({{ '/assets/a2d2-embeddings/clipstral.json' | relative_url }})

---

## What about LiDAR and vehicle motion?

The A2D2 preview already gives us a matching point cloud for each of the 40 camera frames, plus timestamped vehicle signals such as speed and angular velocity. There's a nice example of why this matters right before the bus. The light turns green, but our car is still stopped for a moment. For a query about when the car itself starts moving, speed gives us something concrete to check alongside the video.

EmbedAnythingAV is the one I'd like to try here once its code is available. It embeds point clouds and turns ego motion into short descriptions of phases like braking, stopping and turning. In the paper's nuReasoning example, adding LiDAR to video moved top-result recall from 54.0% to 55.1%. I'd try video plus vehicle speed first for queries about stops and pull-aways, then see where LiDAR helps with objects that are hard to make out in the camera. [EmbedAnythingAV paper](https://arxiv.org/abs/2611.35159) · [Audi A2D2 dataset](https://a2d2-dataset.github.io/)
