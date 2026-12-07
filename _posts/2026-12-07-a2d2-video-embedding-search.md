---
title: "Trying video embeddings for driving data search"
date: 2026-12-07
permalink: /posts/a2d2-video-embedding-search/
tags:
  - Autonomous Driving
  - Embeddings
  - A2D2
excerpt: "Can we find a car parked on the right just by typing a sentence? Let's try Cosmos, Clipstral and Qwen on three front-center A2D2 recordings."
---

## Introduction

In the [vLLM post]({{ '/posts/vllm-win-docker/' | relative_url }}), we showed a model some front-camera footage and asked what was happening. Let's try going the other way. If we type “The camera car drives past a parked passenger car close to the right side of the road,” which clips do we get back? And what happens if we switch the query to the left side?

We turn each video clip into a vector and do the same for the text. Then we sort the clips by cosine similarity and open the highest results. For a small collection, a matrix of vectors is enough.

## Putting together a few front-center clips

I used only the **front-center camera** (`cam_front_center`) from three A2D2 recordings. In `20190401_145936` the car passes a city bus. In `20190401_121727` we get parked cars alongside a stone building and an oncoming blue truck. In `20180810_150607` we drive along an industrial street with parking bays. Keeping the same camera position gives us a consistent view of the road and its two curbs. I pulled nearby frames from the public mirror to give each scene more context. [Audi A2D2 dataset](https://a2d2-dataset.github.io/) · [AWS Open Data mirror](https://registry.opendata.aws/aev-a2d2/)

<figure style="max-width: 260px; margin: 0.75rem auto 1rem;">
  <a href="{{ '/assets/a2d2-embeddings/a2d2-front-center.png' | relative_url }}" style="width: 100%;">
    <img src="{{ '/assets/a2d2-embeddings/a2d2-front-center.png' | relative_url }}" width="260" alt="Front-center view of the street with a city bus along the left side." loading="lazy" style="margin-bottom: 0.35rem;">
  </a>
  <figcaption>Drawing alongside the bus. Original front-center frame 18020 from Audi A2D2 recording 20190401_145936, by Audi AG and Geyer et al. <a href="https://creativecommons.org/licenses/by-nd/4.0/">CC BY-ND 4.0</a>.</figcaption>
</figure>

| Model | Video input I used |
| :-- | :-- |
| **NVIDIA Cosmos-Embed1-448p** | Eight frames at its default square 448-pixel resize |
| **Mistral Clipstral** | Eight frames with a 448-pixel long edge, preserving aspect ratio |
| **Qwen3-VL-Embedding-2B** | Eight frames, preserving aspect ratio and rounding the dimensions to multiples of 32 around a 448-pixel long edge |

Qwen's 2B checkpoint is the off-the-shelf Qwen video embedder. It gives us a third model to try with the same clips and queries. [Cosmos model card](https://huggingface.co/nvidia/Cosmos-Embed1-448p) · [Clipstral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)

## Try a search

The notebook walks through setup, runs a search on two-second clips, and plays the top result. You can try your own query or switch models to see what comes back. [Open the A2D2 video search notebook on GitHub](https://github.com/ikespand/pyexamples/blob/master/a2d2/a2d2_video_search.ipynb).

Here are the ranks of the first matching clips I found with two-second windows. Rank 1 means the first result matched what I was looking for.

| What we typed | Cosmos | Clipstral | Qwen |
| :-- | --: | --: | --: |
| Bus on the left | 4 | 2 | 2 |
| Parked passenger car on the right | 4 | 1 | 3 |
| Blue truck passing on the left | 2 | 1 | 1 |
| White vehicles in right-side parking bays | 3 | 2 | 2 |
| Pedestrians on the right sidewalk | 1 | 6 | 3 |
| Parked cars on the left, right side clear | 18 | 10 | 26 |

**Parked car on the right.** Clipstral's first three hits all showed cars parked near the stone building. Cosmos found its first match on that same drive at rank 4. Qwen went to the industrial street, where its top clip starts with the white cars in view, but most have slipped out of frame by the center timestamp. Its first labeled match was the +4 s clip at rank 3. When I asked for parked cars on the left with the right side clear, none of the three found a match in its top five.

<figure style="max-width: 260px; margin: 0.75rem auto 1rem;">
  <a href="{{ '/assets/a2d2-embeddings/a2d2-parked-right.png' | relative_url }}" style="width: 100%;">
    <img src="{{ '/assets/a2d2-embeddings/a2d2-parked-right.png' | relative_url }}" width="260" alt="A front-center frame showing parked passenger vehicles on the right." loading="lazy" style="margin-bottom: 0.35rem;">
  </a>
  <figcaption>White cars in the right-side bays at +4 s, the first labeled match in Qwen's results at rank 3 (recording 20180810_150607, frame 301). Original image from Audi A2D2, by Audi AG and Geyer et al. <a href="https://creativecommons.org/licenses/by-nd/4.0/">CC BY-ND 4.0</a>.</figcaption>
</figure>

**Bus, truck and pedestrians.** For the bus query, Qwen opened on the approach at 0 s. Clipstral picked an even earlier view. Both put the clip alongside the bus at +2 s second. For the other queries, Cosmos took me straight to the pedestrians, and Qwen and Clipstral both put the blue truck pass first. The times are relative to each recording's own anchor frame. [Recording timestamps and anchors]({{ '/assets/a2d2-embeddings/scenes.json' | relative_url }})

## What happens if we use a longer clip?

I tried 2-, 4- and 8-second windows around the same 43 timestamps. Each model saw the same eight source frames for a given clip. The table averages all nine queries. Higher mean average precision (mAP) means the labeled matches tend to show up earlier. Encode times are median per clip in BF16 on my RTX 5060 Ti under WSL and include preprocessing after image decode.

| Model | 2 s mAP | 4 s mAP | 8 s mAP | 2 s encode |
| :-- | --: | --: | --: | --: |
| Cosmos-Embed1-448p | 0.507 | 0.404 | 0.365 | 834 ms |
| Clipstral | 0.449 | 0.291 | 0.433 | 321 ms |
| Qwen3-VL-Embedding-2B | 0.516 | 0.383 | 0.356 | 232 ms |

<figure style="max-width: 420px; margin: 0.75rem auto 1rem;">
  <a href="{{ '/assets/a2d2-embeddings/window-sweep.png' | relative_url }}" style="width: 100%;">
    <img src="{{ '/assets/a2d2-embeddings/window-sweep.png' | relative_url }}" width="420" alt="Mean average precision for Cosmos, Clipstral and Qwen at 2, 4 and 8 seconds, using only front-center footage." loading="lazy" style="margin-bottom: 0.35rem;">
  </a>
  <figcaption>Eight frames per clip at each length. Longer windows spread those frames farther apart.</figcaption>
</figure>

**Two seconds was the best starting point here.** All three models had their highest average score at that length. With eight seconds, the same eight frames cover more ground but give us fewer looks at the exact pass. The bus fell from rank 2 to rank 8 with Clipstral and from rank 4 to rank 10 with Cosmos. The same longer window helped Clipstral with the white cars in the industrial parking bays, which moved from rank 2 to rank 1. I'd index short clips for this footage and open a few extra seconds around a hit when I need context.

This is a small trial with three excerpts, one camera view and a handful of searches. Adjacent clips can show the same event, and I judged relevance near the center so each hit would take me to a useful timestamp. I'd look at the clips alongside the score when deciding what to keep. [Cosmos results]({{ '/assets/a2d2-embeddings/cosmos.json' | relative_url }}) · [Clipstral results]({{ '/assets/a2d2-embeddings/clipstral.json' | relative_url }}) · [Qwen results]({{ '/assets/a2d2-embeddings/qwen.json' | relative_url }})

---

## What's next?

A2D2's front-center camera metadata gives us the filename of the corresponding point cloud. The vehicle signals give us a way to check when the camera car stops or moves. **To do:** try EmbedAnythingAV when its inference code and checkpoints are available, and see what LiDAR or ego-motion information adds to video search. [A2D2 sensor documentation](https://a2d2-dataset.github.io/) · [EmbedAnythingAV project](https://github.com/jacobson15p/EmbedAnythingAV-code)
