---
title: "Searching a city drive with video embeddings"
date: 2026-12-07
permalink: /posts/a2d2-video-embedding-search/
tags:
  - Autonomous Driving
  - Embeddings
  - A2D2
excerpt: "A one-drive retrieval pilot comparing Cosmos-Embed1 and Clipstral, with a look at how EmbedAnythingAV adds LiDAR and ego trajectories."
---

On this A2D2 drive, **2-second windows with eight frames** gave the highest text-to-video mean average precision for both models I could run. NVIDIA Cosmos-Embed1-448p scored **0.686 mAP**, and Mistral Clipstral scored **0.677 mAP**. The two ranked the same bus-pass moments first, while Cosmos retrieved more labeled centers in its top five and Clipstral encoded clips faster in this setup.

## One camera, one drive

I started with 40 front-left camera frames from Audi A2D2 sequence `20190401_145936`. The preview spans 1.30 seconds. I extended it on both sides using files from the same camera and recording in the public A2D2 mirror, taking every sixth frame for 371 frames at about 5 fps across 74 seconds. The experiment uses one continuous drive through the same city streets, so adjacent results often show the same event. [Audi A2D2 dataset](https://a2d2-dataset.github.io/) · [AWS Open Data mirror](https://registry.opendata.aws/aev-a2d2/)

<figure>
  <img src="{{ '/assets/a2d2-embeddings/a2d2-front-left.png' | relative_url }}" alt="Front-left view of an articulated city bus on the left, parked cars on the right, and people on the sidewalk." loading="lazy">
  <figcaption>Frame 18050, about two seconds after the time origin. The camera car is alongside the bus. Original camera image from the Audi Autonomous Driving Dataset, by Audi AG and Geyer et al. <a href="https://creativecommons.org/licenses/by-nd/4.0/">CC BY-ND 4.0</a>.</figcaption>
</figure>

## What the three models can index

| Model | Documented inputs | Video representation | A2D2 evaluation |
| :-- | :-- | :-- | :-- |
| **NVIDIA Cosmos-Embed1-448p** | Text and video | 768 dimensions. Optimized for eight frames at 1–2 fps. | Local text-to-video retrieval |
| **Mistral Multimodal Embed 1B (Clipstral)** | Multilingual text, images and video | 1,024 dimensions. Spatio-temporal encoder, trained with 16 frames per clip. | Local text-to-video retrieval |
| **Uber EmbedAnythingAV** | Text, video, LiDAR, radar and ego trajectory in the research system | Qwen3-VL-Embedding backbone. The supervised version adapts its video path with LoRA. | Published research only. The project lists the code as coming soon and I found no public checkpoint. |

[NVIDIA model card](https://huggingface.co/nvidia/Cosmos-Embed1-448p) · [Mistral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [EmbedAnythingAV paper](https://arxiv.org/abs/2611.35159) · [EmbedAnythingAV code repository](https://github.com/jacobson15p/EmbedAnythingAV-code)

## Retrieval setup

I indexed 33 candidate centers, two seconds apart from −32 s to +32 s relative to frame 17990. For each center I built 2-, 4- and 8-second windows. Both models saw eight RGB frames sampled at matching timestamps for each window. I also ran Clipstral with 16 frames over 4 and 8 seconds, where the 5 fps source samples can supply distinct frames. Cosmos used its default 448 × 448 resize and Clipstral used its 448-pixel long edge with aspect ratio preserved. Text prompts were identical and rankings were computed independently inside each model's embedding space using cosine similarity.

I labeled the same candidate centers for every duration, based on the event visible at or immediately around each center. A long clip can include the event toward its edge and still score as a false positive if its center marks a different moment. That trade-off matters when a search result needs to take a reviewer straight to an event. The six queries and their positive centers are in the [label file]({{ '/assets/a2d2-embeddings/queries.json' | relative_url }}).

Mean average precision (mAP) rewards putting all relevant centers near the top. Mean reciprocal rank (MRR) focuses on how quickly the first relevant center appears. Recall@5 measures the fraction of labeled centers found in the first five results, averaged across queries. Median encode time measures preprocessing and one video forward pass in BF16 on a GeForce RTX 5060 Ti under WSL. It excludes disk decode, model loading and index construction.

## What the window sweep found

| Model | Window | Frames | mAP | MRR | Recall@5 | Median encode |
| :-- | --: | --: | --: | --: | --: | --: |
| Cosmos-Embed1-448p | 2 s | 8 | 0.686 | 0.681 | 0.743 | 806 ms |
| Cosmos-Embed1-448p | 4 s | 8 | 0.555 | 0.579 | 0.743 | 812 ms |
| Cosmos-Embed1-448p | 8 s | 8 | 0.532 | 0.528 | 0.576 | 787 ms |
| Clipstral | 2 s | 8 | 0.677 | 0.692 | 0.549 | 363 ms |
| Clipstral | 4 s | 8 | 0.666 | 0.692 | 0.528 | 314 ms |
| Clipstral | 8 s | 8 | 0.481 | 0.472 | 0.410 | 311 ms |
| Clipstral | 4 s | 16 | 0.665 | 0.692 | 0.556 | 748 ms |
| Clipstral | 8 s | 16 | 0.573 | 0.609 | 0.549 | 739 ms |

<figure>
  <img src="{{ '/assets/a2d2-embeddings/window-sweep.png' | relative_url }}" alt="Line chart of mean average precision across 2-, 4- and 8-second windows for the settings in the table." loading="lazy">
  <figcaption>Eight frames give the matched comparison. The dashed series shows Clipstral with 16 frames.</figcaption>
</figure>

**Longer windows shifted the bus result earlier.** With 2-second clips, the two highest-ranked results for the bus query were the labeled centers at +2 and +4 seconds for both models. With 8 seconds and the same eight frames, both instead put +0 seconds first. The longer clip includes part of the pass even though its center marks the approach. Clipstral recovered the two top hits with 16 frames over 8 seconds, though its overall mAP stayed below the 2-second result.

**The models struggled with the oncoming-car pass.** In the 2-second runs, Cosmos found the first relevant lead-car pull-away at rank 2 and Clipstral at rank 11. For the close pedestrian, Clipstral ranked the labeled center first, while Cosmos put it second behind a different moment with a person near the street. Neither model brought the close oncoming-car pass into the first five results at that window length.

**At four seconds, repeating the center frame improved mAP for both encoders.** Cosmos went from 0.555 to 0.618, and Clipstral went from 0.666 to 0.689. Reversing the same eight frames left Cosmos at 0.555 after rounding and lowered Clipstral to 0.570. The fixed-center labels favor appearance cues for several queries, so these controls show how the rankings respond to changing the input. They leave open how reliably either encoder recognizes the direction of an action.

For this kind of search, I would start with **2-second clips** to localize brief events, then attach more footage around each hit for review. The two-second setting samples roughly four frames per second, so it is denser than NVIDIA's documented 1–2 fps starting point. For a larger test, I would retain the 4- and 8-second settings and evaluate both window duration and frame count on held-out drives. [NVIDIA model card](https://huggingface.co/nvidia/Cosmos-Embed1-448p) · [Mistral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)

## Where LiDAR and ego trajectory fit

All 40 preview frames have a matching front-left point-cloud file named in the camera metadata. The point clouds include XYZ, per-point timestamps and reflectance. The same drive has timestamped vehicle speed, angular velocity and acceleration, which can be aligned with the camera and LiDAR. Vehicle speed identifies a hard negative for the red-light query. The ego car is still stopped at −8 s and −6 s, after the traffic light has turned green. The published paper encodes LiDAR with a point-cloud tower and learned projector, and writes ego motion as structured text describing phases such as slowing, stopping and turning. Neither released video model documents a raw LiDAR or numeric trajectory input. [Audi A2D2 dataset](https://a2d2-dataset.github.io/) · [EmbedAnythingAV paper, sections 3 and D](https://arxiv.org/html/2611.35159v1)

In EmbedAnythingAV's nuReasoning validation set, video reached 54.0% R@1 and video plus LiDAR reached 55.1%. Adding the trajectory to video alone yielded 53.9%. On CASCADE, the paper reports mAP of 0.111 for its Qwen video reference and 0.115 for video fused with LiDAR or trajectory. Those results suggest testing LiDAR on queries about geometry and occlusion, and trajectory on queries about ego behavior such as stopping or turning. To measure a sensor's incremental value, compare video-only, sensor-only and late fusion on the same aligned windows, with fusion weights chosen on separate drives. [EmbedAnythingAV paper, Tables 1–3](https://arxiv.org/html/2611.35159v1#S4.T1)

## What this pilot can establish

The candidates come from one front-left camera on one drive. The longer windows overlap, the queries were written after viewing the footage and before scoring, and one long stop or pass can account for several hits. The scores describe retrieval on this scene. Choosing a fleet-wide window or comparing performance across weather, camera views and rare events requires held-out drives. In an operational index, keep the exact timestamps and merge overlapping hits from the same event before sending clips for review.

[Reproduction instructions]({{ '/assets/a2d2-embeddings/reproduce.txt' | relative_url }}) · [Frame fetcher]({{ '/assets/a2d2-embeddings/fetch-a2d2.py' | relative_url }}) · [Benchmark script]({{ '/assets/a2d2-embeddings/benchmark.py' | relative_url }}) · [Cosmos scores]({{ '/assets/a2d2-embeddings/cosmos.json' | relative_url }}) · [Clipstral scores]({{ '/assets/a2d2-embeddings/clipstral.json' | relative_url }})
