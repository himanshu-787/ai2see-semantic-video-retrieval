# Stage 1 — Semantic Video Retrieval (Baseline)

## 1. Objective

Build a reproducible, disk-backed semantic video retrieval baseline that indexes each video once and searches the full archive using natural-language queries, returning the single highest-scoring frame `(video_id, time_s, score)` per query.

## 2. System Architecture

```mermaid
flowchart LR
    V["MP4 Videos (V1, V2, ...)"] --> S["Sequential Frame Sampler (1.0 FPS)"]
    S --> E["CLIP ViT-B-32 (openai) Image Encoder"]
    E --> N["L2 Normalization"]
    N --> I["Saved Index (embeddings.npy, metadata.json, manifest.json)"]
    Q["queries.json"] --> T["CLIP ViT-B-32 Text Encoder"]
    T --> TN["L2 Normalization"]
    TN --> SIM["Exact Cosine Similarity (q @ E.T)"]
    I --> SIM
    SIM --> A["answers.json + Contact Sheet + Timelines"]
```

- **Two-process contract:** `main.py index` builds and saves the index once to disk; `main.py search` loads the saved index in a separate process and answers queries without re-indexing.
- **No external vector DB overhead:** With L2-normalized float32 embeddings, exact matrix-vector multiplication in NumPy (`q @ E.T`) gives exact cosine similarity with sub-millisecond scoring and zero FAISS platform compatibility friction.

## 3. Sampling Strategy & Justification

- **Strategy:** Uniform sequential frame sampling at **1.0 FPS** using OpenCV `grab()` to skip intermediate frames and `retrieve()` only on selected indices (`stride = round(fps / sample_fps) = 30` for 30 FPS input).
- **Timestamp preservation:** Each sampled frame stores its exact source frame index and computes `time_s = round(frame_index / fps, 3)` relative to the supplied MP4 start.
- **Why 1.0 FPS for Stage 1:**
  - Keeps memory constant and CPU indexing fast on 1080p clips (60 frames/minute instead of 1,800).
  - Covers the multi-second events in the Stage 1 clips (waiting room, passing bus, cyclist crossing, pedestrian walking) without excessive redundancy.
  - Known trade-off: sub-second actions or precise action start/end boundaries may shift by up to ±0.5s. Higher/adaptive sampling is deferred to later stages.

## 4. Score Meaning

`score` is the **cosine similarity** between the L2-normalized CLIP text embedding and L2-normalized frame embedding, lying in `[-1, 1]`.

> **Important:** CLIP cosine similarity is a **relative ranking score**, not a calibrated probability of presence. Scores around `0.22–0.30` are typical for raw OpenAI `ViT-B-32` image-text matches. A positive score does **not** guarantee the described event is actually present (see Q05 below and Stage 3).

## 5. Measured Run Metrics

| Metric | Value |
|---|---|
| Model architecture | `ViT-B-32` (`open_clip_torch==2.24.0`) |
| Pretrained weights | `openai` (Radford et al., 2021) |
| Device | `cpu` (`torch 2.0.0+cpu`) |
| Videos indexed | `V1.mp4` (1920×1080, 30 fps, 60.0s, 1,800 frames), `V2.mp4` (1920×1080, 30 fps, 60.0s, 1,800 frames) |
| Sample rate | `1.0` FPS (stride 30 frames) |
| Frames processed / indexed | `120` (60 per video) |
| Embedding dimension | `512` (float32, L2-normalized) |
| Index size on disk | `256,069` bytes (`250.1 KiB`) across `embeddings.npy`, `metadata.json`, `manifest.json` |
| Indexing time (cold, includes 354 MB weight download) | `34.02 s` |
| Mean warm query latency (5 queries, after 1 warmup encode) | `83.0 ms/query` |

## 6. Stage 1 Retrieval Results

| Query ID | Query | Video | Time (s) | Score (cosine) | Latency (ms) | Visual Check |
|---|---|---|---|---|---|---|
| `Q01` | Find the indoor waiting area with several rows of benches. | `V1` | `47.00` | `0.2888` | `89.0` | Hit — indoor waiting room with rows of benches |
| `Q02` | Show a large white bus passing through the foreground of a parking lot. | `V2` | `20.00` | `0.2942` | `78.7` | Hit — large white bus centered in foreground |
| `Q03` | Find someone riding a bicycle between parked cars. | `V2` | `34.00` | `0.2863` | `78.5` | Hit — cyclist clearly visible in lot |
| `Q04` | Find a person seated on a pink or red bench near a window. | `V1` | `11.00` | `0.2609` | `87.2` | Hit — person seated on pink/red bench by glass doors |
| `Q05` | Show a pedestrian walking left across the foreground after the bus and bicycle are gone. | `V2` | `19.00` | `0.2220` | `81.9` | **Fail** — bus is still filling the foreground |

### Contact Sheet

![Stage 1 Contact Sheet](results/contact_sheet.png)

Raw top-5 candidates and timing metadata are saved in [search_details.json](results/search_details.json), and per-query similarity curves are in `results/timelines/`.

## 7. Failure Inspection — Q05 (Temporal & Negation Failure)

![Q05 Similarity Timeline](results/timelines/Q05_timeline.png)

- **Observation:** For `Q05` (*"Show a pedestrian walking left across the foreground after the bus and bicycle are gone"*), the baseline returns **`V2 @ 19.00s` (cosine `0.2220`)** — **1 second before** the `Q02` bus peak (`20.00s`) and **15 seconds before** the `Q03` bicycle peak (`34.00s`). Visually, the large white bus dominates the frame.
- **Timeline pattern:** On `V2`, the Q05 curve exhibits **three distinct bumps**:
  1. `15–21s` (peaks at `0.2220` at `19.0s` — **bus present**)
  2. `32–35s` (peaks at `~0.210` at `34.0s` — **bicycle present**)
  3. `48–57s` (peaks at `~0.205` at `57.0s` — **after both have left**)
- **Hypothesis:** Single-frame CLIP behaves like a bag-of-concepts encoder without compositional negation (*"are gone"*) or temporal ordering (*"after"*). The presence of the nouns `"bus"` and `"bicycle"` in the query text boosts similarity to frames that *contain* those objects rather than penalizing them.
- **Verification experiment:** Comparing `V2` cosine similarity against decomposed queries:

| Probe Text | Top-5 `(time_s, cosine)` in `V2` |
|---|---|
| Full `Q05` | `(19.0, 0.2220), (21.0, 0.2204), (20.0, 0.2194), (18.0, 0.2132), (17.0, 0.2108)` |
| `"A large white bus."` | `(18.0, 0.2767), (20.0, 0.2760), (19.0, 0.2759), (17.0, 0.2681), (21.0, 0.2630)` |
| `"A person riding a bicycle."` | `(34.0, 0.2656), (35.0, 0.2587), (33.0, 0.2449), (52.0, 0.2398), (32.0, 0.2346)` |
| `"A pedestrian walking across a parking lot foreground."` (stripped) | **`(52.0, 0.2828), (51.0, 0.2770), (56.0, 0.2714), (49.0, 0.2670), (53.0, 0.2639)`** |

- **Conclusion:** Removing the negated nouns (`"bus"`, `"bicycle"`) immediately shifts retrieval from the bus window (`17–21s`) into the post-bicycle window (`49–56s`). Fixing this properly requires explicit **negative-constraint scoring / object detection** (Stages 2–3) and **temporal event ordering** (Stage 4). Stage 1 intentionally leaves this baseline unmodified so later improvements are directly measurable.

## 8. Limitations (Hand-Off to Stages 2–4)

- **Temporal & negation blindness:** Demonstrated directly by `Q05` (`V2 @ 19.0s`).
- **Global frame resolution:** `ViT-B-32` resizes 1920×1080 frames down to 224×224, shrinking small objects (e.g., distant pedestrians or objects on benches).
- **Static uniform 1 FPS sampling:** May miss brief events or sub-second motion direction cues (e.g., *"walking left"*).
- **Uncalibrated scores & forced `FOUND` status:** Every query currently returns `status: "FOUND"` with no rejection threshold for absent concepts.

## 9. Reproduction

```bash
# 1. Index videos once (writes embeddings.npy, metadata.json, manifest.json)
python main.py index --videos /path/to/videos --out index

# 2. Search in a separate process (reuses saved index)
python main.py search --index index --queries /path/to/queries.json --out answers.json

# Optional: also generate detailed top-5 JSON, contact sheet, and timelines
python main.py search \
  --index index \
  --queries /path/to/queries.json \
  --out answers.json \
  --top-k 5 \
  --details-out stage-1-semantic-retrieval/results/search_details.json \
  --contact-sheet stage-1-semantic-retrieval/results/contact_sheet.png \
  --videos /path/to/videos \
  --timeline-dir stage-1-semantic-retrieval/results/timelines
```
