# Stage 4 — Temporal Reasoning and Repeated-Search Optimization

## 1. Objective

Run the full public archive (`V1`–`V4`, 240 sampled frames, 1,200 multi-scale embeddings) across all **24 public queries** (`all_public.json`: `Q01`–`Q24`), handle event-order queries (`Q05`, `Q22`, `Q23`, `Q24`) without hardcoding, optimize one measured repeated-search bottleneck, report full benchmark metrics (cold start + 3 warm passes, median & p95, caching disclosed), and document two timestamped failure analyses.

---

## 2. Temporal Event-Order Reasoning (`src/temporal.py`)

Added a general, zero-hardcoding parser and per-clip temporal scorer supporting:
- **`"<target>, before <anchor>"`** (e.g., `Q22`): scores frames `t` using `target(t) + λ · max_{u > t} anchor(u)` within the same video.
- **`"after <anchor>, <target>"`** (e.g., `Q23`): scores frames `t` using `target(t) + λ · max_{u < t} anchor(u)` within the same video.
- **`"<target> after <anchor>"`** (e.g., `Q05`, `Q24`): enforces precedence `u < t`. When absence wording (`"are gone"`, `"is gone"`, `"have left"`) is detected, compound anchors (e.g., `"the bus and bicycle"`) are split and candidate frames must follow all anchor peaks while penalizing frames where any anchor remains strong.

Verification (`CompositionalVerifier`) checks the **requested target clause** rather than the raw temporal conjunction string.

### Key Temporal Results

| Query | Stage 3 (no temporal) | Stage 4 (temporal) | Result |
|---|---|---|---|
| `Q05` (*"...after the bus and bicycle are gone"*) | `V2 @ 19.00s` (`0.2277`) — bus still present | **`V2 @ 56.00s` (`0.2560`, `tile_r1_c0`)** | **FIXED** — shifted `+37s` past bus (`~20s`) and bicycle (`~34s`) |
| `Q21` (*"pedestrian wearing dark clothes, left of red SUV"*) | `V2 @ 49.00s` (`0.3003`, `tile_r1_c1`) | `V2 @ 49.00s` (`0.3003`, `tile_r1_c1`) | Hit — parking lot driveway |
| `Q22` (*"bus crossing in front of orange lift, before cyclist"*) | *(new)* | `NOT_FOUND` (top candidate was **`V2 @ 18.00s`**, `0.2673`) | Retriever hit exact pre-cyclist bus frame; verifier narrowly rejected (`0.2017 < 0.2050`) — see Failure Analysis 1 |
| `Q23` (*"after bending down over black bag, upright at snack table"*) | *(new)* | `V1 @ 27.00s` (`0.2655`, `tile_r1_c0`) | Wrong video (`V1` vs `V4`) — see Failure Analysis 2 |
| `Q24` (*"dark-clothed person... after someone in light blue arrived"*) | *(new)* | **`V3 @ 55.00s` (`0.3222`, `tile_r1_c0`)** | Hit — right gym video `V3`, strictly after `Q12` (`8.0s`) |

Final [answers.json](../answers.json): **24 entries (`20 FOUND`, `4 NOT_FOUND`)**.

---

## 3. Bottleneck Optimization & Benchmark Measurements

### Identified Bottleneck
Profiling repeated search on CPU showed **>99% of per-query latency** was spent re-running the 12-layer CLIP Transformer text encoder inside both retrieval and `CompositionalVerifier`. Matrix-vector cosine scoring over 1,200 float32 vectors took `< 0.1 ms`.

### Change Implemented
Added a bounded in-memory **LRU text-embedding cache** (`OrderedDict`, `max_cache_size=1024`, toggleable via `--text-cache` / `--no-text-cache`) inside `ClipEncoder.encode_texts()`.

> **Caching disclosure:** Only exact text-string embeddings computed during the current process are cached. Unseen queries always incur normal Transformer encoding on first encounter; no queries or answers are pre-computed or hardcoded. Exact float32 vectors are preserved (**zero quality change**).

### Measured Benchmark (`cpu`, `ViT-B-32` / `openai`, `all_public.json` = 24 queries)

Each configuration ran **1 cold start** (load index + load model + 1st query), **1 full warm-up pass** (excluded), and **3 timed warm passes** (72 individual per-query timings including feature extraction, temporal scoring, and verification).

| Configuration | Frames | Embeddings | Disk Size | Index Build | Cold Start | Warm Median | Warm p95 | 24-Query Pass |
|---|---|---|---|---|---|---|---|---|
| **Stage 3 Baseline** (no temporal, no cache) | `240` | `1,200` | `2,609.1 KiB` | `153.53 s` | `4.754 s` | `227.916 ms` | `345.974 ms` | `4,947–6,250 ms` |
| **Stage 4 Temporal** (no text cache) | `240` | `1,200` | `2,609.1 KiB` | `153.53 s` | `4.263 s` | `233.101 ms` | `367.067 ms` | `5,213–6,203 ms` |
| **Stage 4 Temporal + LRU Cache** | `240` | `1,200` | `2,609.1 KiB` | `153.53 s` | `4.388 s` | **`0.964 ms`** | **`4.846 ms`** | **`36.0–38.4 ms`** |

- **Speedup (cached vs. uncached Stage 4):** **`241.8×`** warm median (`233.101 → 0.964 ms`), **`75.7×`** warm p95 (`367.067 → 4.846 ms`), **`~145×`** per full 24-query pass.
- **Temporal overhead (uncached):** only `+5.2 ms` median (`+2.3%`) over Stage 3 baseline.
- Raw benchmark JSONs: [baseline_benchmark.json](results/baseline_benchmark.json), [final_uncached_benchmark.json](results/final_uncached_benchmark.json), [final_cached_benchmark.json](results/final_cached_benchmark.json).

---

## 4. Two Timestamped Failure Analyses

### Failure 1 — `Q22` (`V2 @ 18.00s`, false rejection by `0.0033`)
- **Query:** *"Show the bus crossing in front of the orange lift, before the cyclist appears."*
- **Observed:** Temporal retrieval selected the correct pre-cyclist bus frame **`V2 @ 18.00s`** (`score=0.2673`, well before the cyclist at `34.0s`), but `CompositionalVerifier` rejected it as `NOT_FOUND` because the small secondary phrase `'orange lift'` scored **`0.2017 < min_entity_sim=0.2050`**.
- **Cause & fix:** A brittle hard cutoff on a small background object in a global/tile embedding over-rejects valid moments near the threshold. Scoring small secondary objects with finer crops (`3×3` tiles or detector proposals) and using a soft confidence margin rather than a hard `0.205` cliff would recover `Q22`.

### Failure 2 — `Q23` (`V1 @ 27.00s`, cross-scene anchor dominance)
- **Query:** *"After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."*
- **Observed:** Temporal retrieval returned **`V1 @ 27.00s`** (`score=0.2655`, waiting room) instead of `V4` (snack table hallway).
- **Cause & fix:** The anchor phrase `"bending down over a black bag"` matched `V1` strongly (same action as `Q11`), overpowering the target's trailing location cue `"at the snack table"` in `V4`. Separating **scene/location grounding** from **action/anchor scoring** (e.g., requiring location phrases to score competitively on the candidate clip) would route `Q23` to `V4`.

---

## 5. Tests & CLI Verification

```bash
python -m pytest -v
```

Result: **15 passed in 2.62s** (`test_stage1.py`, `test_stage2.py`, `test_stage3.py`, `test_stage4.py`).

Both required root commands run unchanged on unseen paths and queries:
```bash
python main.py index --videos /path/to/videos --out index
python main.py search --index index --queries /path/to/queries.json --out answers.json
```
