# Stage 2 — Small Objects and Interactions

## 1. Objective

Extend the video archive to all four clips (`V1`–`V4`, 1 minute each at 30 FPS) and all 13 queries (`Q01`–`Q13`), evaluate the **frozen Stage 1 baseline first**, diagnose a real miss in the original footage, predict the effect of a targeted improvement, implement it while keeping the Checkpoint 1 CLI contract unchanged, and measure gains, regressions, and compute/memory cost.

---

## 2. Frozen Stage 1 Baseline & Failure Diagnosis (`Q08`)

Before editing any code, the unmodified Stage 1 global CLIP (`ViT-B-32`, `openai`, 1.0 FPS) pipeline was run against `V1`–`V4` and `Q01`–`Q13`:
- Baseline answers: [results/baseline_answers.json](results/baseline_answers.json)
- Baseline top-5 details: [results/baseline_details.json](results/baseline_details.json)
- Baseline contact sheet: [results/baseline_contact_sheet.png](results/baseline_contact_sheet.png)

### Diagnosed Miss — `Q08`
- **Query:** *"Find the silver drink dispensers on a table near the gym bleachers."*
- **Stage 1 baseline output:** `V4 @ 12.00s` (`score=0.2545`) — **wrong video!** `V4` is a locker hallway with a snack table and **no gym bleachers**.
- **Inspection of original footage (`V3`):** Zooming into the left side of `V3` (`0%–50%` width, `35%–85%` height at `t=8.0s`) clearly shows two silver drink dispensers and metal thermoses on a white folding table directly next to the red gym bleachers.
- **Why Stage 1 missed it:** `ViT-B-32` resizes the entire `1920×1080` gym frame down to `224×224`. At global scale, the drink dispensers shrink to a tiny cluster drowned out by the large wooden basketball court and ceiling, while `V4`'s hallway table occupies a larger fraction of its frame.

### Prediction Before Changing Code
Adding **multi-scale overlapping tile indexing** (`1 global + 2×2 overlapping tiles`, `0.2` overlap fraction, giving each tile ~`2.8×` more effective pixel area after resizing) with blended scoring (`0.7 × max_view + 0.3 × global`):
1. The lower-left tile (`tile_r1_c0`) of `V3` will frame the red bleachers and drink table directly, boosting `V3` above the `V4` hallway distractor for `Q08`.
2. Global scene queries (`Q01`, `Q02`) will stay anchored by the `0.3` global weight with minimal/no regression.
3. Indexing cost will increase roughly `5×` in embeddings/bytes and ~`3.5–5×` in CPU time; warm query latency will change minimally because text encoding dominates.

---

## 3. Implementation Summary

Keeping the exact Checkpoint 1 CLI contract (`python main.py index ...` and `python main.py search ...`):
- **`src/video_processor.py`**: Added `FrameView` and `generate_multiscale_views(image, tile_grid=2, tile_overlap=0.2)` yielding 1 global frame + 4 overlapping tiles (`[0.0, 0.6]` and `[0.4, 1.0]` per axis so center-line objects are never split).
- **`src/video_index.py`**: Extended `FrameRecord` with optional `region` (`"global"` / `"tile_r{r}_c{c}"`) and normalized `bbox`, defaulting cleanly for legacy Stage 1 indexes.
- **`src/retrieval.py`**: Added `aggregate_frame_scores(..., fusion="blend", global_weight=0.3)` so each `(video_id, frame_index)` is scored once and deduplicated in top-K.
- **`src/visualization.py`**: Contact sheets now draw a green box around the winning tile region; added `build_before_after_comparison(...)`.
- **`main.py`**: Added optional `--tile-grid` (default `2`), `--tile-overlap` (default `0.2`), `--fusion` (default `blend`), and `--global-weight` (default `0.3`).
- **`tests/test_stage2.py`**: Added automated regression tests verifying overlapping tile coverage, localized small-object tile recovery beating a global distractor (modeling `Q08`), frame deduplication, and legacy Stage 1 record loading.

---

## 4. Before vs. After Comparison (`Q01`–`Q13`)

| Query | Stage 1 Baseline (`global`) | Stage 2 Multi-Scale (`1 global + 2×2 tiles, blend`) | Change / Assessment |
|---|---|---|---|
| `Q01` | `V1 @ 47.0s` (`0.2888`) | `V1 @ 47.0s` (`0.2888`, `global`) | Unchanged — hit preserved |
| `Q02` | `V2 @ 20.0s` (`0.2942`) | `V2 @ 20.0s` (`0.2942`, `global`) | Unchanged — hit preserved |
| `Q03` | `V2 @ 34.0s` (`0.2863`) | `V2 @ 34.0s` (`0.3060`, `tile_r1_c0`) | **Improved score** (`+0.0197`), tile centers cyclist |
| `Q04` | `V1 @ 11.0s` (`0.2609`) | `V1 @ 10.0s` (`0.2742`, `tile_r0_c0`) | Same window, tile zooms onto bench/doors (`+0.0133`) |
| `Q05` | `V2 @ 19.0s` (`0.2220`) | `V2 @ 19.0s` (`0.2277`, `tile_r1_c1`) | Still fails (temporal/negation limitation, not resolution — Stage 4) |
| `Q06` | `V1 @ 57.0s` (`0.2216`) | `V1 @ 54.0s` (`0.2551`, `tile_r1_c0`) | Tile zooms onto black bench (`+0.0335`) |
| `Q07` | `V2 @ 55.0s` (`0.2395`) | `V2 @ 55.0s` (`0.2395`, `global`) | Unchanged — hydrant remains very small even in a 2×2 tile |
| **`Q08`** | **`V4 @ 12.0s` (`0.2545`)** | **`V3 @ 17.0s` (`0.2888`, `tile_r1_c0`)** | **FIXED** — recovered gym bleachers + silver dispensers (`+0.0343`) |
| `Q09` | `V4 @ 21.0s` (`0.2887`) | `V4 @ 51.0s` (`0.3045`, `tile_r1_c1`) | Tile focuses folding table + orange packets (`+0.0158`) |
| `Q10` | `V3 @ 0.0s` (`0.3084`) | `V3 @ 33.0s` (`0.3099`, `tile_r1_c1`) | **Minor spatial regression** — bottom-right tile crops out the left floor region referenced by *"to the left of the entire block of chairs"* |
| `Q11` | `V1 @ 4.0s` (`0.2792`) | `V1 @ 5.0s` (`0.2881`, `tile_r1_c0`) | Same window (`+0.0089`), tile focuses foreground bench |
| `Q12` | `V3 @ 8.0s` (`0.2821`) | `V3 @ 8.0s` (`0.3081`, `tile_r1_c0`) | **Improved score** (`+0.0260`), tile centers bleachers & drinks table |
| `Q13` | `V4 @ 58.0s` (`0.2943`) | `V4 @ 58.0s` (`0.2943`, `global`) | Unchanged — hit preserved |

### Visual Comparisons

![Before vs After Comparison](results/before_after_comparison.png)

![Stage 2 Contact Sheet](results/stage2_contact_sheet.png)

---

## 5. Regressions & Trade-Offs Observed

1. **Spatial-context cropping (`Q10`):** On `Q10` (*"person in a red top standing on the wooden gym floor to the left of the entire block of chairs"*), Stage 1 picked `V3 @ 0.0s` (global) where the entire gym layout and red-top person are visible. Under Stage 2, `tile_r1_c1` scored slightly higher (`0.3099` vs `0.3084`) by zooming into the block of chairs, cropping away the left side of the floor. Raising `global_weight` or using relational/object-aware scoring can mitigate this.
2. **Very small distant objects (`Q07`):** A `2×2` grid (~`2.8×` area zoom) is still too coarse for a distant fire hydrant at the edge of a wide parking lot (`V2 @ 55.0s` stayed global). Finer tiling (`3×3`) or an object detector proposal cropper (e.g., YOLO/OWLv2) is needed for truly tiny objects.
3. **Temporal / negation failure unchanged (`Q05`):** As predicted, tiling cannot fix *"after the bus and bicycle are gone"* because CLIP still lacks negation and event order.

---

## 6. Compute & Memory Cost

| Metric | Stage 1 Baseline (`global`) | Stage 2 Multi-Scale (`1 + 2×2`) | Ratio / Delta |
|---|---|---|---|
| Sampled frames (`V1`–`V4` @ 1 FPS) | `240` | `240` | `1.00×` |
| Indexed embeddings (`dim=512`, float32) | `240` | `1,200` | `5.00×` |
| Index size on disk | `499.7 KiB` | `2,609.1 KiB` (`2.55 MiB`) | `5.22×` |
| Indexing time (CPU, warm weights) | `42.06 s` | `153.53 s` | `3.65×` |
| Mean warm query latency (13 queries, CPU) | `86.4 ms` | `97.8 ms` | `+11.4 ms` (`+13.2%`) |

Multi-scale tiling adds `3.65×` offline indexing time and `5.22×` disk space (still only `2.55 MiB` for 4 minutes of 1080p video) while keeping online query latency under `100 ms` on CPU.

---

## 7. Automated Tests

```bash
python -m pytest -v
```

Result: **8 passed in 2.40s** (5 from `tests/test_stage1.py` + 3 new regression tests in `tests/test_stage2.py`).
