# Changelog

All notable changes across assessment checkpoints are recorded here.

## [Stage 4] — 2026-12-23
### Added
- `src/temporal.py`: General temporal event-order parser and per-clip scorer handling `after`, `before`, and compound `after ... are gone` queries without hardcoding.
- Bounded in-memory LRU text-embedding cache (`max_cache_size=1024`) inside `ClipEncoder.encode_texts()` for repeated queries (`--text-cache` / `--no-text-cache`).
- CLI flags `--temporal` / `--no-temporal` and `--text-cache` / `--no-text-cache` in `main.py`.
- Unit tests in `tests/test_stage4.py` (15 total tests passing across all 4 stages).
- Stage 4 report and raw benchmark JSONs under `stage-4-temporal-reasoning/` (`README.md`, `baseline_benchmark.json`, `final_uncached_benchmark.json`, `final_cached_benchmark.json`, `stage4_details.json`).
### Changed
- Updated root `answers.json` across all 24 public queries (`20 FOUND`, `4 NOT_FOUND`); `Q05` fixed (`V2 @ 19.0s → 56.0s`).
- Updated `README.md` and `AGENT_LOG.md`.

## [Stage 3] — 2026-12-23
### Added
- `src/verifier.py`: Zero-hardcoding compositional verification gate (`CompositionalVerifier`, `extract_key_phrases`, `extract_color_targets`) rejecting queries whose weakest distinctive target phrase falls below `min_entity_sim=0.205` (or `raw_score < 0.215`).
- CLI flags `--reject` / `--no-reject`, `--min-entity-sim`, and `--min-raw-score` in `main.py` (rejection enabled by default; returns `{"id":"...","status":"NOT_FOUND"}`).
- Unit tests in `tests/test_stage3.py` (12 total tests passing).
- Stage 3 artifacts under `stage-3-negative-queries/` (`README.md`, frozen baseline & Stage 3 JSONs, contact sheet for `Q01`–`Q20`).
### Changed
- Updated root `answers.json` across `Q01`–`Q20` (`17 FOUND`, `3 NOT_FOUND`).
- Updated `README.md` and `AGENT_LOG.md`.

## [Stage 2] — 2026-12-23
### Added
- Multi-scale overlapping tile indexing (`generate_multiscale_views` in `src/video_processor.py`, default `1 global + 2×2 tiles` with `0.2` overlap).
- Region-aware `FrameRecord` metadata (`region`, normalized `bbox`) with backward-compatible loading for Stage 1 indexes.
- Frame-level multi-view score aggregation and deduplication (`aggregate_frame_scores` in `src/retrieval.py`, supporting `max` and `blend` modes; default `blend` with `global_weight=0.3`).
- Optional CLI flags `--tile-grid`, `--tile-overlap`, `--fusion`, and `--global-weight` in `main.py` while preserving the Checkpoint 1 command interface.
- Winning-tile bounding boxes on contact sheets and `build_before_after_comparison` in `src/visualization.py`.
- Automated regression tests in `tests/test_stage2.py` (8 total tests passing).
- Stage 2 artifacts under `stage-2-small-objects/` (`README.md`, baseline & Stage 2 JSONs, contact sheets, before/after comparison).
### Changed
- Updated root `answers.json` to Stage 2 multi-scale output across `V1`–`V4` and `Q01`–`Q13`.
- Updated `README.md` and `AGENT_LOG.md`.

## [Stage 1] — 2026-12-23
### Added
- Root CLI entrypoint `main.py` implementing the required `index` and `search` subcommands across separate processes.
- Modular retrieval package under `src/` (`video_processor.py`, `clip_encoder.py`, `video_index.py`, `retrieval.py`, `visualization.py`).
- Disk-backed index format (`embeddings.npy`, `metadata.json`, `manifest.json`) preserving exact `(video_id, frame_index, time_s)` mapping.
- OpenCLIP `ViT-B-32` (`openai` weights) baseline with 1.0 FPS sequential sampling and exact L2-normalized cosine similarity search.
- Stage 1 outputs: `answers.json`, `stage-1-semantic-retrieval/results/contact_sheet.png`, `search_details.json`, and per-query similarity timelines.
- Unit tests in `tests/test_stage1.py` (5 passing).
- Documentation: `stage-1-semantic-retrieval/README.md`, `AGENT_LOG.md`, updated root `README.md`, and `requirements.txt`.

## [Stage 0] — 2026-12-23
### Added
- `stage-0-research/clip-research.md`: Notes synthesized from Radford et al. (ICML 2021) and assessment implications.
- Root `README.md` and `.gitignore` excluding MP4 videos, model weights, generated index binaries, and secrets.
