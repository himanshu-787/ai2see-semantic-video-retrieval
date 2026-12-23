# Changelog

All notable changes across assessment checkpoints are recorded here.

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
