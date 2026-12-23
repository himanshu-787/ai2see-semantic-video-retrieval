# AI2SEE Semantic Video Retrieval

Engineering assessment repository for the **AI2SEE Computer Vision & Applied AI Internship**.

This system indexes video archives once using multimodal CLIP embeddings and answers natural-language queries with exact clip IDs, timestamps, and ranking scores.

## Assessment Progress

| Stage | Focus | Status |
|---|---|---|
| **Stage 0** | CLIP research & methodology | Completed (`stage-0-research/clip-research.md`) |
| **Stage 1** | Semantic video retrieval (baseline) | Completed (`stage-1-semantic-retrieval/README.md`) |
| **Stage 2** | Small objects and interactions | Completed (`stage-2-small-objects/README.md`) |
| **Stage 3** | Negative queries and rejection | Completed (`stage-3-negative-queries/README.md`) |
| **Stage 4** | Temporal reasoning and optimization | Completed (`stage-4-temporal-reasoning/README.md`) |

## Quickstart

### Install Dependencies

Python 3.10+ recommended (verified on Python 3.11.9, CPU-only Windows).

```bash
pip install -r requirements.txt
```

### Required CLI Interface

Run from the repository root:

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

- `index` discovers supported video files inside `--videos` (naming each clip by filename stem), samples at `1.0` FPS by default while preserving timestamps relative to the source MP4, encodes frames with OpenCLIP `ViT-B-32` (`openai` weights), L2-normalizes embeddings, and saves `embeddings.npy`, `metadata.json`, and `manifest.json` to `--out`.
- `search` loads the saved index in a separate process without re-indexing, encodes queries from `--queries`, ranks frames by exact cosine similarity (`q @ E.T`), and writes one JSON entry per query to `--out`:

```json
[{"id": "demo", "status": "FOUND", "video_id": "V9", "time_s": 12.4, "score": 0.74}]
```

`score` is the uncalibrated **cosine similarity** between L2-normalized CLIP text and image embeddings (a relative ranking score, not a probability).

### Optional Diagnostics & Visualizations

```bash
python main.py search \
  --index index \
  --queries queries.json \
  --out answers.json \
  --top-k 5 \
  --details-out stage-1-semantic-retrieval/results/search_details.json \
  --contact-sheet stage-1-semantic-retrieval/results/contact_sheet.png \
  --videos videos \
  --timeline-dir stage-1-semantic-retrieval/results/timelines
```

### Run Tests

```bash
python -m pytest -v
```

## Stage 1 Snapshot

- **Answers:** [answers.json](answers.json)
- **Contact sheet:** [stage-1-semantic-retrieval/results/contact_sheet.png](stage-1-semantic-retrieval/results/contact_sheet.png)
- **Detailed metrics, top-5 results & Q05 failure analysis:** [stage-1-semantic-retrieval/README.md](stage-1-semantic-retrieval/README.md)
- **Agent log:** [AGENT_LOG.md](AGENT_LOG.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)

## Repository Structure

```text
ai2see-semantic-video-retrieval/
├── main.py                          # Required CLI entrypoint (index / search)
├── src/
│   ├── video_processor.py           # Video metadata & timestamp-preserving sampling
│   ├── clip_encoder.py              # OpenCLIP ViT-B-32 image/text encoder wrapper
│   ├── video_index.py               # Disk-backed embeddings + metadata + manifest
│   ├── retrieval.py                 # Query loading, cosine search, answer serialization
│   └── visualization.py             # Contact sheet & similarity timeline plotting
├── tests/
│   └── test_stage1.py               # Unit tests for index, schema, ranking, errors
├── stage-0-research/
│   └── clip-research.md             # CLIP paper notes (Radford et al., ICML 2021)
├── stage-1-semantic-retrieval/
│   ├── results/
│   │   ├── contact_sheet.png
│   │   ├── search_details.json
│   │   └── timelines/
│   └── README.md
├── answers.json                     # Stage 1 retrieval output
├── AGENT_LOG.md
├── CHANGELOG.md
├── requirements.txt
└── .gitignore                       # Excludes MP4s, model weights, index binaries, secrets
```

## Dataset Attribution

Assessment clips are excerpts from **MEVA / Multiview Extended Video with Activities** (Kitware Inc. & IARPA), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), trimmed, muted, renamed, and transcoded by AI2SEE. Original MP4 files are kept **outside** this repository.
