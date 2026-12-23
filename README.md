# AI2SEE Semantic Video Retrieval

Engineering assessment repository for the **AI2SEE Computer Vision & Applied AI Internship**.

This project builds a multimodal natural-language video retrieval system incrementally across staged engineering checkpoints, keeping original assessment videos and secrets outside the repository.

## Assessment Progress

| Stage | Focus | Status |
|---|---|---|
| **Stage 0** | CLIP research & methodology | Completed |
| **Stage 1** | Semantic video retrieval (baseline) | Pending |
| **Stage 2** | Small objects and interactions | Pending |
| **Stage 3** | Negative queries and rejection | Pending |
| **Stage 4** | Temporal reasoning and optimization | Pending |

## Repository Structure

```text
ai2see-semantic-video-retrieval/
├── stage-0-research/
│   └── clip-research.md     # Notes from Radford et al. (2021) & retrieval implications
├── .gitignore               # Excludes videos, model weights, caches, and secrets
└── README.md
```

Each subsequent stage directory will be added as that stage unlocks and is implemented.

## Repository Hygiene

- Original assessment videos, credentials, and large model weights are excluded via `.gitignore`.
- Every stage is committed separately with a clear checkpoint commit SHA for submission.
