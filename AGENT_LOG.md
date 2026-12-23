# Agent Log

Brief record of instructions, checks executed, and engineering decisions made during the assessment.

## Stage 1 — Semantic Video Retrieval (Baseline)

- **Instruction:** Implement the Stage 1 CLI interface (`main.py index` / `main.py search`) using a CLIP baseline without upgrading PyTorch unnecessarily, index `V1.mp4` and `V2.mp4`, save `answers.json` and a contact sheet, and inspect one weak or surprising result.
- **Check 1 (Dependency compatibility):** Ran `pip install --dry-run open-clip-torch` before installing and found the latest release (`4.3.0`) attempted to upgrade `torch` from `2.0.0` to `2.16.0` and `torchvision` to `0.29.2`.
  - **Decision:** Pinned `open-clip-torch==2.24.0` in `requirements.txt`, which installed cleanly against the existing `torch 2.0.0+cpu` and `torchvision 0.15.0` environment.
- **Check 2 (Contact sheet & Q05 timeline inspection):** Inspected `stage-1-semantic-retrieval/results/contact_sheet.png` and `Q05_timeline.png`. Found `Q01–Q04` hit their target moments, while `Q05` (*"after the bus and bicycle are gone"*) returned `V2 @ 19.00s` — during the bus passage (`Q02 @ 20.00s`). Verified with a probe script comparing `Q05` against `"A large white bus."`, `"A person riding a bicycle."`, and the stripped query `"A pedestrian walking across a parking lot foreground."`. Removing the negated nouns shifted the top-5 window directly to `49–56s` (`52.0s` top-1, cosine `0.2828`).
  - **Decision:** Kept the Stage 1 baseline honest (no query hardcoding or premature Stage 3/4 hacks) and documented the verified failure mode in `stage-1-semantic-retrieval/README.md` to guide later stages.
