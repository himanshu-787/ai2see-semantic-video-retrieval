# Agent Log

Brief record of instructions, checks executed, and engineering decisions made during the assessment.

## Stage 1 — Semantic Video Retrieval (Baseline)

- **Instruction:** Implement the Stage 1 CLI interface (`main.py index` / `main.py search`) using a CLIP baseline without upgrading PyTorch unnecessarily, index `V1.mp4` and `V2.mp4`, save `answers.json` and a contact sheet, and inspect one weak or surprising result.
- **Check 1 (Dependency compatibility):** Ran `pip install --dry-run open-clip-torch` before installing and found the latest release (`4.3.0`) attempted to upgrade `torch` from `2.0.0` to `2.16.0` and `torchvision` to `0.29.2`.
  - **Decision:** Pinned `open-clip-torch==2.24.0` in `requirements.txt`, which installed cleanly against the existing `torch 2.0.0+cpu` and `torchvision 0.15.0` environment.
- **Check 2 (Contact sheet & Q05 timeline inspection):** Inspected `stage-1-semantic-retrieval/results/contact_sheet.png` and `Q05_timeline.png`. Found `Q01–Q04` hit their target moments, while `Q05` (*"after the bus and bicycle are gone"*) returned `V2 @ 19.00s` — during the bus passage (`Q02 @ 20.00s`). Verified with a probe script comparing `Q05` against `"A large white bus."`, `"A person riding a bicycle."`, and the stripped query `"A pedestrian walking across a parking lot foreground."`. Removing the negated nouns shifted the top-5 window directly to `49–56s` (`52.0s` top-1, cosine `0.2828`).
  - **Decision:** Kept the Stage 1 baseline honest (no query hardcoding or premature Stage 3/4 hacks) and documented the verified failure mode in `stage-1-semantic-retrieval/README.md` to guide later stages.

## Stage 2 — Small Objects and Interactions

- **Instruction:** Combine `V1`–`V4` and `Q01`–`Q13`, run the frozen Stage 1 baseline before editing code, inspect one miss in the original footage, predict the effect of a single change, implement and evaluate it with a before/after comparison, cost table, regression analysis, and automated test.
- **Check 1 (Frozen baseline `Q08` inspection):** On the frozen Stage 1 run, `Q08` (*"silver drink dispensers on a table near the gym bleachers"*) returned `V4 @ 12.00s` (locker hallway, no bleachers). Saved a zoomed crop of `V3 @ 8.0s` (`[0%–50%, 35%–85%]`) and verified the two silver drink dispensers sit on the folding table next to the red gym bleachers in `V3`.
  - **Decision:** Added multi-scale overlapping tile indexing (`1 global + 2×2 tiles`, `overlap=0.2`) with blended scoring (`0.7 × max_view + 0.3 × global`). `Q08` switched from wrong video `V4 @ 12.0s` (`0.2545`) to `V3 @ 17.0s` (`0.2888`, `tile_r1_c0`).
- **Check 2 (Regression & cost check):** Verified earlier queries (`Q01`, `Q02`, `Q03`, `Q04`, `Q05`) and all new queries in `stage-2-small-objects/results/stage2_contact_sheet.png`. Noted minor spatial-context regression on `Q10` (`tile_r1_c1` crops the left floor referenced by the query) and confirmed `3.65×` indexing time / `5.22×` index size (`2.55 MiB`).
  - **Decision:** Documented both improvements and regressions honestly in `stage-2-small-objects/README.md` and added `tests/test_stage2.py` (all 8 tests pass).
