# Plan (23 Dec 2026 -> early March 2027)

Mon Master applications are announced for **8 Feb - 23 Mar 2027** (verify on monmaster.gouv.fr).
Goal: a real first result before 8 Feb, a polished repo + report by early March.
January exams will cost time: stay realistic, keep milestones small.

## Phase 0 - Data (by ~29 Dec)
- [ ] Download DENTEX (about 11 GB; use Colab/Kaggle if disk is tight)
- [ ] `make inspect`: confirm schema, class names, number of periapical boxes
- [ ] `make samples`: open 12 images with boxes. Do the boxes look right?
- [ ] Update `annotations.py` if the schema differs (keep the tests green)
- [ ] `make split` (seed 0), commit the split file

## Phase 1 - Baseline (by ~10 Jan)
- [ ] Smoke test: 1 epoch, small batch, make sure the loop runs
- [ ] Full baseline run on GPU; look at the learning curves (`history.csv`)
- [ ] First honest number on **val**; write it in the README table as "val"

## Phase 2 - Rigor (mid Jan -> end Jan, light work during exams)
- [ ] 3 seeds for the baseline (mean +/- std)
- [ ] One ablation at a time: pretrained vs scratch, hflip on/off, image size
- [ ] Same tuning budget for every variant. Never tune on the test subset.

## Phase 3 - Error analysis (Feb)
- [ ] Visualise false positives and misses (add `scripts/show_errors.py`)
- [ ] Group failures: tiny lesions, low contrast, overlapping teeth, label noise?
- [ ] Optional: Grad-CAM style attention for a classification variant

## Phase 4 - Final (by ~5 Mar)
- [ ] Freeze everything. Run `make eval` on **test** once.
- [ ] Write the report (docs/REPORT_SKELETON.md), 4-6 pages, with figures
- [ ] README results table filled from saved JSON files only
- [ ] Add the project to the CVs with real numbers

## Fallbacks
- If the GPU is a problem: smaller input size, fewer epochs, Colab.
- If results are poor: report them. A clear negative result with analysis still shows method.
- If time runs out: ship Phase 1 + Phase 3 honestly instead of a rushed Phase 4.
