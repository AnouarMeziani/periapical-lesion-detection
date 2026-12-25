# Periapical lesion detection on panoramic dental X-rays

A careful, reproducible baseline study of **periapical lesion (abscess) detection** on panoramic
radiographs, using the open [DENTEX](https://zenodo.org/records/7812323) dataset.

> **Status: work in progress, no results yet.** The code is added module by module while I study
> each part (see Progress). The results table below is empty on purpose: numbers appear here only
> when they come from a saved split and a saved checkpoint.

## Progress
- [x] Project scaffold, README, plan
- [x] Annotation parsing (`annotations.py`) + tests
- [x] `inspect_data.py`: check the real DENTEX schema
- [x] Stratified split (`splits.py`, `make_split.py`) + tests
- [ ] `show_samples.py`: look at the images and boxes
- [ ] Detection metrics (`metrics.py`: IoU, matching, precision/recall) + tests
- [ ] Dataset and utils (`dataset.py`, `utils.py`)
- [ ] Model (`model.py`: Faster R-CNN)
- [ ] Evaluation (`evaluate.py`) + sanity tests
- [ ] Training (`train.py`) + Makefile
- [ ] First real run on DENTEX (validation numbers only)

## Question

How well does a standard, pretrained detector (Faster R-CNN) find periapical lesions on panoramic
X-rays when the evaluation is done carefully, and where does it fail?

The project deliberately does **not** claim to estimate lesion *age*: no public dataset provides
an age label. The task here is detection.

## What makes this more than "train a model"
- One fixed, saved, stratified split; the test subset is used once, at the end.
- Model selection on validation mAP@0.5 only.
- COCO-style mAP **and** transparent TP / FP / FN counts at a fixed threshold (unit-tested matcher).
- Error analysis: what the false positives and misses look like.
- Limitations written down (single source, small data, image-level split, not a diagnostic tool).

## Data
Download DENTEX yourself (CC BY 4.0, please cite the authors). The fully labeled
quadrant-enumeration-diagnosis training set is about 10.9 GB:
<https://zenodo.org/records/7812323>

Place it so that you have an annotation JSON and an image folder, for example:
```
data/dentex/annotations.json
data/dentex/images/*.png
```
The official test labels are hidden, so this project cuts its own train/val/test split from the
labeled training images. Results are therefore **not** comparable to the challenge leaderboard.

The exact annotation schema could not be verified when this skeleton was written. The code detects
it and finds classes by name; run `make inspect` and check the output before anything else.

## Quickstart
(Works once all modules in Progress are in the repo.)
```bash
python3 -m venv .venv && source .venv/bin/activate
make install                 # pip install -e '.[dev]'
make test                    # unit tests (no data, no GPU needed)

make inspect ANN=data/dentex/annotations.json
make samples ANN=... IMG=...   # look at the images and boxes
make split   ANN=...           # saves outputs/split_seed0.json
make train   ANN=... IMG=...   # baseline -> outputs/baseline/
make eval    ANN=... IMG=... RUN=outputs/baseline   # test subset: run ONCE, at the end
```
Compute: a GPU (Colab / Kaggle free tier) is strongly recommended. On an Apple-silicon Mac use
`--device mps` and `PYTORCH_ENABLE_MPS_FALLBACK=1`; some detection ops may fall back to CPU or
fail depending on your torch version. Use `--no-pretrained` only for smoke tests.

Image size: the detector resizes each X-ray to short side `--min-size` (default 800, long side capped
by `--max-size` 1333, the torchvision defaults). Panoramics are large, so on a small GPU you may have
to lower these; the values are saved in the checkpoint and reused by `evaluate`, but report them,
because they change the results.

Status of the code: the whole pipeline (split, train, evaluate, metric sanity tests) has so far
been run only on a small *synthetic* dataset (random images with fake boxes). It has not been run
on the real DENTEX files yet, and the real annotation JSON schema is not verified. Run
`make inspect` first.

## Layout
(Final layout; files arrive step by step, see Progress.)
```
src/dental_lesions/   annotations, splits, dataset, model, train, evaluate, metrics
scripts/              inspect_data, make_split, show_samples
tests/                annotation parsing, splits, matching metric (pure Python)
docs/PLAN.md          week-by-week plan
docs/REPORT_SKELETON.md   structure of the write-up
```

## Results
| Model | Split | mAP@0.5 | mAP@[.5:.95] | Precision / Recall @ thr 0.5 | Seeds |
|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2 (COCO-pretrained) | test | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

## Limitations (to keep updated)
- Image-level split; patient identity may not be recoverable.
- Small dataset, single data source.
- Research code. Not a medical device and not for diagnosis.

## References
- Hamamci et al., *DENTEX: Dental Enumeration and Tooth Pathosis Detection Benchmark for Panoramic X-ray*, arXiv:2305.19112 (verify the full citation before use).
- Ren et al., *Faster R-CNN* (2015); torchvision detection models.
