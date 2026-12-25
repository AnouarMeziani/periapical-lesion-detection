"""Reproducible train/val/test splits.

Stratified on 'has at least one lesion' so every subset keeps a similar share
of positive images. The split is saved to JSON and committed/archived with the
results: every number in the report must come from a named split file.

CAVEAT: the split is by *image*. If several images can come from the same
patient (DENTEX does not appear to expose patient IDs - check), results may be
optimistic. State this limitation in the report.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .annotations import ImageRecord


def stratified_split(
    records: Sequence[ImageRecord],
    fractions: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> Dict[str, List[int]]:
    if abs(sum(fractions) - 1.0) > 1e-6 or min(fractions) <= 0:
        raise ValueError("fractions must be positive and sum to 1")
    _, f_val, f_test = fractions
    rng = random.Random(seed)

    out: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for positive in (True, False):
        ids = sorted(r.image_id for r in records if bool(r.boxes) == positive)
        rng.shuffle(ids)
        n = len(ids)
        n_test = round(f_test * n)
        n_val = round(f_val * n)
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    for k in out:
        out[k].sort()
    return out


def save_split(split: Dict[str, List[int]], path, seed: int, fractions) -> None:
    payload = {"seed": seed, "fractions": list(fractions), **split}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)


def load_split(path) -> Dict[str, List[int]]:
    with open(path) as f:
        d = json.load(f)
    return {k: [int(i) for i in d[k]] for k in ("train", "val", "test")}
