"""Parsing of DENTEX-style COCO annotation files.

The exact JSON schema of the DENTEX files could not be confirmed when this
skeleton was written, so nothing is hard-coded: the diagnosis classes are
found by *name* (e.g. "periapical"), and the schema is detected at load time.
Run ``scripts/inspect_data.py`` first and check that its output looks right.

Supported schemes
-----------------
1. Hierarchical (DENTEX-like): top-level ``categories_3`` and, per annotation,
   ``category_id_3`` (the diagnosis level).
2. Plain COCO: ``categories`` and ``category_id``.

Boxes come from ``bbox`` ([x, y, w, h]) or, if absent, from the bounding
rectangle of polygon ``segmentation``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str  # diagnosis name, lower-case


@dataclass
class ImageRecord:
    image_id: int
    file_name: str
    width: int
    height: int
    boxes: List[Box] = field(default_factory=list)


def load_json(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def detect_scheme(data: dict) -> Tuple[str, str]:
    """Return (categories_key, annotation_category_key)."""
    if "categories_3" in data:
        return "categories_3", "category_id_3"
    if "categories" in data:
        return "categories", "category_id"
    raise ValueError(
        "Unknown annotation schema: found neither 'categories_3' nor 'categories'. "
        f"Top-level keys: {sorted(data.keys())}"
    )


def category_names(data: dict, categories_key: str) -> Dict[int, str]:
    return {int(c["id"]): str(c["name"]).strip().lower() for c in data[categories_key]}


def _bbox_xyxy(ann: dict) -> Optional[Tuple[float, float, float, float]]:
    bbox = ann.get("bbox")
    if bbox:
        x, y, w, h = bbox
        return float(x), float(y), float(x) + float(w), float(y) + float(h)
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg:
        xs: List[float] = []
        ys: List[float] = []
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                xs.extend(poly[0::2])
                ys.extend(poly[1::2])
        if xs:
            return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
    return None


def select_classes(names: Dict[int, str], keep: Optional[Sequence[str]]) -> List[str]:
    """Sorted list of diagnosis names to detect. ``keep`` = name fragments
    (e.g. ["periapical"]); None keeps every class."""
    all_names = sorted(set(names.values()))
    if not keep:
        return all_names
    wanted = [k.strip().lower() for k in keep]
    selected = sorted({n for n in all_names if any(k in n for k in wanted)})
    if not selected:
        raise ValueError(f"No class matches {list(keep)}. Available classes: {all_names}")
    return selected


def load_records(path, keep: Optional[Sequence[str]] = ("periapical",)):
    """Parse an annotation file.

    Returns (records, classes, n_dropped):
      records   - one ImageRecord per image, INCLUDING images without a kept
                  lesion (they are negative examples),
      classes   - sorted kept class names (label index = position + 1),
      n_dropped - number of kept annotations dropped for a missing/degenerate box.
    """
    data = load_json(path)
    cat_key, ann_key = detect_scheme(data)
    names = category_names(data, cat_key)
    classes = select_classes(names, keep)
    kept = set(classes)

    records: Dict[int, ImageRecord] = {}
    for im in data["images"]:
        iid = int(im["id"])
        records[iid] = ImageRecord(
            image_id=iid,
            file_name=str(im["file_name"]),
            width=int(im.get("width", 0)),
            height=int(im.get("height", 0)),
        )

    n_dropped = 0
    for ann in data.get("annotations", []):
        if ann_key not in ann:
            continue
        label = names.get(int(ann[ann_key]))
        if label not in kept:
            continue
        iid = int(ann["image_id"])
        if iid not in records:
            continue
        xyxy = _bbox_xyxy(ann)
        if xyxy is None or xyxy[2] - xyxy[0] < 1 or xyxy[3] - xyxy[1] < 1:
            n_dropped += 1
            continue
        records[iid].boxes.append(Box(*xyxy, label=label))

    ordered = [records[k] for k in sorted(records)]
    return ordered, classes, n_dropped
