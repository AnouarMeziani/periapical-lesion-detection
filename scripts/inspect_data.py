#!/usr/bin/env python3
"""FIRST thing to run on the downloaded data. No torch needed.

Prints the real JSON structure so you can check the assumptions made in
src/dental_lesions/annotations.py (schema, class names, box fields).
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_lesions.annotations import _bbox_xyxy, category_names, detect_scheme, load_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    args = ap.parse_args()

    data = load_json(args.ann)
    print("Top-level keys:")
    for k, v in data.items():
        size = len(v) if hasattr(v, "__len__") else "-"
        print(f"  {k:<16} {type(v).__name__:<6} len={size}")

    cat_key, ann_key = detect_scheme(data)
    names = category_names(data, cat_key)
    print(f"\nDetected scheme: {cat_key} / {ann_key}")
    print("Classes:", names)

    anns = data.get("annotations", [])
    if anns:
        print("\nFirst annotation (check field names):")
        print({k: (v if k != "segmentation" else "<...>") for k, v in anns[0].items()})

    per_class = collections.Counter()
    imgs_with = collections.defaultdict(set)
    sizes = []
    no_box = 0
    for a in anns:
        if ann_key not in a:
            continue
        name = names.get(int(a[ann_key]), "?")
        per_class[name] += 1
        imgs_with[name].add(a["image_id"])
        xyxy = _bbox_xyxy(a)
        if xyxy is None:
            no_box += 1
        elif "periapical" in name:
            sizes.append((xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]))

    n_img = len(data["images"])
    print(f"\nImages: {n_img}   Annotations: {len(anns)}   without usable box: {no_box}")
    for name, n in per_class.most_common():
        print(f"  {name:<20} boxes={n:<5} images={len(imgs_with[name])} ({100 * len(imgs_with[name]) / n_img:.0f}% of images)")
    if sizes:
        s = np.array(sizes)
        print(f"\nPeriapical box size px  width p10/50/90 = {np.percentile(s[:, 0], [10, 50, 90]).round(0)}"
              f"  height p10/50/90 = {np.percentile(s[:, 1], [10, 50, 90]).round(0)}")
    dims = collections.Counter((i.get("width"), i.get("height")) for i in data["images"])
    print("Most common image sizes:", dims.most_common(3))


if __name__ == "__main__":
    main()
