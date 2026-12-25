#!/usr/bin/env python3
"""Create and save a reproducible stratified split (no torch needed)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_lesions.annotations import load_records  # noqa: E402
from dental_lesions.splits import save_split, stratified_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="*", default=["periapical"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.70, 0.15, 0.15],
                    metavar=("TRAIN", "VAL", "TEST"))
    args = ap.parse_args()

    records, classes, n_dropped = load_records(args.ann, keep=args.classes or None)
    split = stratified_split(records, tuple(args.fractions), args.seed)
    save_split(split, args.out, args.seed, args.fractions)

    by_id = {r.image_id: r for r in records}
    print(f"classes={classes}  dropped_annotations={n_dropped}")
    for k, ids in split.items():
        pos = sum(1 for i in ids if by_id[i].boxes)
        print(f"  {k:<5} {len(ids):>4} images, {pos:>4} with a lesion ({100 * pos / max(1, len(ids)):.0f}%)")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
