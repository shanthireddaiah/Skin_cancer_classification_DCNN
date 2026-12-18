"""Build a deduplicated, leakage-free stratified 70/15/15 working copy from the local data/ archive."""
import argparse
import json
from pathlib import Path
from backend.app.config import settings
from ml.dataset import prepare_stratified_working_copy


def main():
    p = argparse.ArgumentParser(description="Create a clean stratified 70/15/15 working copy of the local dataset.")
    p.add_argument("--source", type=Path, default=settings.data_dir)
    p.add_argument("--output", type=Path, default=settings.runtime / "dataset_prepared")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--near-dup-distance", type=int, default=2, help="dHash Hamming distance to group same-class near-duplicates.")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    report = prepare_stratified_working_copy(
        source_dir=a.source,
        output_dir=a.output,
        ratios=(0.70, 0.15, 0.15),
        seed=a.seed,
        near_dup_distance=a.near_dup_distance,
        overwrite=a.overwrite,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
