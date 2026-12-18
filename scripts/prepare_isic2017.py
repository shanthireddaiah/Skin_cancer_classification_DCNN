"""Organize and audit locally downloaded ISIC 2017 Task 3 images and GroundTruth CSVs."""
import argparse
import json
from pathlib import Path
from ml.dataset import ISIC_2017_LICENSE, ISIC_2017_SOURCES, audit_dataset, find_near_duplicates, prepare_isic2017


def main():
    p = argparse.ArgumentParser(description="Prepare and audit ISIC 2017 Task 3 binary dataset.")
    p.add_argument("--train-images", type=Path, required=True)
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--val-images", type=Path, required=True)
    p.add_argument("--val-csv", type=Path, required=True)
    p.add_argument("--test-images", type=Path, required=True)
    p.add_argument("--test-csv", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runtime/isic2017"))
    p.add_argument("--resize-max", type=int, default=512, help="Max image dimension in pixels (0 keeps original size).")
    p.add_argument("--check-near-dups", action="store_true", help="Run perceptual dHash near-duplicate leakage check.")
    p.add_argument("--print-sources", action="store_true", help="Print official ISIC 2017 URLs and license.")
    a = p.parse_args()

    if a.print_sources:
        print(json.dumps({"license": ISIC_2017_LICENSE, "sources": ISIC_2017_SOURCES}, indent=2))

    stats = prepare_isic2017(
        {
            "train": (a.train_images, a.train_csv),
            "val": (a.val_images, a.val_csv),
            "test": (a.test_images, a.test_csv),
        },
        a.output,
        resize_max=a.resize_max,
        dedupe_exact=True,
    )
    audit = audit_dataset(a.output)
    result = {"license": ISIC_2017_LICENSE, "prepare_stats": stats, "audit": audit}
    if a.check_near_dups:
        result["near_duplicates"] = find_near_duplicates(a.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
