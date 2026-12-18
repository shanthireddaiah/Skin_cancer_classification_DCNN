"""Read-only audit, near-duplicate leakage checks, and ISIC 2017 dataset preparation."""
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASSES = ("benign", "malignant")
SPLITS = ("train", "val", "test")


def _file_sha256(path):
    with Path(path).open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()

ISIC_2017_LICENSE = "CC0 1.0 Universal (Public Domain Dedication)"
ISIC_2017_SOURCES = {
    "train_images": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Training_Data.zip",
    "train_labels": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Training_Part3_GroundTruth.csv",
    "val_images": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Validation_Data.zip",
    "val_labels": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Validation_Part3_GroundTruth.csv",
    "test_images": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Test_v2_Data.zip",
    "test_labels": "https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Test_v2_Part3_GroundTruth.csv",
}


def audit_dataset(root):
    root = Path(root)
    groups = defaultdict(list)
    counts = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    bad = []
    for split in SPLITS:
        for cls in CLASSES:
            for p in (root / split / cls).rglob("*"):
                if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                    continue
                rel = p.relative_to(root).as_posix()
                try:
                    with Image.open(p) as img:
                        img.verify()
                    digest = _file_sha256(p)
                except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                    bad.append(rel)
                    continue
                counts[split][cls] += 1
                groups[digest].append(rel)
    dup = [paths for paths in groups.values() if len(paths) > 1]
    cross = [paths for paths in dup if len({x.split("/")[0] for x in paths}) > 1]
    conflicts = [paths for paths in dup if len({x.split("/")[1] for x in paths}) > 1]
    missing = [f"{s}/{c}" for s in SPLITS for c in CLASSES if counts[s][c] == 0]
    fingerprint = hashlib.sha256(
        "\n".join(f"{digest}:{path}" for digest, paths in sorted(groups.items()) for path in sorted(paths)).encode()
    ).hexdigest()
    return {
        "dataset_sha256": fingerprint,
        "counts": counts,
        "total": sum(sum(x.values()) for x in counts.values()),
        "duplicate_groups": len(dup),
        "duplicates": dup,
        "cross_split_duplicates": len(cross),
        "label_conflicts": len(conflicts),
        "invalid_images": len(bad),
        "invalid": bad,
        "missing_classes": missing,
        "training_ready": not (missing or dup or bad),
        "limitations": [
            "Exact duplicate checking only. Near-duplicate, patient-level leakage and dataset licensing must be reviewed manually.",
            "The supplied archive lacks provenance and patient identifiers; never infer clinical validity.",
        ],
    }


def compute_dhash(image, hash_size=8):
    """Compute 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = ImageOps.exif_transpose(image).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def find_near_duplicates(root, max_distance=3, same_class_only=False):
    """Detect perceptual near-duplicate pairs across train/val/test splits using dHash Hamming distance."""
    root = Path(root)
    records = []
    for split in SPLITS:
        for cls in CLASSES:
            for p in sorted((root / split / cls).rglob("*")):
                if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    with Image.open(p) as img:
                        h = compute_dhash(img)
                    records.append((split, cls, p.relative_to(root).as_posix(), h))
                except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                    continue
    pairs = []
    cross_split_pairs = []
    for i in range(len(records)):
        s1, c1, p1, h1 = records[i]
        for j in range(i + 1, len(records)):
            s2, c2, p2, h2 = records[j]
            if same_class_only and c1 != c2:
                continue
            dist = (h1 ^ h2).bit_count()
            if dist <= max_distance:
                item = {"pair": [p1, p2], "distance": dist, "cross_split": s1 != s2, "label_conflict": c1 != c2}
                pairs.append(item)
                if s1 != s2:
                    cross_split_pairs.append(item)
    return {"checked": len(records), "max_distance": max_distance, "near_duplicate_pairs": pairs, "cross_split_pairs": cross_split_pairs}


def prepare_stratified_working_copy(
    source_dir,
    output_dir,
    ratios=(0.70, 0.15, 0.15),
    seed=42,
    near_dup_distance=2,
    overwrite=False,
):
    """
    Create a deduplicated, leakage-free stratified 70/15/15 working copy from source_dir/{train,val,test}/{benign,malignant}
    without modifying source_dir. Exact SHA-256 duplicates are removed; same-class near-duplicates (dHash <= near_dup_distance)
    are grouped together so they never split across train/val/test.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {source_dir}")
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or any(r <= 0 for r in ratios):
        raise ValueError("Split ratios must be three positive numbers summing to 1.0.")
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Working copy output_dir must be different from source_dir.")
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)

    seen_sha = {}
    removed_duplicates = []
    invalid_files = []
    by_class = {c: [] for c in CLASSES}

    for orig_split in SPLITS:
        for cls in CLASSES:
            folder = source_dir / orig_split / cls
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                    continue
                rel = p.relative_to(source_dir).as_posix()
                try:
                    with Image.open(p) as img:
                        img.verify()
                    digest = _file_sha256(p)
                    with Image.open(p) as img:
                        dhash = compute_dhash(img)
                except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                    invalid_files.append(rel)
                    continue

                if digest in seen_sha:
                    removed_duplicates.append({"removed": rel, "kept": seen_sha[digest], "sha256": digest})
                    continue
                seen_sha[digest] = rel
                by_class[cls].append({"src": p, "rel": rel, "orig_split": orig_split, "cls": cls, "sha256": digest, "dhash": dhash})

    for split in SPLITS:
        for cls in CLASSES:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    split_counts = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    near_dup_groups = {}
    manifest_records = []

    for cls in CLASSES:
        records = by_class[cls]
        n = len(records)
        if n == 0:
            raise ValueError(f"No valid images found for class '{cls}' in {source_dir}")

        # Union-Find grouping of same-class perceptual near-duplicates so related lesions stay in one split.
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        if near_dup_distance >= 0:
            for i in range(n):
                hi = records[i]["dhash"]
                for j in range(i + 1, n):
                    if (hi ^ records[j]["dhash"]).bit_count() <= near_dup_distance:
                        union(i, j)

        grouped = defaultdict(list)
        for idx in range(n):
            grouped[find(idx)].append(records[idx])
        groups = list(grouped.values())
        near_dup_groups[cls] = [
            [item["rel"] for item in g] for g in groups if len(g) > 1
        ]

        rng.shuffle(groups)
        # Place multi-image groups first so remaining singletons balance exact 70/15/15 targets.
        groups.sort(key=len, reverse=True)

        targets = [n * r for r in ratios]
        assigned_counts = [0, 0, 0]
        assigned_groups = [[], [], []]
        for g in groups:
            # Choose the split with the highest remaining relative quota deficit.
            deficits = [(targets[k] - assigned_counts[k]) / ratios[k] for k in range(3)]
            best_idx = max(range(3), key=lambda k: (deficits[k], -k))
            assigned_groups[best_idx].append(g)
            assigned_counts[best_idx] += len(g)

        for split_idx, split in enumerate(SPLITS):
            for g in assigned_groups[split_idx]:
                for item in g:
                    # Prefix with original split so identically named files across splits never collide.
                    dest_name = f"{item['orig_split']}_{item['src'].name}"
                    dest = output_dir / split / cls / dest_name
                    counter = 1
                    while dest.exists():
                        dest = output_dir / split / cls / f"{item['orig_split']}_{item['src'].stem}_{counter}{item['src'].suffix.lower()}"
                        counter += 1
                    shutil.copy2(item["src"], dest)
                    split_counts[split][cls] += 1
                    manifest_records.append(
                        {
                            "source": item["rel"],
                            "target": dest.relative_to(output_dir).as_posix(),
                            "split": split,
                            "class": cls,
                            "sha256": item["sha256"],
                        }
                    )

    audit = audit_dataset(output_dir)
    near_check = find_near_duplicates(output_dir, max_distance=max(0, near_dup_distance), same_class_only=True)
    report = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "seed": seed,
        "near_dup_distance": near_dup_distance,
        "source_valid_images": sum(len(v) for v in by_class.values()) + len(removed_duplicates),
        "unique_images_copied": sum(sum(x.values()) for x in split_counts.values()),
        "removed_exact_duplicates": removed_duplicates,
        "invalid_files_skipped": invalid_files,
        "near_duplicate_groups_kept_together": near_dup_groups,
        "cross_split_same_class_near_dups": len(near_check["cross_split_pairs"]),
        "counts": split_counts,
        "audit": audit,
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps({**report, "files": manifest_records}, indent=2), encoding="utf-8"
    )
    return report


def isic2017_label_from_row(row):
    """Map official ISIC 2017 Part 3 GroundTruth CSV row to binary ('benign' or 'malignant')."""
    mel = float(row["melanoma"])
    return "malignant" if mel >= 0.5 else "benign"


def prepare_isic2017(split_specs, output_dir, resize_max=512, dedupe_exact=True):
    """
    Organize ISIC 2017 split images and Part 3 GroundTruth CSVs into output_dir/{train,val,test}/{benign,malignant}.
    split_specs: dict mapping split -> (images_dir, groundtruth_csv_path)
    """
    output_dir = Path(output_dir)
    seen_hashes = {}
    stats = {"copied": 0, "skipped_duplicates": 0, "skipped_invalid": 0, "missing_images": 0, "counts": {}}
    for split in SPLITS:
        if split not in split_specs:
            raise ValueError(f"Missing split spec: {split}")
        img_dir, csv_path = Path(split_specs[split][0]), Path(split_specs[split][1])
        if not img_dir.is_dir() or not csv_path.is_file():
            raise FileNotFoundError(f"Missing directory or CSV for split '{split}': {img_dir}, {csv_path}")
        for cls in CLASSES:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)
        index = {p.stem: p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS}
        split_counts = {c: 0 for c in CLASSES}
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                image_id = row["image_id"].strip()
                src = index.get(image_id)
                if src is None:
                    stats["missing_images"] += 1
                    continue
                cls = isic2017_label_from_row(row)
                try:
                    with Image.open(src) as img:
                        img.verify()
                    raw_digest = _file_sha256(src)
                except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                    stats["skipped_invalid"] += 1
                    continue
                if dedupe_exact and raw_digest in seen_hashes:
                    stats["skipped_duplicates"] += 1
                    continue
                seen_hashes[raw_digest] = f"{split}/{cls}/{image_id}"
                dst = output_dir / split / cls / f"{image_id}.jpg"
                if resize_max:
                    with Image.open(src) as img:
                        rgb = ImageOps.exif_transpose(img).convert("RGB")
                        if max(rgb.size) > resize_max:
                            rgb.thumbnail((resize_max, resize_max), Image.Resampling.LANCZOS)
                        rgb.save(dst, format="JPEG", quality=95)
                else:
                    shutil.copy2(src, dst)
                stats["copied"] += 1
                split_counts[cls] += 1
        stats["counts"][split] = split_counts
    return stats


def require_dataset(root):
    audit = audit_dataset(root)
    if not audit["training_ready"]:
        raise ValueError("Dataset has missing classes/splits, duplicates or invalid images. Read dataset audit; do not train.")
    return audit
