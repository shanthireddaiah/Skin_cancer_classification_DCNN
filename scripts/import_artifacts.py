"""Safely verify and integrate Kaggle-trained .keras artifacts and evaluation reports into runtime/."""
import argparse
import gc
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from backend.app.config import settings
from ml.inference import preprocess, scores_from_output
from ml.registry_tools import artifact_digest, save_override

VALID_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
ALLOWED_EXPERIMENT_FILES = {
    "metrics.json",
    "confusion_matrix.png",
    "roc_curve.png",
    "training_curves.png",
    "training_config.json",
    "training_history.json",
}


def _safe_extract(zip_path: Path, dest: Path):
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_resolved / info.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def _locate_runtime_root(root: Path) -> Path:
    if (root / "trained_registry.json").is_file() or (root / "models").is_dir():
        return root
    if (root / "runtime" / "trained_registry.json").is_file() or (root / "runtime" / "models").is_dir():
        return root / "runtime"
    raise FileNotFoundError("Could not find trained_registry.json or models/ in bundle.")


def _sample_verification_image(h: int, w: int) -> Image.Image:
    sample_dir = settings.runtime / "dataset_prepared" / "test" / "malignant"
    if sample_dir.is_dir():
        for p in sorted(sample_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                with Image.open(p) as im:
                    return im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(20, 235, (h, w, 3), dtype=np.uint8))


def _verify_keras_artifact(path: Path, entry: dict, check_gradcam: bool = True):
    import tensorflow as tf
    from ml.architectures import PatchPositions  # noqa: F401 - registers custom layer
    from ml.gradcam import overlay

    input_size = entry.get("input_size")
    if not isinstance(input_size, list) or len(input_size) != 2:
        raise ValueError(f"Invalid input_size in registry entry for {entry.get('id')}")
    h, w = int(input_size[0]), int(input_size[1])
    output_type = entry.get("output", "softmax")
    if entry.get("preprocessing") != "raw_0_255":
        raise ValueError(f"Unexpected preprocessing for {entry.get('id')}: {entry.get('preprocessing')}")
    if entry.get("classes") != ["benign", "malignant"]:
        raise ValueError(f"Unexpected class order for {entry.get('id')}: {entry.get('classes')}")

    model = None
    try:
        model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        if len(model.inputs) != 1 or len(model.outputs) != 1:
            raise ValueError(f"Model {entry.get('id')} must have single input and single output.")
        if tuple(model.input_shape[1:]) != (h, w, 3):
            raise ValueError(f"Shape mismatch for {entry.get('id')}: {model.input_shape} != {(None, h, w, 3)}")

        img = _sample_verification_image(h, w)
        batch = preprocess(img, entry)
        scores = scores_from_output(model(batch, training=False).numpy(), output_type)
        if check_gradcam and entry.get("id") != "vit":
            pred_idx = int(np.argmax(scores))
            try:
                overlay(model, batch, img, pred_idx, output_type)
            except ValueError as exc:
                # Allow non-positive activation only if no real dataset image was present; structural errors still fail.
                if "activation" not in str(exc).lower() or (settings.runtime / "dataset_prepared" / "test" / "malignant").is_dir():
                    raise
        return scores
    finally:
        del model
        tf.keras.backend.clear_session()
        gc.collect()


def import_bundle(source: Path, skip_mlflow: bool = False, skip_gradcam_check: bool = False) -> dict:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Bundle not found: {source}")

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        if source.is_file() and source.suffix.lower() == ".zip":
            _safe_extract(source, work_dir)
            bundle_root = _locate_runtime_root(work_dir)
        elif source.is_dir():
            bundle_root = _locate_runtime_root(source)
        else:
            raise ValueError("Source must be a .zip archive or directory.")

        reg_file = bundle_root / "trained_registry.json"
        if not reg_file.is_file():
            raise FileNotFoundError("Bundle is missing trained_registry.json.")
        entries = json.loads(reg_file.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("trained_registry.json must be a non-empty list.")

        dest_models = settings.runtime / "models"
        dest_models.mkdir(parents=True, exist_ok=True)
        imported_models = []

        for entry in entries:
            rel_artifact = Path(entry["artifact"])
            candidate = (bundle_root / "models" / rel_artifact.name)
            if not candidate.is_file():
                raise FileNotFoundError(f"Missing .keras artifact for {entry.get('id')}: {candidate.name}")
            if candidate.suffix.lower() != ".keras":
                raise ValueError(f"Only .keras artifacts are accepted: {candidate.name}")

            digest = artifact_digest(candidate)
            if entry.get("sha256") and entry["sha256"] != digest:
                raise ValueError(f"SHA-256 mismatch for {candidate.name}")

            _verify_keras_artifact(candidate, entry, check_gradcam=not skip_gradcam_check)

            target_artifact = dest_models / candidate.name
            shutil.copy2(candidate, target_artifact)
            updated = dict(entry)
            updated["artifact"] = target_artifact.relative_to(settings.root).as_posix()
            updated["sha256"] = digest
            updated["size_bytes"] = target_artifact.stat().st_size
            updated["verified"] = True
            save_override(updated)
            imported_models.append(updated["id"])

        imported_experiments = []
        exp_src = bundle_root / "experiments"
        if exp_src.is_dir():
            dest_exp = settings.runtime / "experiments"
            dest_exp.mkdir(parents=True, exist_ok=True)
            for run_dir in sorted(exp_src.iterdir()):
                if not run_dir.is_dir() or not VALID_RUN_ID.fullmatch(run_dir.name):
                    continue
                target_run = dest_exp / run_dir.name
                target_run.mkdir(parents=True, exist_ok=True)
                copied_files = 0
                for f in run_dir.iterdir():
                    if f.is_file() and f.name in ALLOWED_EXPERIMENT_FILES:
                        shutil.copy2(f, target_run / f.name)
                        copied_files += 1
                if copied_files:
                    imported_experiments.append(run_dir.name)

        imported_mlflow = False
        mlruns_src = bundle_root / "mlruns"
        if not skip_mlflow and mlruns_src.is_dir():
            dest_mlruns = settings.runtime / "mlruns"
            shutil.copytree(mlruns_src, dest_mlruns, dirs_exist_ok=True)
            imported_mlflow = True

        return {
            "imported_models": imported_models,
            "imported_experiments": imported_experiments,
            "imported_mlflow": imported_mlflow,
            "registry_path": str((settings.runtime / "trained_registry.json").relative_to(settings.root)),
        }


def main():
    p = argparse.ArgumentParser(description="Verify and import Kaggle-trained .keras models and evaluation results.")
    p.add_argument("bundle", type=Path, help="Path to dermavision_kaggle_artifacts.zip or extracted runtime folder.")
    p.add_argument("--skip-mlflow", action="store_true", help="Do not copy mlruns/ directory.")
    p.add_argument("--skip-gradcam-check", action="store_true", help="Skip Grad-CAM verification during import.")
    a = p.parse_args()
    summary = import_bundle(a.bundle, skip_mlflow=a.skip_mlflow, skip_gradcam_check=a.skip_gradcam_check)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
