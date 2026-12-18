"""Explicit held-out evaluation; produces real metrics and Matplotlib charts."""
import argparse
import json
import os
import time
import uuid
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from backend.app.config import settings
from backend.app.model_registry import get_model, model_status
from ml.dataset import EXTENSIONS, audit_dataset
from ml.inference import _loaded, preprocess, scores_from_output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, default=settings.data_dir)
    p.add_argument("--confirm-holdout", action="store_true", help="Confirm authorized independent test data; not used for model selection.")
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args()
    if not a.confirm_holdout:
        raise SystemExit("Confirm independent held-out test data.")
    audit = audit_dataset(a.data)
    if (
        not all(audit["counts"]["test"].values())
        or audit["cross_split_duplicates"]
        or audit["label_conflicts"]
        or audit["invalid_images"]
        or any(any(x.startswith("test/") for x in group) for group in audit["duplicates"])
    ):
        raise SystemExit("Holdout has missing classes, invalid data or duplicates.")
    meta = get_model(a.model)
    if not meta or model_status(meta, True) != "ready":
        raise SystemExit("Verified model not available.")
    model = _loaded(meta)
    y = []
    scores = []
    latency = []
    pos = meta["classes"].index("malignant")
    for cls in ("benign", "malignant"):
        for path in sorted((a.data / "test" / cls).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            with Image.open(path) as img:
                batch = preprocess(ImageOps.exif_transpose(img).convert("RGB"), meta)
            start = time.perf_counter()
            raw = model(batch, training=False).numpy()
            latency.append((time.perf_counter() - start) * 1000)
            scores.append(scores_from_output(raw, meta["output"])[pos])
            y.append(int(cls == "malignant"))
    pred = (np.asarray(scores) > 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    run_id = f"{a.model}-eval-{uuid.uuid4().hex[:10]}"
    out = settings.runtime / "experiments" / run_id
    out.mkdir(parents=True)
    result = {
        "run_id": run_id,
        "model_id": a.model,
        "model_version": meta["version"],
        "test_count": len(y),
        "dataset_sha256": audit["dataset_sha256"],
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y, scores)),
        "confusion_matrix": cm.tolist(),
        "median_inference_ms": float(np.median(latency)),
        "threshold": 0.5,
        "notice": "Research holdout evaluation. Dataset independence confirmed by operator; not a clinical validation.",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, scores)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot(fpr, tpr, label=f"AUC = {result['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend()
    fig.savefig(out / "roc_curve.png", dpi=130)
    plt.close(fig)

    if not a.no_mlflow:
        import mlflow

        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "True")
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or (settings.runtime / "mlruns").resolve().as_uri())
        mlflow.set_experiment("DermaVision")
        with mlflow.start_run(run_name=run_id):
            mlflow.log_param("model", meta["version"])
            mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, (int, float))})
            mlflow.log_artifacts(str(out))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
