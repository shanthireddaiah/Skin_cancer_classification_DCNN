"""Train only after complete dataset checks; the holdout test split is never used here."""
import argparse
import json
import os
import uuid
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backend.app.config import settings
from ml.dataset import find_near_duplicates, require_dataset
from ml.registry_tools import artifact_digest, save_override


def main():
    from ml.architectures import MODEL_SPECS, build_model

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=settings.data_dir)
    p.add_argument("--model", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--size", type=int, default=0, help="Override input resolution (defaults to model specification).")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fine-tune-lr", type=float, default=1e-5)
    p.add_argument("--fine-tune-layers", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fine-tune-epochs", type=int, default=0)
    p.add_argument("--scratch", action="store_true", help="No pretrained ImageNet weights (experimental only).")
    p.add_argument("--check-near-dups", action="store_true", help="Run dHash near-duplicate cross-split leakage check.")
    p.add_argument("--confirm-data", action="store_true", help="Confirm dataset license, split independence and patient overlap review.")
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args()

    if not a.confirm_data:
        raise SystemExit("Confirm dataset provenance/licensing and split independence using --confirm-data.")
    if a.epochs < 1 or a.batch < 1 or a.fine_tune_epochs < 0 or a.patience < 1:
        raise SystemExit("Invalid training configuration.")

    try:
        audit = require_dataset(a.data)
    except ValueError as exc:
        raise SystemExit(str(exc))

    near_dups = None
    if a.check_near_dups:
        near_dups = find_near_duplicates(a.data, max_distance=2, same_class_only=True)
        if near_dups["cross_split_pairs"]:
            raise SystemExit(f"Near-duplicate cross-split leakage detected ({len(near_dups['cross_split_pairs'])} pairs). Resolve before training.")

    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(a.seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    spec = MODEL_SPECS[a.model]
    size = a.size or spec["default_size"]
    if not 32 <= size <= 1024:
        raise SystemExit("Unsupported input dimension.")

    def load(split, shuffle):
        return keras.utils.image_dataset_from_directory(
            a.data / split,
            labels="inferred",
            label_mode="int",
            class_names=["benign", "malignant"],
            image_size=(size, size),
            batch_size=a.batch,
            shuffle=shuffle,
            seed=a.seed,
        )

    train = load("train", True)
    val = load("val", False)
    aug = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.12),
            keras.layers.RandomZoom(0.10),
            keras.layers.RandomContrast(0.10),
        ]
    )
    train = train.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val = val.prefetch(tf.data.AUTOTUNE)

    c = audit["counts"]["train"]
    total = sum(c.values())
    weights = {0: total / (2 * c["benign"]), 1: total / (2 * c["malignant"])}

    model, base = build_model(a.model, size=size, pretrained=not a.scratch)
    run_id = f"{a.model}-{uuid.uuid4().hex[:10]}"
    out = settings.runtime / "experiments" / run_id
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "best.keras"

    def compile_model(lr):
        model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    def fit_callbacks(path, patience):
        return [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, patience // 2), min_lr=1e-7),
            keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
        ]

    compile_model(a.lr)
    h = model.fit(train, validation_data=val, epochs=a.epochs, class_weight=weights, callbacks=fit_callbacks(checkpoint, a.patience))
    hist = {k: list(map(float, v)) for k, v in h.history.items()}
    best = keras.models.load_model(checkpoint, compile=False, safe_mode=True)

    if base is not None and not a.scratch and a.fine_tune_epochs:
        # Keep batch normalization frozen; compare fine-tuned val_loss against stage 1.
        baseline_loss = min(hist["val_loss"])
        base.trainable = True
        if a.fine_tune_layers > 0 and len(base.layers) > a.fine_tune_layers:
            for layer in base.layers[: -a.fine_tune_layers]:
                layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        model.set_weights(best.get_weights())
        compile_model(a.fine_tune_lr)
        fine_path = out / "fine.keras"
        f = model.fit(
            train,
            validation_data=val,
            epochs=a.fine_tune_epochs,
            class_weight=weights,
            callbacks=fit_callbacks(fine_path, max(2, a.patience - 1)),
        )
        for k, v in f.history.items():
            hist.setdefault(k, []).extend(map(float, v))
        if min(f.history["val_loss"]) < baseline_loss:
            best = keras.models.load_model(fine_path, compile=False, safe_mode=True)

    models_dir = settings.runtime / "models"
    models_dir.mkdir(exist_ok=True)
    artifact = models_dir / (run_id + ".keras")
    best.save(artifact)
    entry = {
        "id": a.model,
        "name": spec["name"],
        "version": run_id,
        "artifact": artifact.relative_to(settings.root).as_posix(),
        "input_size": [size, size],
        "preprocessing": "raw_0_255",
        "output": "softmax",
        "classes": ["benign", "malignant"],
        "verified": True,
        "sha256": artifact_digest(artifact),
        "size_bytes": artifact.stat().st_size,
        "notes": "Trained with recorded configuration. Test evaluation required; not clinically validated.",
    }
    save_override(entry)
    config = {
        "run_id": run_id,
        "model_id": a.model,
        "artifact": entry["artifact"],
        "input_size": [size, size],
        "seed": a.seed,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "fine_tune_lr": a.fine_tune_lr,
        "fine_tune_layers": a.fine_tune_layers,
        "fine_tune_epochs": a.fine_tune_epochs,
        "scratch": a.scratch,
        "class_weights": weights,
        "dataset_counts": audit["counts"],
        "dataset_sha256": audit["dataset_sha256"],
        "near_duplicate_check": near_dups,
        "holdout_used": False,
        "registry_entry": entry,
    }
    (out / "training_config.json").write_text(json.dumps(config, indent=2))
    (out / "training_history.json").write_text(json.dumps(hist, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, lab in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        ax.plot(hist[key], label="Training")
        ax.plot(hist["val_" + key], label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.legend()
    fig.savefig(out / "training_curves.png", dpi=130)
    plt.close(fig)

    if not a.no_mlflow:
        import mlflow

        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "True")
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or (settings.runtime / "mlruns").resolve().as_uri())
        mlflow.set_experiment("DermaVision")
        with mlflow.start_run(run_name=run_id):
            mlflow.log_params(
                {
                    "model": a.model,
                    "input_size": size,
                    "seed": a.seed,
                    "epochs": a.epochs,
                    "batch": a.batch,
                    "lr": a.lr,
                    "fine_tune_epochs": a.fine_tune_epochs,
                    "scratch": a.scratch,
                    "dataset_sha256": audit["dataset_sha256"],
                }
            )
            for i in range(len(hist["loss"])):
                mlflow.log_metrics({k: v[i] for k, v in hist.items() if len(v) > i}, step=i)
            for report in ("training_config.json", "training_history.json", "training_curves.png"):
                mlflow.log_artifact(str(out / report), artifact_path="training")
            mlflow.log_param("model_sha256", entry["sha256"])

    print("Training complete:", run_id, "; test set not used. Run ml.evaluate separately after final selection.")


if __name__ == "__main__":
    main()
