"""Tests newly created tiny synthetic fixtures only; never publish fixture output as a prediction."""
import json
import zipfile
import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")
from backend.app.config import settings
from ml.architectures import MODEL_SPECS, build_model
from ml.dataset import audit_dataset, find_near_duplicates, prepare_isic2017, prepare_stratified_working_copy
from ml.gradcam import overlay
from ml.inference import scores_from_output
from ml.registry_tools import artifact_digest
from scripts.import_artifacts import import_bundle


def test_gradcam_and_keras_artifact(tmp_path):
    inp = tf.keras.Input((32, 32, 3))
    x = tf.keras.layers.Conv2D(2, 3, activation="relu", kernel_initializer="ones", bias_initializer="ones")(inp)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    out = tf.keras.layers.Dense(
        2, activation="softmax", kernel_initializer=tf.keras.initializers.Constant([[0.001, -0.001], [0.001, -0.001]])
    )(x)
    model = tf.keras.Model(inp, out)
    p = tmp_path / "test.keras"
    model.save(p)
    loaded = tf.keras.models.load_model(p, compile=False, safe_mode=True)
    batch = np.full((1, 32, 32, 3), 10, dtype=np.float32)
    scores = scores_from_output(loaded(batch).numpy(), "softmax")
    assert abs(sum(scores) - 1) < 1e-5
    result = overlay(loaded, batch, Image.new("RGB", (32, 32), (10, 10, 10)), 0, "softmax")
    assert result.size == (32, 32)


def test_all_seven_architectures_save_load_and_gradcam(tmp_path):
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 235, (64, 64, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr)
    batch = arr[None, ...].astype(np.float32)

    for mid in MODEL_SPECS:
        model, _ = build_model(mid, size=64, pretrained=False)
        p = tmp_path / f"{mid}.keras"
        model.save(p)
        loaded = tf.keras.models.load_model(p, compile=False, safe_mode=True)
        scores = scores_from_output(loaded(batch, training=False).numpy(), "softmax")
        assert abs(sum(scores) - 1.0) < 1e-4
        if mid != "vit":
            # Random untrained weights at 64x64 may yield zero positive activation for some seeds;
            # verify Grad-CAM either renders a 64x64 image or raises explicit ValueError.
            try:
                cam = overlay(loaded, batch, pil_img, 1, "softmax")
                assert cam.size == (64, 64)
            except ValueError as exc:
                assert "activation" in str(exc).lower()


def test_isic2017_prepare_and_near_duplicate_check(tmp_path):
    raw = tmp_path / "raw"
    specs = {}
    rng = np.random.default_rng(11)
    for split in ("train", "val", "test"):
        img_dir = raw / split
        img_dir.mkdir(parents=True)
        csv_path = raw / f"{split}.csv"
        rows = ["image_id,melanoma,seborrheic_keratosis"]
        for idx, (mel, sk) in enumerate([(0.0, 0.0), (1.0, 0.0)]):
            img_id = f"ISIC_{split}_{idx}"
            arr = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / f"{img_id}.jpg")
            rows.append(f"{img_id},{mel},{sk}")
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        specs[split] = (img_dir, csv_path)

    out_dir = tmp_path / "prepared"
    stats = prepare_isic2017(specs, out_dir, resize_max=0)
    assert stats["copied"] == 6
    audit = audit_dataset(out_dir)
    assert audit["training_ready"] is True
    near = find_near_duplicates(out_dir)
    assert near["checked"] == 6


def test_import_bundle_round_trip(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "runtime").mkdir(parents=True)
    monkeypatch.setattr(settings, "root", proj)
    monkeypatch.setattr(settings, "runtime", proj / "runtime")

    src = tmp_path / "bundle_src"
    (src / "models").mkdir(parents=True)
    (src / "experiments" / "dcnn-eval-abc123").mkdir(parents=True)

    model, _ = build_model("dcnn", size=64, pretrained=False)
    kpath = src / "models" / "dcnn-abc123.keras"
    model.save(kpath)

    entry = {
        "id": "dcnn",
        "name": "DCNN",
        "version": "dcnn-abc123",
        "artifact": "runtime/models/dcnn-abc123.keras",
        "input_size": [64, 64],
        "preprocessing": "raw_0_255",
        "output": "softmax",
        "classes": ["benign", "malignant"],
        "verified": True,
        "sha256": artifact_digest(kpath),
        "size_bytes": kpath.stat().st_size,
        "notes": "Synthetic bundle test.",
    }
    (src / "trained_registry.json").write_text(json.dumps([entry]), encoding="utf-8")
    (src / "experiments" / "dcnn-eval-abc123" / "metrics.json").write_text(
        json.dumps({"run_id": "dcnn-eval-abc123", "model_id": "dcnn", "accuracy": 0.5}), encoding="utf-8"
    )

    zip_file = tmp_path / "artifacts.zip"
    with zipfile.ZipFile(zip_file, "w") as zf:
        for f in src.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src))

    summary = import_bundle(zip_file, skip_gradcam_check=True)
    assert summary["imported_models"] == ["dcnn"]
    assert summary["imported_experiments"] == ["dcnn-eval-abc123"]
    assert (proj / "runtime" / "models" / "dcnn-abc123.keras").is_file()
    assert (proj / "runtime" / "trained_registry.json").is_file()


def test_stratified_working_copy_preserves_source_and_dedupes(tmp_path):
    src = tmp_path / "raw"
    rng = np.random.default_rng(19)
    for cls, count in [("benign", 14), ("malignant", 6)]:
        d = src / ("train" if cls == "benign" else "test") / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            arr = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"img_{i}.jpg", format="JPEG", quality=95)
    # Add an exact duplicate in benign
    dup_src = src / "train" / "benign" / "img_0.jpg"
    (src / "test" / "benign").mkdir(parents=True, exist_ok=True)
    (src / "test" / "benign" / "dup_0.jpg").write_bytes(dup_src.read_bytes())

    out = tmp_path / "working"
    report = prepare_stratified_working_copy(src, out, ratios=(0.70, 0.15, 0.15), seed=42, near_dup_distance=2)
    assert report["source_valid_images"] == 21
    assert report["unique_images_copied"] == 20
    assert len(report["removed_exact_duplicates"]) == 1
    assert report["cross_split_same_class_near_dups"] == 0
    assert report["audit"]["training_ready"] is True
    assert (out / "split_manifest.json").is_file()
    # Original exact duplicate remains untouched in source
    assert (src / "test" / "benign" / "dup_0.jpg").is_file()
