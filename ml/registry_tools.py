import json
import hashlib
from pathlib import Path
from backend.app.config import settings


def artifact_digest(path):
    with Path(path).open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def save_override(entry):
    settings.runtime.mkdir(parents=True, exist_ok=True)
    path = settings.runtime / "trained_registry.json"
    existing = json.loads(path.read_text()) if path.exists() else []
    rows = [m for m in existing if m["id"] != entry["id"]] + [entry]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2) + "\n")
    tmp.replace(path)
