import hashlib
import importlib.util
import json
from pathlib import Path
from functools import lru_cache
from .config import settings

@lru_cache(maxsize=64)
def file_hash(path, size, modified):
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()

def read_registry():
    original=json.loads((settings.models_dir/"registry.json").read_text())
    override=settings.runtime/"trained_registry.json"
    if override.exists():
        updates=json.loads(override.read_text())
        valid={x["id"]:x for x in original}
        valid.update({x["id"]:x for x in updates})
        original=list(valid.values())
    return original

def artifact_path(model):
    path=(settings.root/model["artifact"]).resolve()
    if not path.is_relative_to(settings.root.resolve()):
        raise ValueError("Artifact must be within project.")
    return path

def model_status(model, check_hash=False):
    p=artifact_path(model)
    if not p.is_file(): return "missing"
    with p.open("rb") as f:
        if f.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            return "lfs_pointer"
    stat=p.stat()
    if model.get("size_bytes") and stat.st_size != model["size_bytes"]: return "size_mismatch"
    if model.get("sha256") and check_hash and file_hash(str(p),stat.st_size,stat.st_mtime_ns)!=model["sha256"]:
        return "checksum_mismatch"
    if not model.get("verified") or model.get("output") not in {"softmax","sigmoid","logits","logit"}:
        return "unverified"
    if not importlib.util.find_spec("tensorflow"): return "runtime_missing"
    return "ready"

def models_summary():
    return [{**{k:m.get(k) for k in ["id","name","version","input_size","notes"]},"status":model_status(m),"size_bytes":m.get("size_bytes"),"gradcam_supported":m["id"]!="vit"} for m in read_registry()]

def get_model(mid):
    return next((m for m in read_registry() if m["id"]==mid),None)
