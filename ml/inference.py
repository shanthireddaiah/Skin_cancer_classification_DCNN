"""Verified artifact only; never synthesize predictions or heatmaps."""
import base64
import gc
import io
import threading
import time
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

class ImageInputError(ValueError): pass
class ModelUnavailable(RuntimeError): pass
class PredictionError(RuntimeError): pass
_cache={}
_lock=threading.RLock()

def decode_image(payload):
    try:
        with Image.open(io.BytesIO(payload)) as img:
            if img.format not in ("JPEG","PNG") or getattr(img,"is_animated",False):
                raise ImageInputError("Upload a single JPEG or PNG image.")
            if img.width*img.height>16_000_000 or min(img.size)<32:
                raise ImageInputError("Image must be at least 32×32 and at most 16 megapixels.")
            img.verify()
        with Image.open(io.BytesIO(payload)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ImageInputError("Invalid or corrupted image.") from exc

def preprocess(img, meta):
    h,w=meta["input_size"]
    arr=np.asarray(img.resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)
    method=meta["preprocessing"]
    if method=="unit_0_1": arr/=255.0
    elif method=="minus1_1": arr=arr/127.5-1
    elif method!="raw_0_255": raise PredictionError("Unknown preprocessing configuration.")
    return arr[None,...]

def scores_from_output(raw, output):
    v=np.asarray(raw,dtype=float).reshape(-1)
    if not np.isfinite(v).all(): raise PredictionError("Non-finite output.")
    if output in ("sigmoid","logit"):
        if len(v)!=1: raise PredictionError("Binary output shape mismatch.")
        p=float(v[0]) if output=="sigmoid" else float(1/(1+np.exp(-np.clip(v[0],-700,700))))
        v=np.array([1-p,p])
    elif output in ("softmax","logits"):
        if len(v)!=2: raise PredictionError("Two-class output shape mismatch.")
        if output=="logits":
            v=np.exp(v-v.max()); v/=v.sum()
    else: raise PredictionError("Unverified output type.")
    if np.any(v<0) or np.any(v>1) or not np.isclose(v.sum(),1,atol=1e-3):
        raise PredictionError("Invalid normalized scores.")
    return v.tolist()

def _loaded(meta):
    import tensorflow as tf
    from backend.app.model_registry import artifact_path, model_status
    status=model_status(meta,True)
    if status!="ready": raise ModelUnavailable("Model unavailable: "+status)
    path=artifact_path(meta)
    key=(str(path),path.stat().st_mtime_ns)
    if key not in _cache:
        # Retain at most one model; legacy weights may be large.
        _cache.clear()
        tf.keras.backend.clear_session()
        gc.collect()
        if meta["id"]=="vit":
            from ml.architectures import build_vit  # registers positional embedding layer
        try: model=tf.keras.models.load_model(path,compile=False,safe_mode=True)
        except Exception as exc: raise ModelUnavailable("Cannot load artifact in installed TensorFlow/Keras runtime.") from exc
        if len(model.inputs)!=1 or len(model.outputs)!=1:
            raise ModelUnavailable("Unsupported multiple-input/output model.")
        shape=model.input_shape
        if tuple(shape[1:])!=tuple(meta["input_size"])+(3,):
            raise ModelUnavailable("Artifact input shape does not match registry.")
        _cache[key]=model
    return _cache[key]

def predict(payload,meta,explain=False):
    from backend.app.model_registry import model_status
    if model_status(meta)!="ready": raise ModelUnavailable("Model unavailable: "+model_status(meta))
    img=decode_image(payload); start=time.perf_counter()
    from ml.quality import describe
    quality=describe(img)
    with _lock:
        model=_loaded(meta)
        batch=preprocess(img,meta)
        raw=model(batch,training=False).numpy()
        scores=scores_from_output(raw,meta["output"])
        index=int(np.argmax(scores)); label=meta["classes"][index]
        result={"model_id":meta["id"],"model_name":meta["name"],"version":meta["version"],
                "predicted_class":label,"scores":dict(zip(meta["classes"],scores)),
                "latency_ms":round((time.perf_counter()-start)*1000,1),
                "notice":"Research model output, not a medical diagnosis or a calibrated cancer risk estimate.",
                "image_properties":quality,"heatmap":None,"explanation_status":"not_requested"}
        if explain:
            if meta["id"]=="vit": result["explanation_status"]="unsupported_architecture"
            else:
                try:
                    from ml.gradcam import overlay
                    buf=io.BytesIO(); overlay(model,batch,img,index,meta["output"]).save(buf,format="PNG")
                    result["heatmap"]="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
                    result["explanation_status"]="generated"
                except Exception:
                    result["explanation_status"]="unavailable_for_this_model"
        return result
