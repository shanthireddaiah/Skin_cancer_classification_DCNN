"""Class activation overlay for compatible CNNs; nested graph support is best effort."""
import numpy as np
from PIL import Image


def _spatial_candidates(model):
    candidates = []
    for layer in model.layers:
        try:
            shape = layer.output.shape
            if len(shape) == 4 and shape[1] is not None and shape[2] is not None and min(shape[1], shape[2]) > 1:
                candidates.append(layer)
        except (AttributeError, TypeError, ValueError):
            continue
    return candidates


def _sequential_forward_with_target(model, x, target_layer):
    """Fallback forward pass for sequential top-level graphs with a nested Functional layer."""
    features = None
    cur = x
    for layer in model.layers:
        if isinstance(layer, type(model.layers[0])) and layer is model.layers[0]:
            continue
        cur = layer(cur, training=False)
        if layer is target_layer:
            features = cur
    return features, cur


def overlay(model, batch, original, class_index, output):
    import tensorflow as tf

    candidates = _spatial_candidates(model)
    if not candidates:
        raise ValueError("No compatible spatial feature layer.")
    layer = candidates[-1]
    x = tf.convert_to_tensor(batch)
    try:
        grad_model = tf.keras.Model(model.inputs, [layer.output, model.output])
    except ValueError:
        grad_model = None

    with tf.GradientTape() as tape:
        tape.watch(x)
        if grad_model is not None:
            features, pred = grad_model(x, training=False)
        else:
            features, pred = _sequential_forward_with_target(model, x, layer)
            if features is None:
                raise ValueError("No compatible spatial feature layer.")
        if output in ("sigmoid", "logit"):
            score = pred[:, 0] if class_index == 1 else (-pred[:, 0] if output == "logit" else 1 - pred[:, 0])
        else:
            score = pred[:, class_index]
    grad = tape.gradient(score, features)
    if grad is None:
        raise ValueError("Disconnected feature layer.")
    weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0].numpy()
    maximum = float(heat.max())
    if maximum <= 0 or not np.isfinite(heat).all():
        raise ValueError("No usable positive activation.")
    heat = np.clip(heat / maximum, 0, 1)
    heat_img = Image.fromarray(np.uint8(heat * 255)).resize(original.size, Image.Resampling.BILINEAR)
    a = np.asarray(heat_img, dtype=np.float32) / 255
    # A high-activation warm overlay blended in original coordinate space.
    colors = np.stack([np.ones_like(a), 0.15 + 0.55 * (1 - a), 0.05 * np.ones_like(a)], axis=-1) * 255
    base = np.asarray(original, dtype=np.float32)
    opacity = (a * 0.60)[..., None]
    return Image.fromarray(np.uint8(np.clip(base * (1 - opacity) + colors * opacity, 0, 255)))
