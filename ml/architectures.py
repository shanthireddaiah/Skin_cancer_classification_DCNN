"""Architectures for new experiments. No weights are shipped for these models."""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

@keras.utils.register_keras_serializable(package="DermaVision")
class PatchPositions(layers.Layer):
    """Learnable 1D positional embeddings for Vision Transformer patch tokens."""

    def build(self, input_shape):
        self.positions = self.add_weight(
            name="position_embedding",
            shape=(1, input_shape[1], input_shape[2]),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.positions


def _classification_head(x, dropout=0.2, dense_units=0):
    x = layers.GlobalAveragePooling2D()(x)
    if dense_units:
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(dense_units, activation="relu")(x)
        x = layers.Dropout(max(0.1, dropout - 0.1))(x)
    else:
        x = layers.Dropout(dropout)(x)
    return layers.Dense(2, activation="softmax")(x)


def _transfer_cnn(backbone_cls, name, size=224, pretrained=True, preprocess_fn=None):
    inp = keras.Input((size, size, 3))
    x = preprocess_fn(inp) if preprocess_fn is not None else inp
    kwargs = {"include_top": False, "weights": "imagenet" if pretrained else None, "input_shape": (size, size, 3)}
    if backbone_cls is keras.applications.EfficientNetV2B0:
        kwargs["include_preprocessing"] = True
    base = backbone_cls(**kwargs)
    base.trainable = not pretrained
    x = base(x, training=False if pretrained else None)
    # Expose a top-level spatial tensor so Grad-CAM connects cleanly in Keras 3.
    x = layers.Activation("linear", name="gradcam_features")(x)
    out = _classification_head(x, dropout=0.25)
    return keras.Model(inp, out, name=name), base


def _densenet_preprocess(inp):
    x = layers.Rescaling(1.0 / 255.0)(inp)
    return layers.Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
    )(x)


def _vgg_preprocess(inp):
    # RGB->BGR channel swap + Caffe BGR mean subtraction via built-in Conv2D (safe_mode compatible).
    conv = layers.Conv2D(3, 1, use_bias=True, trainable=False, name="vgg_preprocess")
    x = conv(inp)
    kernel = np.array([[[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]]], dtype=np.float32)
    bias = np.array([-103.939, -116.779, -123.68], dtype=np.float32)
    conv.set_weights([kernel, bias])
    return x


def _mobilenet_preprocess(inp):
    return layers.Rescaling(1.0 / 127.5, offset=-1.0)(inp)


def build_dcnn(size=256):
    """Deep CNN for 256x256 raw_0_255 RGB skin lesion images."""
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inp)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Activation("linear", name="gradcam_features")(x)
    return keras.Model(inp, _classification_head(x, dropout=0.3, dense_units=128), name="dermavision_dcnn")


def build_alexnet(size=256):
    """AlexNet-style CNN with global average pooling head for raw_0_255 RGB inputs."""
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inp)
    for filters, ksize, stride, pad, pool in [
        (96, 11, 4, "valid", True),
        (256, 5, 1, "same", True),
        (384, 3, 1, "same", False),
        (384, 3, 1, "same", False),
        (256, 3, 1, "same", True),
    ]:
        x = layers.Conv2D(filters, ksize, strides=stride, padding=pad, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if pool:
            x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    x = layers.Activation("linear", name="gradcam_features")(x)
    return keras.Model(inp, _classification_head(x, dropout=0.4, dense_units=256), name="dermavision_alexnet")


def build_densenet201(size=224, pretrained=True):
    """DenseNet201 transfer-learning classifier expecting raw_0_255 RGB inputs."""
    return _transfer_cnn(keras.applications.DenseNet201, "dermavision_densenet201", size, pretrained, _densenet_preprocess)


def build_vgg16(size=224, pretrained=True):
    """VGG16 transfer-learning classifier expecting raw_0_255 RGB inputs."""
    return _transfer_cnn(keras.applications.VGG16, "dermavision_vgg16", size, pretrained, _vgg_preprocess)


def build_mobilenetv2(size=224, pretrained=True):
    """MobileNetV2 transfer-learning classifier expecting raw_0_255 RGB inputs."""
    return _transfer_cnn(keras.applications.MobileNetV2, "dermavision_mobilenetv2", size, pretrained, _mobilenet_preprocess)


def build_efficientnet(size=224, pretrained=True):
    """EfficientNetV2-B0 transfer-learning classifier expecting raw_0_255 RGB inputs."""
    return _transfer_cnn(keras.applications.EfficientNetV2B0, "dermavision_efficientnetv2", size, pretrained)


def build_vit(size=224, patch=16, dim=96, blocks=4, heads=4):
    """Experimental Vision Transformer classifier expecting raw_0_255 RGB inputs."""
    if size % patch:
        raise ValueError("Image size must be divisible by patch size.")
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 255)(inp)
    x = layers.Conv2D(dim, patch, strides=patch, padding="valid")(x)
    x = layers.Reshape(((size // patch) ** 2, dim))(x)
    x = PatchPositions()(x)
    for _ in range(blocks):
        z = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.Add()([x, layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=0.1)(z, z)])
        z = layers.LayerNormalization(epsilon=1e-6)(x)
        z = layers.Dense(dim * 2, activation="gelu")(z)
        z = layers.Dropout(0.1)(z)
        z = layers.Dense(dim)(z)
        x = layers.Add()([x, z])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.2)(x)
    return keras.Model(inp, layers.Dense(2, activation="softmax")(x), name="dermavision_vit")


MODEL_SPECS = {
    "dcnn": {"name": "DCNN", "default_size": 256, "transfer": False, "builder": build_dcnn},
    "alexnet": {"name": "AlexNet", "default_size": 256, "transfer": False, "builder": build_alexnet},
    "densenet201": {"name": "DenseNet201", "default_size": 224, "transfer": True, "builder": build_densenet201},
    "vgg16": {"name": "VGG16", "default_size": 224, "transfer": True, "builder": build_vgg16},
    "mobilenetv2": {"name": "MobileNetV2", "default_size": 224, "transfer": True, "builder": build_mobilenetv2},
    "efficientnetv2": {"name": "EfficientNetV2-B0", "default_size": 224, "transfer": True, "builder": build_efficientnet},
    "vit": {"name": "Vision Transformer", "default_size": 224, "transfer": False, "builder": build_vit},
}


def build_model(model_id, size=None, pretrained=True):
    """Build any supported architecture and return (model, base_backbone_or_none)."""
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unsupported model id: {model_id}")
    spec = MODEL_SPECS[model_id]
    target_size = size or spec["default_size"]
    if spec["transfer"]:
        return spec["builder"](size=target_size, pretrained=pretrained)
    return spec["builder"](size=target_size), None
