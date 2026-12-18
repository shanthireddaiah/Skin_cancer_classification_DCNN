# Recover old trained models

The supplied GitHub ZIP contains five tiny Git LFS pointers at their original models/ paths. They are deliberately retained; do not rename them to .keras or try to load the pointer text with TensorFlow.

Artifact sizes stated in pointers:
- DCNN: 708,962,280 bytes
- AlexNet: 708,974,352 bytes
- DenseNet201: 299,353,392 bytes
- MobileNetV2: 90,500,888 bytes
- VGG16: 220,813,472 bytes

Total: approximately 2.03 GB. ResNet101 is referenced by the old app but is not in the archive.
The new registry stores the SHA-256 and size from each pointer. It reports missing, LFS pointer, integrity mismatch, unverified metadata or ready.

## Get actual weights
Use the original Git clone (not the source ZIP) in a separate directory and confirm it is your repository. Install Git LFS, run git lfs install, then git lfs pull as needed. Large downloads might require quota, access and disk space. If this fails, obtain the original authorized artifacts from their owner. Copy the real matching .h5 files into Skin_Cancer/models/ using the same filenames. Do not invent or download unrelated weights just to make the dashboard show a ready model.

## Verify original training settings
Read the original training notebook or request metadata from the original developer. The legacy app uses RGB raw 0–255 arrays and 128×128 or 256×256 dimensions depending on architecture; this does NOT prove that training used the same normalization or class order. The output shape is also unknown. Do not guess.

After inspecting the training metadata and installing ML dependencies, use the verified metadata arguments:

    python -m scripts.verify_legacy --help

The confirmation command checks actual artifact size/hash, model shape and a synthetic forward pass. Only run it after confirming the original label map, input dimension, scaling and output convention. The runtime registry override is saved at runtime/trained_registry.json (not tracked by Git).

Never load untrusted model artifacts. A compatible .h5 file can still fail in the modern Keras runtime; if necessary restore it in an isolated trusted original environment and export a tested .keras version, retaining the original artifact.

Do not publish unverifiable diagnostic claims or scores. Run the held-out evaluator only with licensed independent test data.

## Retraining on Kaggle (when original weights are unavailable)
If the original `.h5` weights cannot be recovered, create a deduplicated 70/15/15 working copy (`python -m scripts.prepare_dataset --overwrite`) and train verified `.keras` replacements for all 7 models (`dcnn`, `alexnet`, `densenet201`, `vgg16`, `mobilenetv2`, `efficientnetv2`, `vit`) using `notebooks/DermaVision_Kaggle_Training.ipynb` on Kaggle GPU, then validate and import the exported artifact bundle locally via:

    python -m scripts.import_artifacts path\to\dermavision_kaggle_artifacts.zip
