# DermaVision AI — Skin Cancer Classification Research Platform

A full-stack research and educational upgrade of the original Skin Cancer Classification DCNN project. This is **not a clinical diagnostic service** or a substitute for medical evaluation.

## Features

- **Primary Classification Workspace (`Classify`)**: Upload JPG/PNG skin lesion images (transient in-memory processing; images are not retained), select from 7 TensorFlow/Keras models (`DCNN`, `AlexNet`, `DenseNet201`, `VGG16`, `MobileNetV2`, `EfficientNetV2-B0`, `Vision Transformer`), and inspect confidence scores alongside **Grad-CAM** Side-by-Side / Blend visualizations (for the 6 CNN models).
- **Models & Evaluation**: Live model readiness registry, held-out test metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `Specificity`, `ROC-AUC`), confusion matrices, ROC curves, and dataset split audit.
- **Authentication & History**: MySQL-backed accounts (`dv_users`, `dv_sessions`, `dv_analyses`) using Argon2id password hashing and `HttpOnly` session cookies (`SameSite=Lax`), plus metadata-only prediction history. Minimum password length defaults to 6 characters locally and 12 characters for public deployments.
- **Floating Research Assistant**: Compact bottom-right chat widget powered by Gemini (`gemini-3.8-flash` with automatic fallback), `gemini-embedding-001`, ChromaDB, LangChain, and LangGraph RAG over `docs/knowledge/` and live aggregate metrics. Conversations stay active across page navigation and minimization.

## Quick Start (Windows PowerShell)

Python 3.11 and Node.js 22+ are recommended. Run from the project root:

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    Copy-Item .env.example .env
    cd frontend
    npm.cmd ci
    npm.cmd run build
    cd ..
    .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

Open `http://127.0.0.1:8000` (and `http://127.0.0.1:8000/docs` for Swagger UI). See [commands.txt](commands.txt) for the full command reference, or use `.\setup.ps1` and `.\start.ps1` (Linux: `./setup.sh` and `./start.sh`).

With no database, trained artifact, or Gemini key, the public model registry, evaluation comparisons, and dataset explorer remain accessible. Auth, inference, and the assistant require their respective configurations. **No fake predictions are ever generated.**

## Configure MySQL & Gemini

1. Create a MySQL database/schema (e.g., `dermavision`) and a minimally privileged user.
2. In `.env`, set `DATABASE_URL=mysql+pymysql://YOUR_USER:URL_ENCODED_PASSWORD@127.0.0.1:3306/dermavision` (URL-encode special characters). Keep `.env` private.
3. Initialize tables:

       .\.venv\Scripts\python.exe -m scripts.init_db

4. For the optional ML pipeline and AI Research Assistant, install optional requirements and configure `GEMINI_API_KEY`, `GEMINI_MODEL`, and `GEMINI_EMBEDDING_MODEL` in `.env`:

       .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt -r requirements-ai.txt

Production deployments should set `COOKIE_SECURE=true` and `APP_ORIGIN=https://your-domain` (see [docs/render.md](docs/render.md)).

## Dataset Preparation, Kaggle GPU Training & Integration

The original `data/` archive contains 1,052 images (`392` benign train, `360` benign test, `300` malignant test, `1` exact duplicate, no validation split). Audit it with:

    .\.venv\Scripts\python.exe -m scripts.audit_dataset

To prepare a clean, deduplicated **70% / 15% / 15%** stratified working copy (`1,051` unique images; same-class near-duplicates `dHash <= 2` grouped together to prevent leakage) without modifying `data/`:

    .\.venv\Scripts\python.exe -m scripts.prepare_dataset --source data --output runtime\dataset_prepared --overwrite

### Train & Evaluate Models

Supported `--model` options: `dcnn`, `alexnet`, `densenet201`, `vgg16`, `mobilenetv2`, `efficientnetv2`, `vit`.

    .\.venv\Scripts\python.exe -m ml.train --model efficientnetv2 --data runtime\dataset_prepared --epochs 20 --fine-tune-epochs 10 --batch 16 --check-near-dups --confirm-data
    .\.venv\Scripts\python.exe -m ml.evaluate --model efficientnetv2 --data runtime\dataset_prepared --confirm-holdout

For fast GPU training of all 7 models on Kaggle (`T4` / `2× T4`), run [notebooks/DermaVision_Kaggle_Training.ipynb](notebooks/DermaVision_Kaggle_Training.ipynb) using private Kaggle datasets, then verify and import the exported artifact bundle locally:

    .\.venv\Scripts\python.exe -m scripts.import_artifacts path\to\dermavision_kaggle_artifacts.zip

Imported `.keras` models, `runtime/trained_registry.json`, evaluation metrics/charts, and MLflow logs (`runtime/mlruns`) are stored under `runtime/` and excluded from Git.

## Testing

    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    .\.venv\Scripts\python.exe -m compileall -q backend ml scripts
    .\.venv\Scripts\python.exe -m pytest -v

## Docker and Render

Set `MYSQL_PASSWORD`, `MYSQL_ROOT_PASSWORD`, and `COMPOSE_DATABASE_URL` in `.env` for Docker Compose, and set `INSTALL_ML=true` / `INSTALL_AI=true` as needed. Start with `docker compose up --build`. See [docs/render.md](docs/render.md) for deployment details.

## Repository Structure

- `frontend/`: React, JavaScript, Vite, React Router, custom CSS.
- `backend/app/`: FastAPI app, Argon2id/session auth, model registry, dataset/evaluation APIs, RAG assistant.
- `ml/`: dataset audits & near-duplicate checks, 7 Keras architectures, training, evaluation, inference, Grad-CAM, OpenCV image quality.
- `scripts/`: `init_db.py`, `audit_dataset.py`, `prepare_dataset.py`, `prepare_isic2017.py`, `import_artifacts.py`, `verify_legacy.py`.
- `notebooks/`: `DermaVision_Kaggle_Training.ipynb` for Kaggle GPU training & packaging.
- `models/`: `registry.json` (model weights are excluded from Git and stored locally in `runtime/models/`).
- `data/` & `images/`: local research images (excluded from Git).
- `legacy/`: archived original Flask source and templates (never deployed).
- `runtime/`: local generated models, prepared dataset, evaluation charts, ChromaDB, and MLflow runs (excluded from Git).
- `docs/`: architecture, model recovery, verification notes, Git guide, Render deployment, and RAG knowledge docs.

## Credits, Licensing & Limitations

Original model architectures and archived Flask source are preserved under `legacy/`. Original dataset licensing is not established in the supplied archive (`data/` and `images/` are excluded from Git). Historical values in `skin1.csv` are unverified baseline references. This software is strictly for research and educational use and does not provide clinical diagnosis.

Repository: https://github.com/shanthireddaiah/Skin_cancer_classification_DCNN
