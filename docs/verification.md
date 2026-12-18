# Delivery verification

## Passed
- React Vite production build with lockfile.
- Chromium inspection at 1440px desktop and 390px mobile: public dashboard, both Matplotlib chart loads, all sidebar routes, model listing, dataset page, image upload preview, missing-model disabled inference, dark/light mode, mobile navigation and no document horizontal overflow.
- Eight Pytest core API tests with isolated database and synthetic dataset fixtures: public APIs, account registration, Argon2 hashing, login/logout, CSRF request checks, user history access control, missing model weights, image validation, assistant citation checks and dataset training guard.
- Three optional TensorFlow tests: small synthetic CNN save/load and Grad-CAM, experimental Vision Transformer save/load, EfficientNetV2 construction and forward pass.
- One optional assistant test with actual ChromaDB, LangChain and LangGraph and a mocked Gemini client; no paid external request.
- Separate isolated synthetic ViT training (one epoch), artifact registry round-trip and held-out metric/ROC/confusion chart generation. Synthetic artifacts and metrics were deleted; they are not presented as skin-lesion research results.
- Combined optional Python dependency resolver dry run succeeded. Framework transitive dependencies may include packages not explicitly selected as application technologies; the application itself uses only the approved stack.

## Not verified / pending
- Real inference with supplied model architectures: ZIP contains only five Git LFS pointers, not their trained weights. ResNet101 weight absent. Verify original preprocessing/output/class order before enabling legacy models.
- Real EfficientNetV2 / ViT training and clinical performance: no complete licensed training and validation sets supplied. Historical CSV values were not independently reproduced.
- Live MySQL server, real Gemini credentials/quotas/responses, actual MLflow tracking session, Docker image execution, Windows scripts execution, GitHub Actions runner and Render deployment require the user's local/service environment. MLflow file-backed development setup is included; optional synthetic training used --no-mlflow.
- Dataset license, near duplicates, patient-level split leakage, external validation and production security review remain unconfirmed. Dataset provenance and asset permissions should be resolved before publishing.
- The research assistant restricts questions to curated technical topics to keep free-text personal information out of external providers. This is a deliberate privacy design decision.
- No GitHub push or paid deployment was performed.
