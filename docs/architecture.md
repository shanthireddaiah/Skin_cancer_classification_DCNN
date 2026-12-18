# Architecture

React/Vite/React Router and custom CSS -> same-origin FastAPI -> model registry, preprocessing, verified TensorFlow inference, optional Grad-CAM, MySQL accounts and metadata-only results. Matplotlib generates public aggregate charts. LangGraph coordinates curated research document retrieval in ChromaDB, read-only aggregate metrics tool calls and Gemini JSON generation with citation-ID validation.

Legacy Flask code is archived under legacy/. Original model/data paths are retained. The old application is insecure and is not a supported production path. The original unused maps API key was redacted in archived templates. The plaintext legacy user accounts are intentionally not imported: users register new secure accounts (dv_users/dv_sessions/dv_analyses). No legacy table is modified. Auth/session tests use isolated SQLite strictly as a test fixture, not as the application database. MySQL live integration requires the owner's configured server.

Training and evaluation are independent scripts; the validation set drives model selection, while the held-out test set is evaluated separately. Experiment results are not silently substituted by historical CSV scores. The MLflow option records parameters and measured metrics. Model weights are lazy-loaded one at a time. Grad-CAM failures are explicit.

The Gemini assistant uses a curated question selector, not open free-text medical chat, to avoid transmitting personal information. It never interprets images and cannot override inference. Citation-ID validation is not verification of every generated claim. User questions and personal identifiers are not persisted to ChromaDB.
