# Render deployment (manual)

Use the single-origin Docker web service so React Router, FastAPI APIs, and secure session cookies share the same origin. Dockerfile builds the frontend and starts Uvicorn using Render's PORT environment value. The default build contains no actual model weights, no dataset images and no optional ML/AI runtimes. It can serve the read-only dashboard and model registry; its image count may be zero because the private dataset is not deployed.

1. Verify your intended Git branch and repository, and review any automatic redeployment rules.
2. Create a Render Docker Web Service linked to the approved branch. Build and deploy with the root Dockerfile. Set health check to /health.
3. For accounts use your existing reachable, protected MySQL database and DATABASE_URL. Set COOKIE_SECURE=true and APP_ORIGIN to the actual HTTPS service origin. Initialize the dv_* tables with python -m scripts.init_db in an authorized environment (or set AUTO_CREATE_TABLES=true on initial startup after reviewing permissions). Never embed credentials in the frontend.
4. Only install optional ML/AI dependencies after verifying plan resources and package compatibility. The Dockerfile supports INSTALL_ML and INSTALL_AI build arguments; use a reviewed Dockerfile/build configuration and no paid upgrade without approval.
5. Mount authorized model weights, runtime registry and Chroma/experiment data via a persistence strategy. The default filesystem is not durable. On Render a paid persistent disk can be mounted at /app/runtime. Registry paths for deployed models must refer to artifacts available inside the container. Exclude images and secrets from Git; review model artifact size and memory requirements first.
6. Set GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBEDDING_MODEL server-side if using an enabled API account; never send patient images or free-text personal information. Curated topic input only.
7. Test the public dashboard, auth when configured, model availability, exact artifact integrity and output handling. Do not open this research prototype for patient uploads.
8. Only merge or deploy after reviewing costs and access, model/data licenses, privacy and operational security.

Official documentation:
- https://render.com/docs/docker
- https://render.com/docs/disks
- https://render.com/docs/web-services

The app will remain available in read-only mode without MySQL; no production deployment has been performed here. Render plan capacity and available artifact storage are not verified.
