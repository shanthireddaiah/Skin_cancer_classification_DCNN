FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib
ARG INSTALL_ML=false
ARG INSTALL_AI=false
COPY requirements*.txt ./
RUN if [ "$INSTALL_ML" = "true" ] && [ "$INSTALL_AI" = "true" ]; then pip install --no-cache-dir -r requirements-ml.txt -r requirements-ai.txt; \
    elif [ "$INSTALL_ML" = "true" ]; then pip install --no-cache-dir -r requirements-ml.txt; \
    elif [ "$INSTALL_AI" = "true" ]; then pip install --no-cache-dir -r requirements-ai.txt; \
    else pip install --no-cache-dir -r requirements.txt; fi
COPY backend/ backend/
COPY ml/ ml/
COPY scripts/ scripts/
COPY docs/ docs/
COPY models/registry.json models/registry.json
COPY skin1.csv skin1.csv
COPY --from=ui /ui/dist frontend/dist
RUN mkdir -p /app/runtime /app/data /tmp/matplotlib && useradd -m -u 10001 derma && chown -R derma:derma /app/runtime /tmp/matplotlib
USER derma
EXPOSE 8000
CMD ["sh","-c","exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
