# UCIP API + workers + built web workbench (CPU-only, local/research-server mode)
FROM node:22-slim AS web
WORKDIR /web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UCIP_HOME=/data UCIP_ISOLATION=process \
    UCIP_WEB_DIST=/app/apps/web/dist UV_SYSTEM_PYTHON=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv && useradd --create-home --uid 10001 ucip && mkdir -p /data && chown ucip /data
WORKDIR /app
COPY pyproject.toml README.md ./
COPY packages ./packages
COPY apps ./apps
COPY docs ./docs
COPY domains ./domains
RUN uv pip install --no-cache ".[all]"
COPY --from=web /web/dist ./apps/web/dist
USER ucip
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')"
CMD ["ucip", "serve", "--host", "0.0.0.0", "--port", "8000", "--isolation", "process"]
