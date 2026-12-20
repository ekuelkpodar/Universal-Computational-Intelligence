# UCIP on a Hugging Face Docker Space: API + process workers + built web workbench.
# Spaces run the container as uid 1000 and route traffic to app_port (8000, set in the Space README).
FROM node:22-slim AS web
WORKDIR /web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UCIP_ISOLATION=process \
    UCIP_HOME=/home/user/data UCIP_WEB_DIST=/home/user/app/apps/web/dist UV_SYSTEM_PYTHON=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv && useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY pyproject.toml README.md ./
COPY packages ./packages
COPY apps ./apps
COPY docs ./docs
COPY domains ./domains
RUN uv pip install --no-cache ".[all]"
COPY --from=web /web/dist ./apps/web/dist
COPY --chmod=755 start.sh /home/user/start.sh
RUN mkdir -p /home/user/data && chown -R user /home/user
USER user
EXPOSE 8000
CMD ["/home/user/start.sh"]
