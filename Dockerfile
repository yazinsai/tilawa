# tilawa.dev: the demo (/), /help, the server, and the immutable /v6/ (SDK 3.0+, Tilawa v6 Lite) assets.
#
#   docker build --build-arg TILAWA_ASSETS_V6_URL=<v6> -t tilawa-web .
#   docker run -p 5000:5000 -v tilawa-storage:/app/storage tilawa-web
#
# TILAWA_ASSETS_V6_URL is where web/frontend/scripts/prepare-assets.mjs --set v6 downloads the v6 models
# (tilawa-v6-lite-int8 and tilawa-v6-verifier-int8). Default: the immutable GitHub release models-v6
# ({id}/{version} template). Pass "none" to skip /v6/ at build time and mount ASSETS_V6_DIR at runtime.
# Every model and the reference are checked against the sha256 in packages/tilawa-core's registry; a mismatch fails the build.

# Stage 1: build
FROM node:22-slim AS builder

# 1. @tilawa/core first: the frontend depends on its built dist (file:../../packages/tilawa-core), so the repo layout
#    is mirrored under /app.
WORKDIR /app/packages/tilawa-core
COPY packages/tilawa-core/package.json packages/tilawa-core/package-lock.json ./
RUN npm ci
COPY packages/tilawa-core/ ./
RUN npm run build

# 2. The frontend (demo + /help) against it, then the server bundle.
WORKDIR /app/web/frontend
COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci
COPY web/frontend/ ./
# The server bundles the root README into /llms-full.txt.
COPY README.md /app/README.md
RUN npm run build && npm run build:server

# 3. The immutable /v6/ tree (v6 Lite stream + verifier, ref-v6-45, onnxruntime-web runtime, manifest.json).
#    After `vite build`, which empties dist/.
ARG TILAWA_ASSETS_V6_URL=https://github.com/yazinsai/tilawa/releases/download/models-v6/{id}-{version}.onnx
RUN if [ -z "$TILAWA_ASSETS_V6_URL" ]; then \
      echo "Set TILAWA_ASSETS_V6_URL (or =none to mount the assets at runtime)" >&2; exit 1; \
    elif [ "$TILAWA_ASSETS_V6_URL" = "none" ]; then \
      echo "v6 assets URL is none: no /v6 assets in the image"; \
    else \
      node scripts/prepare-assets.mjs --set v6 --models-url "$TILAWA_ASSETS_V6_URL" || exit 1; \
    fi

# 4. Production dependencies only, for the runtime stage.
RUN npm prune --omit=dev && rm -rf node_modules/.cache

# Stage 2: runtime
FROM node:22-slim
WORKDIR /app

COPY web/frontend/package.json ./
COPY --from=builder /app/web/frontend/node_modules ./node_modules

COPY --from=builder /app/web/frontend/dist ./dist
COPY --from=builder /app/web/frontend/dist-server ./dist-server

ENV ASSETS_V6_DIR=/app/dist/v6
RUN mkdir -p /app/storage/reports /app/storage/help

EXPOSE 5000
CMD ["node", "dist-server/index.mjs"]
