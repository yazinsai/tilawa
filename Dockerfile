# tilawa.dev: the demo (/), /help, the server, and the immutable /v3/ (SDK 2.2+, the demo's), /v2/ (SDK 2.0-2.1)
# and /v1/ (SDK 1.0) assets.
#
#   docker build --build-arg TILAWA_ASSETS_URL=<v1> --build-arg TILAWA_ASSETS_V2_URL=<v2> --build-arg TILAWA_ASSETS_V3_URL=<v3> -t tilawa-web .
#   docker run -p 5000:5000 -v tilawa-storage:/app/storage tilawa-web
#
# TILAWA_ASSETS_V3_URL is where web/frontend/scripts/prepare-assets.mjs --set v3 downloads the v3 models. Default: the
# immutable GitHub release models-v3 ({id}/{version} per tier: tilawa-v3-full-c16-l256-int8 1,
# tilawa-v3-lite-c16-l256-int8 1). It takes the same forms as TILAWA_ASSETS_URL below, and "none" skips /v3/
# (mount it and set ASSETS_V3_DIR).
#
# The v2 models were retired on 20 December 2026, so /v2/ is empty by default.
# TILAWA_ASSETS_V2_URL is where web/frontend/scripts/prepare-assets.mjs --set v2 downloads the v2 models (and v2's
# immutable ref-v3.json). Default: the immutable GitHub release models-v2 ({id}/{version} per tier:
# tilawa-v2-full-c16-l128-int8 1, tilawa-v2-lite-c16-l128-int8 1). "none" skips /v2/ (mount it and set ASSETS_V2_DIR).
#
# TILAWA_ASSETS_URL is where web/frontend/scripts/prepare-assets.mjs --set v1 downloads the 1.0 models:
#   - Default: the immutable GitHub release models-v1, i.e.
#       https://github.com/yazinsai/tilawa/releases/download/models-v1/{id}-{version}.onnx
#     ({id}/{version} are filled in per registry tier: spliced-clean 1-int8, spliced-clean-lite 1-int8).
#   - Or any mirror of the /v1/ layout, e.g. the live https://tilawa.dev/v1/ or a local
#       (cd web/frontend && npm run build && npm run assets:v1 -- --models-dir <exports>
#        && python3 -m http.server 8000 -d dist/v1)
#     with --build-arg TILAWA_ASSETS_URL=http://host.docker.internal:8000/
#   - Or "none": the image then has no models. Mount a prepared tree and point ASSETS_V1_DIR at it, e.g.
#       docker run -v $PWD/web/frontend/dist/v1:/srv/v1:ro -e ASSETS_V1_DIR=/srv/v1 ...
# Every model is checked against the sha256 in packages/tilawa-core's registry; a mismatch fails the build.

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

# 3. The immutable /v1/, /v2/ and /v3/ trees (models, reference, onnxruntime-web runtime for the locked version,
#    manifest.json). After `vite build`, which empties dist/.
ARG TILAWA_ASSETS_URL=https://github.com/yazinsai/tilawa/releases/download/models-v1/{id}-{version}.onnx
ARG TILAWA_ASSETS_V2_URL=none
ARG TILAWA_ASSETS_V3_URL=https://github.com/yazinsai/tilawa/releases/download/models-v3/{id}-{version}.onnx
RUN for pair in "v1 $TILAWA_ASSETS_URL" "v2 $TILAWA_ASSETS_V2_URL" "v3 $TILAWA_ASSETS_V3_URL"; do \
      set -- $pair; \
      if [ -z "$2" ]; then \
        echo "Set the $1 assets URL build arg (or =none to mount the assets at runtime)" >&2; exit 1; \
      elif [ "$2" = "none" ]; then \
        echo "$1 assets URL is none: no /$1 assets in the image"; \
      else \
        node scripts/prepare-assets.mjs --set "$1" --models-url "$2" || exit 1; \
      fi; \
    done

# 4. Production dependencies only, for the runtime stage.
RUN npm prune --omit=dev && rm -rf node_modules/.cache

# The 0.x demo's model files (zipformer_*.onnx, zipformer_quran.json) used to be curled into dist/ here. The V1
# demo doesn't use them, so they're gone. Old @tilawa/core 0.x installs download them from GitHub releases
# directly, and those releases stay up.

# Stage 2: runtime
FROM node:22-slim
WORKDIR /app

# The server bundle's only runtime dependencies (hono, @hono/node-server); everything else is bundled. They are
# pruned in the builder: `npm ci` here would fail on the lockfile's file:../../packages/tilawa-core link (a dev dependency).
COPY web/frontend/package.json ./
COPY --from=builder /app/web/frontend/node_modules ./node_modules

COPY --from=builder /app/web/frontend/dist ./dist
COPY --from=builder /app/web/frontend/dist-server ./dist-server

# Static, immutable assets live under /app/dist (dist/v1, dist/v2 and dist/v3 are served only by /v1, /v2 and /v3). User
# data (reports, /help submissions) lives under /app/storage, which is never served statically: mount a volume there.
ENV ASSETS_V1_DIR=/app/dist/v1
ENV ASSETS_V2_DIR=/app/dist/v2
ENV ASSETS_V3_DIR=/app/dist/v3
RUN mkdir -p /app/storage/reports /app/storage/help

EXPOSE 5000
CMD ["node", "dist-server/index.mjs"]
