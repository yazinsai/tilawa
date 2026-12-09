/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Where the SDK assets (models, reference, ORT runtime) are served. Default: same-origin `/v3/`. */
  readonly VITE_TILAWA_ASSET_BASE?: string;
}
