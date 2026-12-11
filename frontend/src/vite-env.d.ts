/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "static" in the public build: read /data instead of the API. */
  readonly VITE_DATA_MODE?: string;
}
