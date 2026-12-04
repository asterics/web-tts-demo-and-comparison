// Optional: the app is plain ES modules and needs no build step.
// If you prefer Vite for dev/preview, these headers enable multi-threaded WASM.
import { defineConfig } from "vite";

const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: "es" },
});
