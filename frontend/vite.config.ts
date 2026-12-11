import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Backend location for the dev proxy; override with OCW_API_TARGET if needed:
//   OCW_API_TARGET=http://localhost:8010 npm run dev
const target = process.env.OCW_API_TARGET ?? "http://localhost:8010";

// Absolute site origin for the link-preview image in index.html; empty keeps it relative.
process.env.VITE_SITE_URL ??= "";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": target,
      "/ws": { target: target.replace(/^http/, "ws"), ws: true },
    },
  },
});
