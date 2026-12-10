import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The browser uses relative /api URLs. In development Vite proxies them to the local API,
// so no localhost URL is ever baked into the deployed bundle.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
