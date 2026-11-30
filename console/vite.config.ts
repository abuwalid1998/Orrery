import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The production build is embedded in the Python package so `pip install orrery` ships the console.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/orrery/console_dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: {
    port: 5173,
    proxy: { "/api": "http://localhost:8600", "/inference": "http://localhost:8600" },
  },
});
