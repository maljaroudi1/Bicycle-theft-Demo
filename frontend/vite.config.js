import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // During `npm run dev`, send /api calls to the Flask server (python app.py)
    proxy: { "/api": "http://127.0.0.1:5001" },
  },
  build: {
    // Build straight into ../public so Flask/Vercel can serve it
    outDir: "../public",
    emptyOutDir: true,
  },
});
