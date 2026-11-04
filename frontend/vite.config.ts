import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Use absolute base on Vercel so deep links (e.g. /runs/...)
// load assets from /assets/... instead of /runs/.../assets/...
// Fall back to relative base for GitHub Pages and local static hosting.
const isVercel = process.env.VERCEL === "1";

export default defineConfig({
  plugins: [react()],
  base: isVercel ? "/" : "./",
  server: {
    watch: {
      // Generated run data: ~60k files that never change while the dev server runs.
      // Ignoring them only stops file watching; they are still served from public/.
      ignored: ["**/public/data/**", "**/public/run-assets/**"],
    },
  },
});
