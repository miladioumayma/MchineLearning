import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = process.env.API_URL ?? "http://127.0.0.1:8000";
const routes = ["/health", "/metadata", "/importance", "/examples", "/predict", "/explain"];

// `npm run dev` proxies API calls to FastAPI. `npm run build` output is served by FastAPI at /app.
export default defineConfig(({ command }) => ({
  plugins: [react()],
  base: command === "build" ? "/app/" : "/",
  server: { proxy: Object.fromEntries(routes.map((route) => [route, api])) },
}));
