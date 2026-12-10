import { defineConfig } from "vitest/config";

export default defineConfig({
  // The server imports markdown as text, as esbuild's `--loader:.md=text` does in build:server.
  plugins: [{ name: "md-text", transform: (code, id) => (id.endsWith(".md") ? `export default ${JSON.stringify(code)};` : undefined) }],
  test: {
    include: ["test/**/*.test.ts"],
    exclude: ["node_modules/**", "dist/**", "e2e/**"],
    testTimeout: 120_000,
    hookTimeout: 120_000,
    fileParallelism: false,
  },
});
