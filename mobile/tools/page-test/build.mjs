import { build } from 'esbuild';
const here = new URL('.', import.meta.url).pathname;
await build({
  entryPoints: [here + 'render.ts'], bundle: true, platform: 'node', format: 'esm', outfile: here + 'out/render.mjs', logLevel: 'warning',
  banner: { js: "import { createRequire } from 'module'; const require = createRequire(import.meta.url); const __dirname = import.meta.dirname; const __filename = import.meta.filename;" },
  alias: { '@shopify/react-native-skia': here + 'skia-node.ts', '@tilawa-web': here + '../../../web/frontend/src' },
});
