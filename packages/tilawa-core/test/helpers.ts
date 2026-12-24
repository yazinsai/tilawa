import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createTilawa } from "../src/node.js";
import type { NodeTilawaOptions } from "../src/node.js";
import { readWav } from "../src/runtime/node.js";

/** Tiny deterministic Tilawa v6 (stream + verifier, `tilawa-hafs-v6-45`) fixture directory. */
export const tinyV6Dir = fileURLToPath(new URL("./fixtures/tiny-v6", import.meta.url));
export const wavPath = fileURLToPath(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url));
export const wav = () => readWav(wavPath);
export const asset = <T>(p: string): T => JSON.parse(readFileSync(new URL(`../assets/${p}`, import.meta.url), "utf8")) as T;

/** The public Node entry on the tiny v6 fixture model + verifier; nothing is downloaded. */
export const tinyTilawa = (o: NodeTilawaOptions = {}) => createTilawa({ modelDir: tinyV6Dir, ...o });
