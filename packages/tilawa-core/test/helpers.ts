import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createTilawa } from "../src/node.js";
import type { NodeTilawaOptions } from "../src/node.js";
import { readWav } from "../src/runtime/node.js";

export const tinyDir = fileURLToPath(new URL("./fixtures/tiny", import.meta.url));
/** A tiny random multi-head (schema 2, `tilawa-atomic-v3`) model. */
export const tinyV2Dir = fileURLToPath(new URL("./fixtures/tiny-v2", import.meta.url));
export const wavPath = fileURLToPath(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url));
export const wav = () => readWav(wavPath);
export const asset = <T>(p: string): T => JSON.parse(readFileSync(new URL(`../assets/${p}`, import.meta.url), "utf8")) as T;

/** The public Node entry on the tiny fixture model; nothing is downloaded. */
export const tinyTilawa = (o: NodeTilawaOptions = {}) => createTilawa({ modelDir: tinyDir, ...o });
