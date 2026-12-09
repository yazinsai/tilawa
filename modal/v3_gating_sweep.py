"""Parallel CPU sweep of Memorization gating & Pronunciation Mode thresholds on cached Phase 4 dev evidence.

Fans out 1 Modal CPU container per (model, config) pair so all configs finish in ~5-6 minutes total.
Strictly dev partitions (`lab-practice` and `help-train`). Zero ONNX inference.

    modal run modal/v3_gating_sweep.py --engine-sha <sha>
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_eval as p5

import modal

app = modal.App("tilawa-v3-gating-sweep")

GATING_CONFIGS = {
    "baseline": {},
    "gap_240": {"shortOmissionMinGapMs": 240},
    "gap_off": {"shortOmissionMinGapMs": 1_000_000_000},
    "conf_soft": {"conf": {"clean": 0.78, "noisy": 0.35}, "confMin": {"clean": 0.5, "noisy": 0.1}},
    "margin_75": {"marginGain": 0.75},
    "alpha_ww_65": {"alpha": {"wrong_word": 0.65}},
    "combo_1": {"shortOmissionMinGapMs": 240, "nonSpeechSuppressAbove": 0.8, "alpha": {"wrong_word": 0.65}},
    "combo_2": {"shortOmissionMinGapMs": 1_000_000_000, "nonSpeechSuppressAbove": 0.8, "marginGain": 0.75, "alpha": {"wrong_word": 0.65}},
}

ONE_CONFIG_SCRIPT = r"""
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { createChecker, createTracker, loadReferenceIndex } from "./packages/core/dist/index.js";
import { scoreSessionEvents } from "./packages/core/dist/bench/sessions.js";
import { normalizeSessionForReference } from "./packages/core/dist/bench/lab.js";

const [, , refPath, phrasesPath, labManifestPath, helpEvDir, helpRoot, modeArg, cfgJson] = process.argv;
const index = loadReferenceIndex(JSON.parse(readFileSync(refPath, "utf8")));
const phrases = JSON.parse(readFileSync(phrasesPath, "utf8"));

function passageOf(ayahs) {
  if (!ayahs?.length) return undefined;
  const [surah, fromAyah] = ayahs[0].split(":").map(Number);
  const toAyah = Number(ayahs[ayahs.length - 1].split(":")[1]);
  const words = (ayah) => index.words.filter((w) => w.surah === surah && w.ayah === ayah && w.end > w.start);
  const first = words(fromAyah)[0];
  const last = words(toAyah).at(-1);
  if (!first || !last) return undefined;
  const ref = (w) => ({ surah: w.surah, ayah: w.ayah, word: w.word });
  return { from: ref(first), to: ref(last) };
}

function replayCells(cells, opts = {}) {
  const tracker = createTracker(index, {
    mode: opts.passage ? "memorization" : "free",
    phrases,
    passage: opts.passage,
    acquireMs: index.boundary ? 2000 : undefined,
  });
  const checker = createChecker(index, {
    phrases,
    passage: opts.passage,
    mode: opts.mode,
    pronunciation: opts.pronunciation,
    v2: { gating: opts.gating },
  });
  const out = [];
  for (const c of cells) {
    const p = tracker.push({ inventory: c.inventory, frameMs: c.frameMs, phonemes: c.phonemes, decodedTo: c.decodedTo });
    out.push(...p, ...checker.push(c, p));
  }
  const end = tracker.end();
  out.push(...end, ...checker.end(end));
  return out;
}

const MEMO_CLASSES = new Set(["wrong_word", "omitted_word", "added_word", "skipped_passage"]);
const keyOf = (r) => `${r.surah}:${r.ayah}:${r.word}`;
const sigOf = (e) => `${e.errorClass}/${keyOf(e.location)}`;

const helpLabels = readFileSync(join(helpRoot, "labels.jsonl"), "utf8")
  .trim().split("\n").map((l) => JSON.parse(l))
  .filter((l) => l.split === "train" && l.scored);
const helpClips = [];
for (const l of helpLabels) {
  try {
    const ev = JSON.parse(readFileSync(join(helpEvDir, `${l.id}.evidence.json`), "utf8"));
    helpClips.push({ label: l, ev });
  } catch {}
}

if (modeArg === "pronun") {
  const cleanHelp = helpClips.filter((c) => c.label.kind === "none");
  const PRONUN_CONFIGS = {
    default: {},
    moderate: { minConf: 0.75, slipNeed: 5.5, maddShort: 0.55, maddLong: 1.85, gemProbBelow: 0.25, gemRatioBelow: 0.85, articulatoryBelow: 0.20 },
    strict:   { minConf: 0.82, slipNeed: 7.0, maddShort: 0.45, maddLong: 2.10, gemProbBelow: 0.20, gemRatioBelow: 0.75, articulatoryBelow: 0.15 },
    very_strict: { minConf: 0.85, slipNeed: 8.5, maddShort: 0.40, maddLong: 2.25, gemProbBelow: 0.15, gemRatioBelow: 0.70, articulatoryBelow: 0.10 },
  };
  const out = {};
  for (const [name, pcfg] of Object.entries(PRONUN_CONFIGS)) {
    const byClass = {};
    let totalConf = 0, totalUnc = 0, totalS = 0;
    for (const { label, ev } of cleanHelp) {
      const passage = passageOf(label.ayahs);
      const events = replayCells(ev.cells || [], { passage, mode: "pronunciation", pronunciation: pcfg });
      totalS += (ev.nFrames * ev.frameMs) / 1000;
      for (const e of events) {
        if (e.type !== "checker" || MEMO_CLASSES.has(e.errorClass)) continue;
        if (e.state === "confirmed") {
          totalConf++;
          byClass[e.errorClass] = (byClass[e.errorClass] || 0) + 1;
        } else if (e.state === "uncertain") {
          totalUnc++;
        }
      }
    }
    out[name] = {
      cleanClips: cleanHelp.length,
      cleanMin: +(totalS / 60).toFixed(2),
      confirmedFW: totalConf,
      fwPer5m: +(totalConf * 300 / Math.max(1, totalS)).toFixed(2),
      uncertain: totalUnc,
      byClass,
    };
  }
  console.log(JSON.stringify(out));
  process.exit(0);
}

const gating = JSON.parse(cfgJson);

// 1. help-train
let declTp = 0, declFp = 0, declFn = 0, declCleanW = 0;
let freeTp = 0, freeFp = 0, freeFn = 0, freeCleanW = 0;
for (const { label, ev } of helpClips) {
  const cells = ev.cells || [];
  const expected = label.events.filter((e) => MEMO_CLASSES.has(e.errorClass));
  const wanted = expected.filter((e) => e.state === "confirmed");
  const pending = new Set(expected.filter((e) => e.state === "suspected").map(sigOf));
  const isClean = label.kind === "none";
  const passage = passageOf(label.ayahs);
  for (const arm of ["free", "declared"]) {
    const events = replayCells(cells, { passage: arm === "declared" ? passage : undefined, gating });
    const latest = new Map();
    for (const e of events) if (e.type === "checker") latest.set(e.id, e);
    const confirmed = [...latest.values()].filter((e) => e.state === "confirmed");
    const used = new Set();
    let misses = 0;
    for (const w of wanted) {
      const i = confirmed.findIndex((p, j) => !used.has(j) && sigOf(p) === sigOf(w));
      if (i < 0) misses++;
      else used.add(i);
    }
    const fp = confirmed.filter((p, j) => !used.has(j) && !pending.has(sigOf(p))).length;
    if (arm === "declared") {
      declTp += used.size; declFp += fp; declFn += misses;
      if (isClean) declCleanW += confirmed.length;
    } else {
      freeTp += used.size; freeFp += fp; freeFn += misses;
      if (isClean) freeCleanW += confirmed.length;
    }
  }
}

// 2. lab-practice (phone + studio)
const labManifest = JSON.parse(readFileSync(labManifestPath, "utf8"));
const labBase = dirname(labManifestPath);
const labOut = {};
for (const variant of ["phone", "studio"]) {
  let mistakes = 0, missed = 0, fw = 0, seconds = 0;
  const byMiss = {};
  for (const entry of labManifest.sessions) {
    if (entry.split !== "practice") continue;
    const rawS = typeof entry.session === "string"
      ? JSON.parse(readFileSync(resolve(labBase, entry.session), "utf8"))
      : entry.session;
    const session = normalizeSessionForReference(rawS, index);
    const listenerKey = Object.keys(entry.evidence)[0];
    const rel = entry.evidence[listenerKey][variant];
    if (!rel) continue;
    const ev = JSON.parse(readFileSync(resolve(labBase, rel), "utf8"));
    const events = replayCells(ev.cells, { gating });
    const sc = scoreSessionEvents(session, events, index, session.context);
    mistakes += sc.mistakes;
    missed += sc.missed;
    fw += sc.falseWarnings;
    seconds += session.durationS;
    for (const [k, v] of Object.entries(sc.byClass || {})) {
      byMiss[k] = (byMiss[k] || 0) + (v.missed || 0);
    }
  }
  labOut[variant] = {
    caught: mistakes - missed,
    mistakes,
    missed,
    fw,
    per5m: +((missed + fw) * 300 / Math.max(1, seconds)).toFixed(3),
    byMiss,
  };
}

console.log(JSON.stringify({
  lab: labOut,
  help: {
    decl: { tp: declTp, fp: declFp, fn: declFn, p: +(declTp / Math.max(1, declTp + declFp)).toFixed(4), r: +(declTp / Math.max(1, declTp + declFn)).toFixed(4), cleanW: declCleanW },
    free: { tp: freeTp, fp: freeFp, fn: freeFn, p: +(freeTp / Math.max(1, freeTp + freeFp)).toFixed(4), r: +(freeTp / Math.max(1, freeTp + freeFn)).toFixed(4), cleanW: freeCleanW },
  },
}));
"""

image = p5.image.add_local_file(Path(p5.__file__), "/root/v2_phase5_eval.py")


@app.function(
    image=image,
    volumes=p5.mounts,
    cpu=4,
    memory=8192,
    timeout=1800,
)
def run_job(src: bytes, label: str, base_dir: str, mode: str, cfg_name: str, cfg: dict) -> tuple[str, str, dict]:
    p5.private.reload()
    with tempfile.TemporaryDirectory() as tmp:
        engine = p5._engine(src, Path(tmp))
        script = engine / "_v3_gating_sweep.mjs"
        script.write_text(ONE_CONFIG_SCRIPT, encoding="utf-8")
        lab_manifest = f"/private/phase4-dev/{base_dir}/lab/manifest.json"
        help_dir = f"/private/phase4-dev/{base_dir}/help"
        r = subprocess.run(
            [
                "node",
                str(script),
                str(engine / "packages/core/assets/ref-v3.json"),
                str(engine / "packages/core/assets/phrases-v1.json"),
                lab_manifest,
                help_dir,
                "/help",
                mode,
                json.dumps(cfg),
            ],
            cwd=engine,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return label, cfg_name, {"error": (r.stdout + r.stderr)[-2500:]}
        return label, cfg_name, json.loads(r.stdout)


@app.local_entrypoint()
def main(engine_sha: str, targets: str = "full-s2=v3-full-s2-p4-dev-1/full-c16,lite-s2=v3-lite-s2-p4-dev-1/lite-c16", pronun_only: bool = False):
    src = p5.engine_archive(engine_sha)
    pairs = [tuple(x.split("=", 1)) for x in targets.split(",") if "=" in x]
    jobs = []
    for lbl, bd in pairs:
        jobs.append((src, lbl, bd, "pronun", "pronun", {}))
        if not pronun_only:
            for cname, cfg in GATING_CONFIGS.items():
                jobs.append((src, lbl, bd, "gating", cname, cfg))
    outs: dict[str, dict] = {}
    for lbl, cname, res in run_job.starmap(jobs):
        outs.setdefault(lbl, {})[cname] = res
    print(json.dumps(outs, indent=2))
