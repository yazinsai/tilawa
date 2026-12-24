"""Real Headless Chromium (Playwright) WASM Streaming Parity & 5-Minute Latency Benchmark on Modal CPU."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

import modal

ROOT = Path(__file__).resolve().parent.parent
PNPM = "pnpm@10.18.0"
FILTER = "--filter @tilawa/core... --filter @tilawa/sdk..."
MANIFESTS = [
    "package.json",
    "pnpm-lock.yaml",
    "pnpm-workspace.yaml",
    "packages/core/package.json",
    "packages/sdk/package.json",
    "packages/sample/package.json",
    "packages/probe/package.json",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "git")
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
        "apt-get install -y nodejs",
        f"corepack enable && corepack prepare {PNPM} --activate",
    )
)
for m in MANIFESTS:
    if (ROOT / m).is_file():
        image = image.add_local_file(ROOT / m, f"/app/{m}", copy=True)
image = image.run_commands(
    f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}",
    "mkdir -p /opt/pw && cd /opt/pw && npm init -y && npm install playwright esbuild && npx playwright install chromium --with-deps",
)

app = modal.App("tilawa-v6-chromium-wasm", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path, variant: int) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "tools/v6_chromium_wasm_browser.mjs", "tools/v6_chromium_wasm_probe.mjs"):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "assets/ref-" in rel and not rel.endswith(keep_ref):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


@app.function(
    cpu=4,
    memory=8192,
    volumes={"/lab": lab_vol.read_only(), "/student": student_vol.read_only()},
    timeout=1800,
)
def run_chromium_probe(src_tar: bytes, stream_dir: str, verifier: str, gate: str, variant: int, n_clips: int) -> dict:
    t0 = time.time()
    work = Path("/app")
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall(work, filter="data")
    subprocess.run(["pnpm", "--filter", "@tilawa/core", "build"], cwd=work, check=True)
    subprocess.run(["pnpm", "--filter", "@tilawa/sdk", "build"], cwd=work, check=True)

    lab_root = Path("/lab/data/lab-v1.5")
    manifest = json.loads((lab_root / "manifest-v1.json").read_text(encoding="utf-8"))
    selected = []
    for entry in manifest.get("sessions", []):
        if len(selected) >= n_clips:
            break
        if entry.get("split") != "practice":
            continue
        rel_phone = (entry.get("audio") or {}).get("phone")
        if not rel_phone:
            continue
        wav = lab_root / rel_phone
        if not wav.is_file():
            continue
        sess = entry.get("session")
        if isinstance(sess, str):
            sess = json.loads((lab_root / sess).read_text(encoding="utf-8"))
        events = (sess or {}).get("events") or []
        if not any(ev.get("errorClass") in ("wrong_word", "omitted_word", "added_word") for ev in events):
            continue
        ctx = (sess or {}).get("context") or {}
        selected.append({"id": entry["id"], "wavPath": str(wav), "passage": ctx.get("passage")})

    clips_json = Path("/tmp/chromium-clips.json")
    clips_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    out_path = Path("/tmp/chromium-wasm.json")

    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "NODE_PATH": "/opt/pw/node_modules", "HOME": "/root"}
    cmd = [
        "node",
        str(work / "tools/v6_chromium_wasm_probe.mjs"),
        "--stream-dir",
        stream_dir,
        "--verifier",
        verifier,
        "--ref",
        str(work / f"packages/core/assets/ref-v6-{variant}.json"),
        "--phrases",
        str(work / "packages/core/assets/phrases-v1.json"),
        "--clips",
        str(clips_json),
        "--out",
        str(out_path),
    ]
    if gate:
        cmd += ["--gate", gate]
    subprocess.run(cmd, cwd=work, env=env, check=True)
    res = json.loads(out_path.read_text(encoding="utf-8"))
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


@app.local_entrypoint()
def main(
    stream_dir: str,
    verifier: str,
    gate: str = "",
    variant: int = 45,
    n_clips: int = 3,
    out_tag: str = "m2-lite",
):
    src_tar = _pack_repo(ROOT, variant)
    res = run_chromium_probe.remote(src_tar, stream_dir, verifier, gate, variant, n_clips)
    scratch = ROOT.parent.parent / ".scratch/v6"
    scratch.mkdir(parents=True, exist_ok=True)
    out = scratch / f"chromium-wasm-{out_tag}.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out}")
    print(json.dumps(res, indent=2))
