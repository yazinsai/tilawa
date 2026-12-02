#!/usr/bin/env python3
"""Private Phase 0.2 ingestion; never write reports, identities or manifests to git.

Use a Python with the Modal SDK installed, authenticated to profile amal-invest:
  python tools/v2_private_eval_ingest.py pull --help-dir <ignored scratch>/help-v2/server
  python tools/v2_private_eval_ingest.py ingest --help-dir <ignored scratch>/help-v2/server \
      --juz-dir <private recordings> --output-dir <ignored scratch>/v2-phase0

Only header probing, validation, source hashes and uploads run locally. Conversion,
full audio decoding and split optimization run on Modal CPU. Sources remain private
on the volume. Existing frozen splits cannot be replaced by a changed snapshot.
The split isolates recorded identities, not unobserved physical speakers/devices.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import wave

SCHEMA = "tilawa.v2.eval-manifest/1"
VOLUME = "tilawa-private-eval"
KINDS = ("warning", "false_warning", "missed_mistake", "wrong_position", "stumble", "unflagged_sample", "other")
CLAIMS = {"no": "user_denied", "yes": "confirmed", "unsure": "unsure", "skipped": "skipped"}
IDENTITY_FIELDS = {
    "contributor": "contributor", "contributorId": "contributor",
    "speaker": "contributor", "speakerId": "contributor",
    "sessionId": "session", "ip": "ip", "ipHash": "ip", "ip_hash": "ip",
    "deviceId": "device", "device_id": "device", "deviceHash": "device",
}
METRICS = ("sessions", "reports", "durationS", "contributors", *KINDS, *CLAIMS.values())


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identities(*objects):
    """Hash explicit identity values across report/index/receipt metadata.

    User agents, device model names and app IDs are not unique device identities.
    Same-content audio is also linked, so duplicate uploads cannot cross splits.
    """
    found = set()

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in IDENTITY_FIELDS and isinstance(item, str) and item.strip():
                    found.add(f"{IDENTITY_FIELDS[key]}:" + hashlib.sha256(item.strip().encode()).hexdigest())
                elif isinstance(item, (dict, list)):
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for obj in objects:
        visit(obj)
    return sorted(found)


def incident_counts(report):
    counts = Counter({k: 0 for k in (*KINDS, *CLAIMS.values())})
    for incident in report["incidents"]:
        counts[incident["kind"]] += 1
        if incident["kind"] == "warning":
            answer = incident.get("claim", {}).get("answer")
            if answer in CLAIMS:
                counts[CLAIMS[answer]] += 1
    return dict(counts)


def connected_groups(rows):
    """Transitive closure across ALL identities, including session and audio hash."""
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, row in enumerate(rows):
        if not any(t.split(":", 1)[0] in {"contributor", "ip", "device"} for t in row["identities"]):
            raise ValueError("A report lacks a stable contributor/IP/device identity; cannot split safely")
        for token in row["identities"]:
            if token in owners:
                parents[find(i)] = find(owners[token])
            owners[token] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return sorted((sorted(g, key=lambda r: r["id"]) for g in groups.values()), key=lambda g: g[0]["id"])


def statistics(rows):
    counts = Counter({k: 0 for k in (*KINDS, *CLAIMS.values())})
    for row in rows:
        counts.update(row["incidentCounts"])
    return {
        "sessions": len({r["sessionId"] for r in rows}), "reports": len(rows),
        "durationS": round(sum(r["durationS"] for r in rows), 6),
        "minutes": round(sum(r["durationS"] for r in rows) / 60, 6),
        "contributors": len({t for r in rows for t in r["identities"] if t.startswith("contributor:")}),
        "incidentCounts": dict(counts),
        "trainingConsentedReports": sum(r["trainingConsented"] for r in rows),
    }


def stratified_split(rows, seed=20261124, attempts=128):
    """Deterministic grouped 50/50 split, with exact nearest-feasible session count.

    Subset-sum fixes the closest achievable session balance without breaking an
    identity component. Seeded starts and equal-session-count group exchanges
    minimize normalized squared imbalance in minutes, contributors and incidents.
    This is a reproducible heuristic for secondary metrics, not an optimality claim.
    """
    if attempts < 1:
        raise ValueError("Split attempts must be positive")
    rows = sorted(rows, key=lambda r: r["id"])
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty rows with unique report IDs")
    groups = connected_groups(rows)
    if len(groups) < 2:
        raise ValueError("All sessions belong to one identity component; no disjoint split exists")
    vectors = []
    for group in groups:
        stat = statistics(group)
        vectors.append([stat.get(k, stat["incidentCounts"].get(k, 0)) for k in METRICS])
    totals = [sum(v[i] for v in vectors) for i in range(len(METRICS))]
    reachable = {0}
    for v in vectors:
        reachable |= {n + v[0] for n in reachable}
    target = min((n for n in reachable if 0 < n < totals[0]), key=lambda n: (abs(2 * n - totals[0]), n))

    def score(sums):
        return sum(((2 * sums[i] - total) / total) ** 2 for i, total in enumerate(totals) if total and i != 0)

    rng = random.Random(seed)
    best = None
    for _ in range(attempts):
        order = list(range(len(groups)))
        rng.shuffle(order)
        choices = {0: ()}
        for i in order:
            for n, chosen in list(choices.items()):
                new = n + vectors[i][0]
                if new <= target and new not in choices:
                    choices[new] = (*chosen, i)
        selected = set(choices[target])
        sums = [sum(vectors[j][i] for j in selected) for i in range(len(METRICS))]
        current = score(sums)
        # Equal-weight exchanges preserve the optimal primary session balance.
        while True:
            improvement = None
            for left in sorted(selected):
                for right in range(len(groups)):
                    if right in selected or vectors[left][0] != vectors[right][0]:
                        continue
                    new_sums = [a - b + c for a, b, c in zip(sums, vectors[left], vectors[right])]
                    candidate = score(new_sums)
                    if candidate < current - 1e-12 and (improvement is None or candidate < improvement[0]):
                        improvement = (candidate, left, right, new_sums)
            if improvement is None:
                break
            current, left, right, sums = improvement
            selected.remove(left)
            selected.add(right)
        dev = sorted(r["id"] for i in selected for r in groups[i])
        key = (current, tuple(dev))
        if best is None or key < best[0]:
            best = (key, dev)
    dev_ids = set(best[1])
    dev = [r for r in rows if r["id"] in dev_ids]
    evaluation = [r for r in rows if r["id"] not in dev_ids]
    if {t for r in dev for t in r["identities"]} & {t for r in evaluation for t in r["identities"]}:
        raise ValueError("Identity leakage detected between development and evaluation")
    coverage = {kind: sum(any(t.startswith(kind + ":") for t in r["identities"]) for r in rows)
                for kind in ("contributor", "session", "ip", "device")}
    return {
        "schema": "tilawa.v2.help-split/1", "seed": seed, "algorithm": "identity-components-subset-sum-exchange/1",
        "attempts": attempts, "frozen": True, "identityComponents": len(groups),
        "idKind": "reportId", "assignmentUnit": "identity-component",
        "identityCoverageReports": coverage,
        "isolation": "Disjoint recorded identities and audio hashes; unobserved physical speakers/IPs/devices are unverified.",
        "field-dev-v2": [r["id"] for r in dev], "field-eval-v2": [r["id"] for r in evaluation],
        "sessionIds": {"field-dev-v2": sorted({r["sessionId"] for r in dev}),
                       "field-eval-v2": sorted({r["sessionId"] for r in evaluation})},
        "stats": {"field-dev-v2": statistics(dev), "field-eval-v2": statistics(evaluation)},
        "trainingEligibleSessionIds": [r["id"] for r in dev if r["trainingConsented"]],
    }


def private_directory(path):
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if result.returncode == 0:
        root = Path(result.stdout.strip())
        relative = str(path.relative_to(root) / "privacy-check.json")
        if subprocess.run(["git", "-C", str(root), "check-ignore", "-q", relative]).returncode:
            raise ValueError("Private output directory must be gitignored before ingestion")
    return path


def pull(help_dir, remote):
    # Never copy soft-deleted recordings. Index tombstones filter stale local files.
    help_dir = private_directory(help_dir)
    subprocess.run(["rsync", "-a", "--exclude=deleted/", "--exclude=tmp/", "-e",
                    "ssh -o BatchMode=yes -o ConnectTimeout=15", remote.rstrip("/") + "/", str(help_dir) + "/"], check=True)


def probe(path):
    result = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                      "-of", "json", str(path)], text=True)
    return float(json.loads(result)["format"]["duration"])


def prepare(help_dir, juz_dir):
    from report_validate import validate

    help_dir = Path(help_dir).resolve()
    events = [json.loads(line) for line in (help_dir / "index.jsonl").read_text().splitlines() if line.strip()]
    status = {r["reportId"]: r["event"] for r in events}
    index_rows = defaultdict(list)
    for row in events:
        index_rows[row["reportId"]].append(row)
    sessions, uploads, hashes = [], [], []
    # Fail rather than silently omitting a live report absent from a partial pull.
    for report_id in sorted(k for k, v in status.items() if v == "received"):
        if not re.fullmatch(r"[0-9a-f-]{36}", report_id):
            raise ValueError("Unsafe report ID in index")
        folder = help_dir / "reports" / report_id
        raw = (folder / "report.json").read_bytes()
        wav = (folder / "audio.wav").read_bytes()
        problems = validate(raw, wav)
        if problems:
            raise ValueError(f"Invalid private report: {problems}")
        report = json.loads(raw)
        if report["reportId"] != report_id:
            raise ValueError("Report directory/ID mismatch")
        receipt_path = folder / "receipt.json"
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        json_hash = hashlib.sha256(raw).hexdigest()
        audio_hash = hashlib.sha256(wav).hexdigest()
        if receipt and (receipt.get("jsonSha256") != json_hash or receipt.get("audioSha256") != audio_hash):
            raise ValueError("Receipt integrity check failed")
        session = report["session"]
        tokens = identities(report, receipt, index_rows[report_id])
        tokens.append("audio:" + audio_hash)
        sessions.append({
            "id": report_id, "sessionId": report["sessionId"],
            "contributor": report.get("contributor") or next((t for t in tokens if t.startswith(("ip:", "device:"))), ""),
            "audio": f"reports/{report_id}/audio.wav", "report": f"reports/{report_id}/report.json",
            "durationS": report["audio"]["durationMs"] / 1000, "sha256": audio_hash, "jsonSha256": json_hash,
            "mode": session["mode"], "passage": session["passage"], "policy": session["policy"],
            "sdkVersion": report["engine"]["sdkVersion"], "modelId": report["engine"]["modelId"],
            "incidentCounts": incident_counts(report), "identities": tokens,
            "trainingConsented": report["consent"]["training"], "consent": report["consent"],
        })
        for name in ("report.json", "audio.wav"):
            uploads.append((str(folder / name), f"/help-v2/reports/{report_id}/{name}"))
        hashes.append([report_id, json_hash, audio_hash])
    if not sessions:
        raise ValueError("No live valid reports in the private snapshot")
    recordings = []
    for source in sorted(Path(juz_dir).resolve().rglob("*.m4a")):
        match = re.fullmatch(r"juzu-(\d+)([ab]?)", source.stem.lower())
        if not match:
            raise ValueError("Unrecognized private Juz filename")
        juz, part = int(match[1]), match[2] or None
        rid = f"juzu-{juz}{part or ''}"
        recordings.append({"id": rid, "juz": juz, "part": part, "sourceFile": source.name,
                           "sourcePath": f"sources/juz-1-13/{rid}.m4a", "sourceDurationS": probe(source),
                           "sourceSha256": digest(source)})
        uploads.append((str(source), f"/sources/juz-1-13/{rid}.m4a"))
    if len(recordings) != 14 or len({r["id"] for r in recordings}) != 14:
        raise ValueError("Expected exactly 14 unique Juz 1–13 recordings")
    if {r["juz"] for r in recordings} != set(range(1, 14)):
        raise ValueError("Juz coverage must be 1–13 (source 6a is not assumed to cover a missing 6b)")
    recordings.sort(key=lambda r: (r["juz"], r["part"] or ""))
    payload = {"sessions": sessions, "recordings": recordings,
               "sourceFingerprint": hashlib.sha256(encoded(hashes)).hexdigest(),
               "sourceIndexSha256": digest(help_dir / "index.jsonl"),
               "sourceEvents": dict(Counter(r["event"] for r in events))}
    uploads.append((str(help_dir / "index.jsonl"), "/help-v2/index.jsonl"))
    return payload, uploads


def write_frozen(path, value):
    """Idempotent immutable artifacts: a re-run cannot quietly move the holdout."""
    path = Path(path)
    data = encoded(value)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Frozen artifact differs; use a new explicitly versioned snapshot")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def ingest_volume(payload, seed, attempts):
    """Runs inside Modal; completely decode source and converted audio before freezing."""
    import modal

    root = Path("/private-eval")
    volume = modal.Volume.from_name(VOLUME)
    split = stratified_split(payload["sessions"], seed, attempts)
    split.update({k: payload[k] for k in ("sourceFingerprint", "sourceIndexSha256", "sourceEvents")})
    write_frozen(root / "splits/help-v2-split.json", split)
    dev = set(split["field-dev-v2"])
    sessions = []
    for row in payload["sessions"]:
        session = {k: v for k, v in row.items() if k != "identities"}
        session["split"] = "field-dev-v2" if row["id"] in dev else "field-eval-v2"
        session["trainingEligible"] = row["id"] in split["trainingEligibleSessionIds"]
        sessions.append(session)
        for key, sha in (("audio", row["sha256"]), ("report", row["jsonSha256"])):
            if digest(root / "help-v2" / row[key]) != sha:
                raise ValueError("Uploaded help artifact hash mismatch")
    help_manifest = {"schema": SCHEMA, "suite": "help-v2", "sessions": sessions,
                     "sourceFingerprint": payload["sourceFingerprint"]}
    write_frozen(root / "help-v2/manifest.json", help_manifest)
    recordings = []
    for row in payload["recordings"]:
        src = root / row["sourcePath"]
        if digest(src) != row["sourceSha256"]:
            raise ValueError("Uploaded Juz source hash mismatch")
        dst = root / "juz-1-13" / f"{row['id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            tmp = dst.with_suffix(".partial.wav")
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(src),
                            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-threads", "1", "-y", str(tmp)], check=True)
            tmp.rename(dst)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(dst), "-f", "null", "-"], check=True)
        with wave.open(str(dst), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Converted WAV format mismatch")
            duration = wav.getnframes() / 16000
        if abs(duration - row["sourceDurationS"]) > 0.15:
            raise ValueError("Converted/source audio duration mismatch")
        recordings.append({**row, "audio": dst.name, "durationS": duration, "sha256": digest(dst),
                           "sampleRate": 16000, "channels": 1, "mode": "free"})
    juz_manifest = {"schema": SCHEMA, "suite": "juz-1-13", "recordings": recordings}
    write_frozen(root / "juz-1-13/manifest.json", juz_manifest)
    files = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)}
             for p in sorted(root.rglob("*")) if p.is_file() and p.name != "inventory.json"]
    summary = {"juz": {"files": len(recordings), "durationS": sum(r["durationS"] for r in recordings)},
               "help": statistics(payload["sessions"]), "split": split["stats"],
               "files": len(files) + 1, "sourceFingerprint": payload["sourceFingerprint"]}
    inventory = {"schema": "tilawa.v2.private-inventory/1", "summary": summary, "files": files}
    write_frozen(root / "inventory.json", inventory)
    volume.commit()
    return {"split": split, "help": help_manifest, "juz": juz_manifest, "inventory": inventory}


def run_remote(payload, seed, attempts):
    # Import in the container; local source paths are never evaluated there.
    from v2_private_eval_ingest import ingest_volume
    return ingest_volume(payload, seed, attempts)


def ingest(args):
    import modal

    profile = subprocess.check_output(["modal", "profile", "current"], text=True).strip()
    if profile != "amal-invest":
        raise ValueError("Select Modal profile amal-invest before private ingestion")
    output = private_directory(args.output_dir)
    payload, uploads = prepare(args.help_dir, args.juz_dir)
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    try:
        frozen = json.loads(b"".join(volume.read_file("/splits/help-v2-split.json")))
    except (FileNotFoundError, modal.exception.NotFoundError):
        frozen = None
    if frozen and any(frozen.get(k) != v for k, v in {
        "sourceFingerprint": payload["sourceFingerprint"], "seed": args.seed,
        "attempts": args.attempts, "sourceIndexSha256": payload["sourceIndexSha256"],
    }.items()):
        raise ValueError("Volume already contains a different frozen snapshot; refusing upload")
    try:
        juz = json.loads(b"".join(volume.read_file("/juz-1-13/manifest.json")))
    except (FileNotFoundError, modal.exception.NotFoundError):
        juz = None
    if juz and [{k: row[k] for k in payload["recordings"][0]} for row in juz["recordings"]] != payload["recordings"]:
        raise ValueError("Volume already contains different frozen Juz sources; refusing upload")
    with volume.batch_upload(force=True) as batch:
        for local, remote in uploads:
            batch.put_file(local, remote)
    source = Path(__file__).resolve()
    image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg")
             .add_local_file(source, "/root/v2_private_eval_ingest.py")
             .add_local_file(source.with_name("report_validate.py"), "/root/report_validate.py"))
    app = modal.App("tilawa-v2-private-eval-ingest")
    function = app.function(image=image, cpu=4, memory=4096, timeout=3600,
                            volumes={"/private-eval": volume})(run_remote)
    with app.run():
        result = function.remote(payload, args.seed, args.attempts)
    for name, key in (("help-v2-split.json", "split"), ("help-v2-manifest.json", "help"),
                      ("juz-1-13-manifest.json", "juz"), ("inventory.json", "inventory")):
        write_frozen(output / name, result[key])
    print(json.dumps(result["inventory"]["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pull", help="Pull live private report storage over SSH")
    p.add_argument("--help-dir", required=True)
    p.add_argument("--remote", default="root@dokku-server:/var/lib/dokku/data/storage/offline-tarteel/help/v2/")
    p = commands.add_parser("ingest", help="Validate, upload and freeze both suites on Modal")
    p.add_argument("--help-dir", required=True)
    p.add_argument("--juz-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--attempts", type=int, default=128)
    args = parser.parse_args()
    if args.command == "pull":
        pull(args.help_dir, args.remote)
    else:
        ingest(args)


if __name__ == "__main__":
    main()
