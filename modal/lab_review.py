"""Lab dashboard and listening review page (.scratch/lab/issues/06-review-ui.md and 11-dashboard.md,
docs/benchmarks/lab-review.md).

    python3 tools/build_live_review.py   # rebuild live UI from main before deployment
    modal deploy modal/lab_review.py      # https://<workspace>--tilawa-lab-review-web.modal.run/ (dashboard)
                                          #   .../review?queue=<path under /lab/data> (review page; /?queue= still works)
    LAB_REVIEW_APP=tilawa-lab-review-preview modal deploy modal/lab_review.py
                                          # a preview copy at https://<workspace>--tilawa-lab-review-preview-web.modal.run/
    modal run modal/lab_review.py         # (re)writes the synthetic demo test set to /lab/data/fixture-review/

The /record page records scripted-error takes (docs/benchmarks/lab-recordings.md); uploads are processed by the
tilawa-lab-recordings app (modal/lab_recordings.py, or LAB_RECORDINGS_APP at deploy time).

Queues and audio are read from /lab/data on the tilawa-lab volume; verdicts go to /lab/reviews/<testSet>/<reviewer>.json.
The dashboard reads /lab/ledger.json and the latest main-line run's /lab/runs/<run>/score.json. The Autolab tab
(/autolab) reads the supervisor's /lab/autolab/state.json, the tail of its events.jsonl and its ledger.json; its live
progress page (/autolab/live) adds /lab/ledger.json and the autolab line's score.json.

Every route asks for a login (HTTP Basic; any user name, the password is LAB_REVIEW_PASSWORD from the Modal secret
tilawa-lab-review-auth). With no password set, every request is refused.
"""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
# A preview app shares the volume; it writes to the same review files as the live one, so test with a throwaway reviewer.
APP = os.environ.get("LAB_REVIEW_APP", "tilawa-lab-review")
REC_APP = os.environ.get("LAB_RECORDINGS_APP", "tilawa-lab-recordings")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("fastapi[standard]==0.115.4")
    .env({"LAB_RECORDINGS_APP": REC_APP})
    .add_local_file(ROOT / "tools/lab_review_core.py", "/root/lab_review_core.py")
    .add_local_file(ROOT / "tools/live_review_core.py", "/root/live_review_core.py")
    .add_local_dir(ROOT / "modal/live-dist", "/root/live-dist")
    .add_local_file(ROOT / "tools/lab_recordings_core.py", "/root/lab_recordings_core.py")
    .add_local_file(ROOT / "tools/lab_ledger.py", "/root/lab_ledger.py")
    .add_local_file(ROOT / "tools/lab_dashboard_core.py", "/root/lab_dashboard_core.py")
    .add_local_file(ROOT / "tools/autolab_state.py", "/root/autolab_state.py")
    .add_local_file(ROOT / "tools/autolab_dashboard_core.py", "/root/autolab_dashboard_core.py")
    .add_local_file(ROOT / "tools/autolab_graph_core.py", "/root/autolab_graph_core.py")
    .add_local_file(ROOT / "tools/review_asr_core.py", "/root/review_asr_core.py")
    .add_local_file(ROOT / "tools/lab_models_core.py", "/root/lab_models_core.py")
    .add_local_file(ROOT / "tools/lab_plain.py", "/root/lab_plain.py")
    .add_local_file(ROOT / "tools/lab_phonemes_core.py", "/root/lab_phonemes_core.py")
    .add_local_file(ROOT / "packages/core/assets/ref-v2.json", "/root/ref-v2.json")
    .add_local_file(ROOT / "docs/benchmarks/scoreboard.md", "/root/scoreboard.md")
    .add_local_dir(ROOT / "modal/lab_web", "/root/lab_web")
)
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("tilawa-lab", create_if_missing=True)
LAB, DATA, REVIEWS, WEB = Path("/lab"), Path("/lab/data"), Path("/lab/reviews"), Path("/root/lab_web")


@app.function(volumes={"/lab": vol}, secrets=[modal.Secret.from_name("tilawa-lab-review-auth")], max_containers=1, scaledown_window=20 * 60, timeout=10 * 60)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def web():
    import io
    import json
    import re
    import subprocess
    import threading
    import time
    from datetime import datetime, timezone
    from functools import lru_cache

    import lab_dashboard_core as D
    import lab_ledger as L
    import lab_plain as plain
    import lab_review_core as core
    from fastapi import Body, FastAPI, HTTPException, Request, Response
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(title="Tilawa listening review")
    password = os.environ.get("LAB_REVIEW_PASSWORD", "")

    @api.middleware("http")
    async def require_login(request: Request, call_next):
        if not core.basic_auth_ok(request.headers.get("authorization", ""), password):
            return Response("Login required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="Tilawa lab"'})
        return await call_next(request)

    api.mount("/static", StaticFiles(directory=WEB), name="static")
    api.mount("/live", StaticFiles(directory="/root/live-dist", html=True), name="live")

    @api.middleware("http")
    async def revalidate_static(request: Request, call_next):
        static = request.url.path.startswith(("/static/", "/live/"))
        if static:
            # Modal mounts files with mtime 0: Last-Modified never changes, so a conditional request would always get a 304.
            request.scope["headers"] = [(k, v) for k, v in request.scope["headers"] if k not in (b"if-modified-since", b"if-none-match")]
        resp = await call_next(request)
        if static:
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable" if request.url.path.startswith("/static/fonts/") else "no-cache"
        if request.url.path.startswith("/live/"):
            # Modal mounts have mtime 0; equal-sized HTML builds otherwise share an ETag.
            # A stale HTML response references hashed assets removed by the next build.
            for header in ("etag", "last-modified"):
                if header in resp.headers:
                    del resp.headers[header]
            if request.url.path.endswith(("/", ".html")):
                resp.headers["Cache-Control"] = "no-store"
        return resp

    # This container is the only writer of /lab/reviews (max_containers=1). Saves commit in the background, and a reload
    # (to see new queues and audio) never runs while a save is uncommitted.
    cond, st = threading.Condition(), {"dirty": False, "committing": False, "reloaded": 0.0}

    def committer():
        while True:
            with cond:
                while not st["dirty"]:
                    cond.wait()
                st["dirty"], st["committing"] = False, True
            try:
                vol.commit()
            except Exception as e:
                print(f"commit failed, retrying: {e!r}")
                time.sleep(1)
                with cond:
                    st["dirty"] = True
            finally:
                with cond:
                    st["committing"] = False
                    cond.notify_all()

    threading.Thread(target=committer, daemon=True).start()

    def commit_now():
        """Commit before another container must see the files (an upload its processing reads)."""
        with cond:
            while st["committing"]:
                cond.wait()
            st["dirty"], st["committing"] = False, True
        try:
            vol.commit()
        finally:
            with cond:
                st["committing"] = False
                cond.notify_all()

    def reload(force=False):
        with cond:
            if st["dirty"] or st["committing"] or not force and time.time() - st["reloaded"] < 5:
                return
            try:
                vol.reload()
                st["reloaded"] = time.time()
            except Exception as e:
                print(f"reload failed: {e!r}")

    def data_file(rel: str) -> Path:
        try:
            p = DATA / core.safe_rel(rel)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not p.is_file():
            reload(force=True)
        if not p.is_file():
            raise HTTPException(404, f"not on the volume: {rel}")
        return p

    def name(v: str, what: str) -> str:
        if not core.SAFE.match(v or ""):
            raise HTTPException(400, f"{what} must be letters, digits, '.', '_' or '-'")
        return v

    def load_queue(rel: str) -> dict:
        try:
            q = json.loads(data_file(rel).read_text())
        except json.JSONDecodeError as e:
            raise HTTPException(422, {"problems": [f"not valid JSON: {e}"]})
        if problems := core.validate_queue(q):
            raise HTTPException(422, {"problems": problems})
        return q

    def reviews_path(test_set: str, reviewer: str) -> Path:
        return REVIEWS / test_set / f"{reviewer}.json"

    def load_reviews(test_set: str, reviewer: str) -> dict:
        p = reviews_path(test_set, reviewer)
        return json.loads(p.read_text()) if p.is_file() else core.empty_reviews(test_set, reviewer)

    @lru_cache(maxsize=128)
    def clip(path: str, mtime: float, start: float, end: float) -> bytes:
        if path.lower().endswith(".wav"):
            with open(path, "rb") as f:
                return core.wav_slice(f, start, end)
        cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(end - start), "-i", path, "-ac", "1", "-ar", "16000", "-f", "wav", "-"]
        return core.wav_slice(io.BytesIO(subprocess.run(cmd, capture_output=True, check=True).stdout))

    @api.get("/")
    def page(request: Request):
        html = "review.html" if "queue" in request.query_params else "dashboard.html"
        return FileResponse(WEB / html, headers={"Cache-Control": "no-cache"})

    @api.get("/review")
    def review_page():
        return FileResponse(WEB / "review.html", headers={"Cache-Control": "no-cache"})

    @api.get("/api/queues")
    def queues():
        reload()
        return {"queues": sorted(str(p.relative_to(DATA)) for p in DATA.glob("*/review/*.json"))}

    @api.get("/api/queue")
    def queue(path: str, reviewer: str = "me"):
        reload()
        q = load_queue(path)
        rv = load_reviews(q["testSet"], name(reviewer, "reviewer"))["items"]
        shown = {**q, "items": [{**it, "plain": plain.plain(it)} for it in q["items"]]}  # the heading in plain words (tools/lab_plain.py)
        return {"path": path, "reviewer": reviewer, "queue": shown, "reviews": rv, "tally": core.tally(q, rv), "verdicts": core.VERDICTS}

    @api.post("/api/verdict")
    def verdict(body: dict = Body(...)):
        path, reviewer, item = body.get("queue"), name(body.get("reviewer", "me"), "reviewer"), body.get("id")
        q = load_queue(path)
        if item not in {it["id"] for it in q["items"]}:
            raise HTTPException(404, f"no item {item!r} in {path}")
        with cond:
            doc = load_reviews(q["testSet"], reviewer)
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                rec = core.upsert(doc, item, body.get("verdict"), body.get("note", ""), at, path)
            except ValueError as e:
                raise HTTPException(400, str(e))
            p = reviews_path(q["testSet"], reviewer)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
            tmp.replace(p)
            st["dirty"] = True
            cond.notify()
        return {"id": item, "review": rec, "tally": core.tally(q, doc["items"]), "file": str(p)}

    @api.get("/audio")
    def audio(path: str, start: float, end: float, request: Request):
        if not (0 <= start < end) or end - start > 600:
            raise HTTPException(400, "need 0 <= start < end, at most 10 minutes")
        p = data_file(path)
        try:
            body = clip(str(p), p.stat().st_mtime, round(start, 3), round(end, 3))
        except (ValueError, subprocess.CalledProcessError) as e:
            raise HTTPException(422, f"cannot read audio: {e}")
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=600", "Content-Type": "audio/wav"}
        try:
            r = core.byte_range(request.headers.get("range"), len(body))
        except ValueError:
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{len(body)}"})
        if r is None:
            return Response(body, headers=headers)
        a, b = r
        return Response(body[a : b + 1], status_code=206, headers={**headers, "Content-Range": f"bytes {a}-{b}/{len(body)}"})

    # Dashboard (ticket 11). Every file is parsed once per (mtime, size); requests only shape cached JSON.

    parsed: dict[Path, tuple] = {}
    RUN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
    gates = D.release(Path("/root/scoreboard.md").read_text())

    def read_json(p: Path):
        try:
            s = p.stat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        hit = parsed.get(p)
        if hit and hit[0] == (s.st_mtime, s.st_size):
            return hit[1]
        try:
            obj = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"cannot read {p}: {e!r}")
            return None
        parsed[p] = ((s.st_mtime, s.st_size), obj)
        return obj

    def run_score(run: str | None):
        if not run:
            return None
        if not RUN.match(run) or ".." in run:
            raise HTTPException(400, "bad run name")
        sc = read_json(LAB / "runs" / run / "score.json")
        return sc if sc and sc.get("kind") == "lab-score" else None

    def lab_state(run: str | None = None, ledger: str | None = None):
        """(ledger or None, test set entry or None, run shown, its score.json or None). `ledger` is a throwaway ledger at
        the volume root, as `lab.py --ledger` writes; the default is /lab/ledger.json."""
        reload()
        led = read_json(LAB / (name(ledger, "ledger") if ledger else "ledger.json"))
        led = led if led and led.get("kind") == "lab-ledger" else None
        r = run or D.main_run(led)
        sc = run_score(r)
        tsd = (led["testSets"].get(led["testSet"]) if led and led.get("testSet") else None) if not run else None
        return led, tsd, r, sc

    def base_for(tsd, sc) -> str:
        return tsd["base"] if tsd else D.base_of((sc or {}).get("testSet", ""))

    def all_reviews(base: str) -> list[dict]:
        d = REVIEWS / base
        return [x for x in (read_json(p) for p in sorted(d.glob("*.json"))) if x] if base and d.is_dir() else []

    def flags_and_check(tsd, sc):
        base = base_for(tsd, sc)
        reviews = all_reviews(base)
        queues = {}
        for q in {r.get("queue") for rv in reviews for r in rv.get("items", {}).values()} - {None}:
            try:
                queues[q] = read_json(DATA / core.safe_rel(q))
            except ValueError:
                pass
        sessions = set(tsd["sessions"]["practice"] + tsd["sessions"]["exam"]) if tsd else {r["id"] for r in (sc or {}).get("results", [])}
        applied = ((read_json(DATA / tsd["exclude"]) or {}).get("excluded", [])) if tsd and tsd.get("exclude") else []
        pend, warn = D.pending_flags(reviews, {k: v for k, v in queues.items() if v}, sessions, applied)
        path = D.check_queue(base, lambda n: (DATA / base / "review" / n).is_file()) if base else None  # no ledger and no run yet
        check = D.check_status(read_json(DATA / core.safe_rel(path)), reviews, path) if path else None
        return base, reviews, pend, warn, check

    def everywhere(led, sc) -> set:
        """Practice cases failing on the shown run and in every open experiment's latest run on the current test set."""
        if not led:
            return set()
        runs = [r["run"] for e in led["experiments"].values() if e["state"] == "open" and (r := L.latest(e, led["testSet"]))]
        sets = [D.failing_keys(s) for s in (run_score(r) for r in runs) if s]
        return D.fails_everywhere(D.failing_keys(sc), sets)

    def find_case(sc, key: str) -> dict:
        c = next((c for c in sc.get("cases", []) if c["key"] == key and c.get("split") == "practice"), None)
        if not c:
            raise HTTPException(404, f"no practice case {key!r} in run {sc.get('run')}")
        return c

    def session_doc(c: dict):
        p = D.session_doc_path(c)
        try:
            return read_json(DATA / core.safe_rel(p)) if p else None
        except ValueError:
            return None

    def need_score(sc, r):
        if not sc:
            raise HTTPException(404, f"no score.json for run {r}" if r else "no baseline yet: run `python3 tools/lab.py baseline`")
        return sc

    @api.get("/api/dashboard")
    def dashboard(run: str | None = None, ledger: str | None = None):
        led, tsd, r, sc = lab_state(run, ledger)
        _, _, pend, warn, check = flags_and_check(tsd, sc)
        out = {"header": D.header(sc, led=None if run else led, pending=len(pend), check=check, run=r), "run": r, "asked": run,
               "overview": D.overview(sc) if sc else None, "experiments": D.experiment_rows(led) if led else [],
               "history": D.history(led) if led else [], "flagWarnings": warn, "runs": []}
        if not led or not sc:
            found = sorted((LAB / "runs").glob("*/score.json"), key=lambda p: p.stat().st_mtime, reverse=True) if (LAB / "runs").is_dir() else []
            out["runs"] = [p.parent.name for p in found[:12]]
        return out

    @api.get("/api/cases")
    def cases(component: str, variant: str = "phone", run: str | None = None, ledger: str | None = None):
        if component not in D.COMPONENTS or variant not in ("phone", "studio"):
            raise HTTPException(400, f"component is one of {', '.join(D.COMPONENTS)}; variant phone or studio")
        led, tsd, r, sc = lab_state(run, ledger)
        need_score(sc, r)
        _, reviews, *_ = flags_and_check(tsd, sc)
        rows = D.order_cases(D.failing(sc, component, variant), everywhere(led, sc), L.latest_verdicts(reviews), sc.get("cases", []))
        other = "studio" if variant == "phone" else "phone"
        return {"component": component, "variant": variant, "run": r, "testSet": sc["testSet"], "cases": rows,
                "other": {"variant": other, "n": len(D.failing(sc, component, other))},
                "card": next(c for c in D.cards(sc["splits"]["practice"]) if c["key"] == component) if sc["splits"]["practice"]["sessions"] else None}

    @api.get("/api/case")
    def case(key: str, run: str | None = None, reviewer: str = "me", ledger: str | None = None):
        led, tsd, r, sc = lab_state(run, ledger)
        c = find_case(need_score(sc, r), key)
        base = base_for(tsd, sc)
        sdoc, cases = session_doc(c), sc.get("cases", [])
        return {"item": D.case_item(c, sdoc, cases), "story": D.case_story(c, sdoc, cases), "suspects": D.suspects(c), "insights": D.insights(c),
                "component": c["component"],
                "review": load_reviews(base, name(reviewer, "reviewer"))["items"].get(key), "testSet": base}

    @api.post("/api/case-verdict")
    def case_verdict(body: dict = Body(...)):
        reviewer, key = name(body.get("reviewer", "me"), "reviewer"), body.get("key")
        led, tsd, r, sc = lab_state(body.get("run"), body.get("ledger"))
        c = find_case(need_score(sc, r), key)
        base = base_for(tsd, sc)
        qrel = f"{base}/review/{D.DASH_QUEUE}"
        item = D.case_item(c, session_doc(c), sc.get("cases", []))
        with cond:
            doc = load_reviews(base, reviewer)
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                rec = core.upsert(doc, key, body.get("verdict"), body.get("note", ""), at, qrel)
            except ValueError as e:
                raise HTTPException(400, str(e))
            qp = DATA / qrel
            qd = json.loads(qp.read_text()) if qp.is_file() else None
            for p, obj in ((qp, D.upsert_queue_item(qd, base, item)), (reviews_path(base, reviewer), doc)):
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
                tmp.replace(p)
            st["dirty"] = True
            cond.notify()
        _, _, pend, _, _ = flags_and_check(tsd, sc)
        return {"key": key, "review": rec, "pending": len(pend), "file": str(reviews_path(base, reviewer)), "queue": qrel}

    @api.get("/api/release")
    def release():
        return {"release": gates, "source": "docs/benchmarks/scoreboard.md"}

    # Autolab tab (.scratch/autolab/issues/07-dashboard-and-notifications.md). `root` is a throwaway folder at the volume
    # root holding the same three files, for previews; the default is the supervisor's /lab/autolab.

    import autolab_dashboard_core as AD

    def tail_events(p: Path, n: int = 500, window: int = 1 << 20) -> list[dict]:
        try:
            with p.open("rb") as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - window))
                lines = f.read().decode(errors="replace").splitlines()[1 if size > window else 0:]
        except OSError:
            return []
        out = []
        for line in lines[-n:]:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                out.append(ev)
        return out

    @api.get("/autolab")
    def autolab_page():
        return FileResponse(WEB / "autolab.html", headers={"Cache-Control": "no-cache"})

    def autolab_files(root: str | None):
        """(folder, state or None, the autolab ledger or None, now)."""
        reload()
        d = LAB / (name(root, "root") if root else "autolab")
        st, led = read_json(d / "state.json"), read_json(d / "ledger.json")
        st = st if isinstance(st, dict) and st.get("kind") == "autolab-state" else None
        led = led if isinstance(led, dict) and led.get("kind") == "lab-ledger" else None
        if led is None and not root:
            main = read_json(LAB / "ledger.json")
            led = AG.split(main if isinstance(main, dict) and main.get("kind") == "lab-ledger" else None, st)[1]
        return d, st, led, datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    def explained(d: Path) -> dict:
        """eli5.json: experiment id -> one plain sentence, for cards written before they carried their own."""
        x = read_json(d / "eli5.json")
        return {k: v for k, v in x.items() if isinstance(v, str)} if isinstance(x, dict) else {}

    def inbox(d: Path) -> list[dict]:
        """Your commands the supervisor hasn't applied yet (it deletes each one as it applies it)."""
        docs = []
        for p in sorted((d / "inbox").glob("*.json")) if (d / "inbox").is_dir() else []:
            try:
                docs.append(json.loads(p.read_text()))
            except (json.JSONDecodeError, OSError):
                continue
        return AD.pending(docs)

    @api.get("/api/autolab")
    def autolab(root: str | None = None):
        d, st, led, now = autolab_files(root)
        return AD.view(st, tail_events(d / "events.jsonl"), now, led and led.get("mainLine"), explained(d), inbox(d))

    # Commands from the page. The URL is public and an approval spends real money, so every command needs the shared
    # access code in /lab/autolab/ui-token.json (even for a preview root). It is only ever compared, never sent back.
    TOKEN = LAB / "autolab" / "ui-token.json"

    @api.post("/api/autolab/command")
    def autolab_command(request: Request, body: dict = Body(...), root: str | None = None):
        import secrets  # noqa: PLC0415

        if read_json(TOKEN) is None:
            reload(force=True)
        code = AD.token_status(read_json(TOKEN), request.headers.get("x-autolab-token"))
        if code == 503:
            raise HTTPException(503, "No access code is set up yet: put {\"token\": \"...\"} in autolab/ui-token.json on the volume")
        if code == 401:
            raise HTTPException(401, "That access code isn't right")
        reload(force=True)
        d, st, _, now = autolab_files(root)
        try:
            cmd = AD.command(st, body, now, inbox(d))
        except AD.CommandError as e:
            raise HTTPException(409, str(e))
        p = d / "inbox" / AD.inbox_name(cmd, secrets.token_hex(4))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cmd, ensure_ascii=False))
        commit_now()
        return {"queued": True, "file": str(p.relative_to(LAB)), "appliesWithin": (st or {}).get("tickSeconds") or 120, "command": AD.pending([cmd])[0]}

    import autolab_graph_core as AG

    @api.get("/autolab/live")
    def autolab_live_page():
        return FileResponse(WEB / "progress.html", headers={"Cache-Control": "no-cache"})

    @api.get("/api/autolab/progress")
    def autolab_progress(root: str | None = None):
        """The progress page: the hand-run lab's ledger (a preview root's own lab-ledger.json when it has one) and the
        autolab line's latest score report, for its practice teacher count."""
        d, st, led, now = autolab_files(root)
        lab = read_json(d / "lab-ledger.json") if root and (d / "lab-ledger.json").is_file() else read_json(LAB / "ledger.json")
        lab = lab if isinstance(lab, dict) and lab.get("kind") == "lab-ledger" else None
        if not root and not (d / "ledger.json").is_file():
            lab = AG.split(lab, st)[0]
        main = (st or {}).get("main") or {}
        try:
            report = None if isinstance(main.get("teacherWrongCalls"), int) else run_score(main.get("run"))
        except HTTPException:
            report = None
        return AG.progress(st, tail_events(d / "events.jsonl"), lab, led, now, report, explained(d), inbox(d))

    import lab_models_core as M

    @api.get("/api/models")
    def models(queue: str, id: str):
        """What the triage models heard for one queue item: embedded in the item, else the test set's triage outputs
        (every file parsed once per mtime by read_json)."""
        reload()
        q = read_json(data_file(queue))
        if not isinstance(q, dict) or not isinstance(q.get("items"), list):
            raise HTTPException(422, f"not a review queue: {queue}")
        item = next((it for it in q["items"] if isinstance(it, dict) and it.get("id") == id), None)
        if not item:
            raise HTTPException(404, f"no item {id!r} in {queue}")
        base = DATA / name(q.get("testSet", ""), "testSet")

        def load(rel: str):
            # Files look missing while another request's vol.reload() runs; wait it out before believing that.
            if (obj := read_json(base / rel)) is None:
                with cond:
                    pass
                obj = read_json(base / rel)
            return obj

        return M.view(item, load)

    import lab_phonemes_core as P

    ref_words = lru_cache(maxsize=1)(lambda: P.Ref(json.loads(Path("/root/ref-v2.json").read_text())))
    heard_cache: dict[tuple, dict] = {}
    starts_of: dict[int, tuple[object, list[int]]] = {}

    def starts(ev):
        hit = starts_of.get(id(ev))
        if hit and hit[0] is ev:
            return hit[1]
        if len(starts_of) >= 64:
            starts_of.clear()
        starts_of[id(ev)] = (ev, [p["start"] for p in ev.get("phonemes", [])])
        return starts_of[id(ev)][1]

    @api.get("/api/phonemes")
    def phonemes(startS: float, endS: float, path: str | None = None, testSet: str | None = None, session: str | None = None,
                 variant: str | None = None, label: str | None = None):
        """What each listener heard in a window of a session, word by word (tools/lab_phonemes_core.py): by the item's
        audio `path` (`<set>/sessions/<id>.<variant>.wav`), or by testSet, session and variant."""
        if not (0 <= startS < endS) or endS - startS > P.MAX_WINDOW_S:
            raise HTTPException(400, f"need 0 <= startS < endS, at most {P.MAX_WINDOW_S} s")
        if path:
            where = P.session_of(path)
            if not where:
                raise HTTPException(400, f"not a session's audio: {path} (want <set>/sessions/<id>.<phone|studio>.wav)")
            d, sid, var = where
        else:
            if variant not in ("phone", "studio"):
                raise HTTPException(400, "give path, or testSet, session and variant (phone or studio)")
            d, sid, var = f"{name(testSet or '', 'testSet')}/sessions", name(session or "", "session"), variant
        reload()

        def load(rel: str):
            if (obj := read_json(DATA / rel)) is None:
                reload(force=True)
                obj = read_json(DATA / rel)
            return obj

        srel = P.session_rel(d, sid)
        sdoc = load(srel)
        if not isinstance(sdoc, dict) or "said" not in sdoc:
            raise HTTPException(404, f"no session labels with `said` at {srel}")
        files = {k: P.evidence_rel(d, sid, lid, var) for k, lid, _ in P.LISTENERS}
        ev = {k: x if isinstance(x, dict) and "phonemes" in x else None for k, x in ((k, load(f)) for k, f in files.items())}
        ck = (*(parsed.get(DATA / f, (None,))[0] for f in (srel, *files.values())), srel, var, round(startS, 3), round(endS, 3), label)
        if (hit := heard_cache.get(ck)) is None:
            if len(heard_cache) >= 256:
                heard_cache.clear()
            hit = heard_cache[ck] = {"session": sid, "variant": var, "sessions": d, **P.view(
                sdoc, ref_words(), ev, startS, endS, label, files, {k: starts(x) for k, x in ev.items() if x})}
        return hit

    # Scripted-error recordings (ticket 18). This container is the only writer of uploads and their metadata (a fix's
    # take number is held from its upload); results, and a fix's composed audio and joins, come from the processing
    # app's containers.

    import shutil

    import lab_recordings_core as rec
    from starlette.concurrency import run_in_threadpool

    RECORD = DATA / rec.ROOT
    SUMMARY = ("id", "batch", "version", "sha", "tag", "title", "range", "ayahCount", "estimatedS", "clean", "counts")

    def rec_scripts() -> dict:
        out = {}
        for p in sorted((RECORD / "scripts").glob("*.json")):
            b = read_json(p) or {}
            for x in b.get("scripts", []):
                out[x["id"]] = {**x, "batch": b.get("batch")}
        return out

    def speaker_name(v: str) -> str:
        try:
            v = rec.safe(v, "speaker")
            rec.take_dir(v, "x")
            return v
        except ValueError as e:
            raise HTTPException(400, str(e))

    FIX_KEYS = ("base", "from", "to", "patch", "patchS", "patchCheck", "joins", "gainDb", "suggest")

    def speaker_takes(speaker: str) -> dict:
        """script id -> this speaker's takes, newest first: metadata plus the processing result (or `processing`). A
        fix carries what it fixed and how it was joined; a take that failed in a few ayahs, the passages to fix."""
        out, scripts = {}, rec_scripts()
        d = RECORD / speaker
        for p in sorted(d.glob("*/take-*.json")) if d.is_dir() else []:
            if p.name.endswith(".result.json"):
                continue
            m = read_json(p)
            if not m:
                continue
            r = read_json(p.with_name(p.name.replace(".json", ".result.json"))) or {}
            sc, tdir = scripts.get(m["script"]), rec.take_dir(speaker, m["script"])
            t = {"take": m["take"], "uploadedAt": m["uploadedAt"], "scriptSha": m["scriptSha"], "device": m.get("device"), "bytes": m["bytes"],
                 "upload": f"{tdir}/take-{m['take']}.{m['ext']}", "verdict": r.get("verdict", "processing"),
                 "why": r.get("why", []), "audioS": r.get("audioS"), "sessionId": r.get("sessionId"), "processedAt": r.get("processedAt"),
                 "plants": [{k: x.get(k) for k in ("id", "n", "class", "ayah", "status", "reasons", "llr")} for x in r.get("plants", [])],
                 "flagged": [a["key"] for a in r.get("ayahs", []) if a.get("flag")],
                 "fixable": rec.fix_ranges(sc, r) if sc and sc["sha"] == m["scriptSha"] else []}
            if m.get("fix"):
                fx = {**m["fix"], **(r.get("fix") or {})}
                t["fix"] = {k: fx.get(k) for k in FIX_KEYS} | {"patch": f"{tdir}/{m['fix']['patch']}"}
            out.setdefault(m["script"], []).append(t)
        return {k: sorted(v, key=lambda t: -t["take"]) for k, v in out.items()}

    @api.get("/record")
    def record_page():
        return FileResponse(WEB / "record.html", headers={"Cache-Control": "no-cache"})

    @api.get("/api/record/scripts")
    def record_scripts(speaker: str = ""):
        reload()
        takes = speaker_takes(speaker_name(speaker)) if speaker else {}
        return {"scripts": [{**{k: x.get(k) for k in SUMMARY}, "takes": takes.get(x["id"], [])} for x in rec_scripts().values()]}

    @api.get("/api/record/script")
    def record_script(id: str, speaker: str = ""):
        reload()
        x = rec_scripts().get(id)
        if not x:
            raise HTTPException(404, f"no script {id!r}")
        takes = speaker_takes(speaker_name(speaker)).get(id, []) if speaker else []
        return {"script": {k: v for k, v in x.items() if k not in ("said", "labels")}, "takes": takes}

    def save_take(form) -> dict:
        audio = form.get("audio")
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        if audio is None or isinstance(audio, str):
            raise HTTPException(400, "no audio file")
        speaker = speaker_name(fields.get("speaker", ""))
        reload(force=True)  # the latest scripts, and take numbers after a cleanup elsewhere
        x = rec_scripts().get(fields.get("script", ""))
        if not x:
            raise HTTPException(404, f"no script {fields.get('script')!r}")
        try:
            ext = rec.ext_for(fields.get("mime") or audio.content_type)
        except ValueError as e:
            raise HTTPException(415, str(e))
        d = DATA / rec.take_dir(speaker, x["id"])
        fix = None
        if fields.get("fixOf"):  # a fix: only some ayahs of take `fixOf`, recorded again to be joined into it
            base = int(fields["fixOf"]) if fields["fixOf"].isdigit() else 0
            try:
                fix = rec.fix_request(x, read_json(d / f"take-{base}.json"), read_json(d / f"take-{base}.result.json"), fields.get("fixFrom"), fields.get("fixTo"))
            except ValueError as e:
                raise HTTPException(409, str(e))
        with cond:
            d.mkdir(parents=True, exist_ok=True)
            n = rec.next_take([p.name for p in d.iterdir()])
            files = rec.take_files(speaker, x["id"], n, ext)
            dst = DATA / (rec.fix_files(speaker, x["id"], n, ext)["patch"] if fix else files["upload"])
            tmp = dst.with_name(dst.name + ".tmp")
            with tmp.open("wb") as out:
                shutil.copyfileobj(audio.file, out, 1 << 20)
            size = tmp.stat().st_size
            if not 1000 <= size <= rec.MAX_UPLOAD:
                tmp.unlink()
                raise HTTPException(413 if size > rec.MAX_UPLOAD else 400, f"the recording is {size} bytes")
            try:
                meta = rec.take_meta(fields, x, n, ext, datetime.now(timezone.utc).isoformat(timespec="seconds"), size, fix)
            except ValueError as e:
                tmp.unlink()
                raise HTTPException(409, str(e))
            tmp.replace(dst)
            (DATA / rec.take_files(speaker, x["id"], n, meta["ext"])["meta"]).write_text(rec.dumps(meta))
        commit_now()
        return {"take": n, "meta": meta, "processing": spawn(speaker, x["id"], n)}

    def spawn(speaker: str, script: str, n: int) -> str | None:
        try:
            modal.Function.from_name(REC_APP, "process_take").spawn(speaker, script, n)
            return None
        except Exception as e:
            print(f"cannot start processing {speaker}/{script}/{n}: {e!r}")
            return f"saved, but processing didn't start ({type(e).__name__}); it can be retried"

    @api.post("/api/record/upload")
    async def record_upload(request: Request):
        form = await request.form()
        try:
            return await run_in_threadpool(save_take, form)
        finally:
            await form.close()

    @api.post("/api/record/process")
    def record_process(body: dict = Body(...)):
        speaker, script, n = speaker_name(body.get("speaker", "")), body.get("script", ""), body.get("take")
        if not isinstance(n, int) or not rec.SAFE.match(script or "") or not (DATA / rec.take_dir(speaker, script) / f"take-{n}.json").is_file():
            raise HTTPException(404, "no such take")
        err = spawn(speaker, script, n)
        if err:
            raise HTTPException(502, err)
        return {"take": n, "processing": True}

    # Live browser sessions share this single-writer container and durable review volume.
    import live_review_core as live

    @api.post("/api/live/sessions")
    async def live_save(request: Request):
        # Bound the body before the multipart parser can spool an arbitrary upload.
        size = 0
        body_parts = []
        async for chunk in request.stream():
            size += len(chunk)
            if size > live.MAX_AUDIO + live.MAX_REPORT + 65536:
                raise HTTPException(413, "Live session is too large")
            body_parts.append(chunk)
        request._body = b"".join(body_parts) if size else b""
        form = await request.form()
        try:
            report_file, audio_file = form.get("report"), form.get("audio")
            if not hasattr(report_file, "read") or not hasattr(audio_file, "read"):
                raise HTTPException(400, "Provide report.json and audio.wav")
            raw = await report_file.read(live.MAX_REPORT + 1)
            audio = await audio_file.read(live.MAX_AUDIO + 1)
            if len(raw) > live.MAX_REPORT:
                raise HTTPException(413, "Diagnostic report is too large")
            try:
                report = live.validate(json.loads(raw), audio)
            except (ValueError, TypeError) as e:
                raise HTTPException(400, str(e))
            def persist():
                path = REVIEWS / "live" / report["id"]
                with cond:
                    path.mkdir(parents=True, exist_ok=True)
                    for filename, data in (("report.json", raw), ("audio.wav", audio)):
                        tmp = path / (filename + ".tmp")
                        tmp.write_bytes(data)
                        tmp.replace(path / filename)
                    issues = path / "issues"
                    issues.mkdir(exist_ok=True)
                    for i, flag in enumerate(report["flags"], 1):
                        (issues / f"{i:02d}-{flag['component']}.md").write_text(live.issue_markdown(report, flag, i))
                commit_now()
                return {"id": report["id"], "flags": len(report["flags"])}
            return await run_in_threadpool(persist)
        finally:
            await form.close()

    @api.get("/api/live/sessions/{session_id}/{filename}")
    def live_file(session_id: str, filename: str):
        if not live.ID.fullmatch(session_id) or filename not in ("report.json", "audio.wav"):
            raise HTTPException(404, "No such live session file")
        reload()
        path = REVIEWS / "live" / session_id / filename
        if not path.is_file():
            raise HTTPException(404, "No such live session")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    return api


@app.function(volumes={"/lab": vol}, timeout=10 * 60)
def make_fixture() -> list[str]:
    import json

    import lab_review_core as core

    out = []
    for rel, v in core.fixture().items():
        p = DATA / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v if isinstance(v, bytes) else json.dumps(v, ensure_ascii=False, indent=1).encode())
        out.append(f"{rel} ({p.stat().st_size // 1024} KB)")
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    for line in make_fixture.remote():
        print(line)
    print("open: <web url>/?queue=fixture-review/review/demo.json")
