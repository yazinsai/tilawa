"""Source staging and tarball scope in modal/lab_run.py."""

import importlib.util
import io
import tarfile
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parent.parent


def load_lab_run():
    spec = importlib.util.spec_from_file_location("lab_run", REPO / "modal" / "lab_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class LabRunSourceAndStaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_lab_run()

    def test_source_keeps_core_sdk_tools_and_excludes_unrelated_packages(self):
        src, sha = self.mod.source(REPO)
        self.assertTrue(sha)
        with tarfile.open(fileobj=io.BytesIO(src)) as t:
            names = t.getnames()
        self.assertIn("packages/core/package.json", names)
        self.assertIn("packages/sdk/package.json", names)
        self.assertIn("package.json", names)
        self.assertIn("pnpm-lock.yaml", names)
        self.assertTrue(any(n.startswith("tools/") for n in names))
        for excluded in (
            "packages/tilawa-core/assets/",
            "packages/tilawa-android/",
            "packages/tilawa-flutter/",
            "packages/tilawa-swift/",
        ):
            self.assertFalse(any(n.startswith(excluded) for n in names), f"unexpected {excluded} in tarball")

    def test_stage_source_uploads_once_and_returns_container_path(self):
        uploaded = []

        class FakeBatch:
            def put_file(self, fobj, remote_path):
                uploaded.append((remote_path, fobj.read()))

        @contextmanager
        def fake_batch_upload(force=False):
            self.assertTrue(force)
            yield FakeBatch()

        payload = make_tar({"packages/core/x.ts": b"export {}\n"})
        with patch.object(self.mod.vol, "batch_upload", side_effect=fake_batch_upload):
            path = self.mod.stage_source(payload, "run-123")
        self.assertEqual(path, "/lab/runs/run-123/src.tar.gz")
        self.assertEqual(uploaded, [("/runs/run-123/src.tar.gz", payload)])

    def test_shard_reloads_volume_before_reading_staged_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_dir = root / "app"
            lab_dir = root / "lab"
            app_dir.mkdir()
            lab_dir.mkdir()
            staged = lab_dir / "runs/r1/src.tar.gz"
            out_dir = root / "out"
            payload = make_tar({"pnpm-lock.yaml": b"lock-v1\n", "packages/core/x.ts": b"export const x = 1;\n"})

            orig_path = self.mod.Path

            def remap_path(p):
                if isinstance(p, str) and p.startswith("/lab/"):
                    return orig_path(lab_dir / p.removeprefix("/lab/"))
                return orig_path(p)

            events = []

            def fake_reload():
                events.append("reload")
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(payload)

            def fake_extractall(self_tar, path, filter=None):
                events.append("extract")
                for m in self_tar.getmembers():
                    dst = app_dir / m.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(self_tar.extractfile(m).read())

            done = MagicMock(returncode=0, stdout="ok\n", stderr="")
            with (
                patch.object(self.mod, "Path", side_effect=remap_path),
                patch.object(self.mod.vol, "reload", side_effect=fake_reload),
                patch.object(self.mod, "lock_hash", return_value="same"),
                patch.object(self.mod, "commit"),
                patch.object(self.mod.subprocess, "run", return_value=done) as run_cmd,
                patch.object(tarfile.TarFile, "extractall", fake_extractall),
            ):
                status = self.mod.shard.local(str(staged), "echo hi", "r1", 0, 2, str(out_dir))
            self.assertEqual(events, ["reload", "extract"])
            self.assertEqual(status["code"], 0)
            self.assertEqual((app_dir / "packages/core/x.ts").read_text(), "export const x = 1;\n")
            self.assertEqual(run_cmd.call_count, 1)

    def test_fanout_stages_bytes_once_and_passes_path_to_shards_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab_root = Path(tmp)
            payload = make_tar({"packages/core/x.ts": b"export {}\n"})
            orig_path = self.mod.Path

            def remap_path(p):
                if isinstance(p, str) and p.startswith("/lab/"):
                    return orig_path(lab_root / p.removeprefix("/lab/"))
                return orig_path(p)

            fake_shard = MagicMock()
            fake_shard.starmap.return_value = [
                {"shard": 0, "code": 0, "seconds": 0.1, "tail": ""},
                {"shard": 1, "code": 0, "seconds": 0.1, "tail": ""},
            ]
            fake_shard.remote.return_value = {"shard": 0, "code": 0, "seconds": 0.1, "tail": ""}

            with (
                patch.object(self.mod, "Path", side_effect=remap_path),
                patch.object(self.mod, "commit") as commit_mock,
                patch.object(self.mod, "shard", fake_shard),
            ):
                res = self.mod.fanout.local(payload, "echo hi", 2, "run-abc", "echo merge")

            self.assertTrue(res["ok"])
            commit_mock.assert_called_once()
            staged_file = lab_root / "runs/run-abc/src.tar.gz"
            self.assertEqual(staged_file.read_bytes(), payload)
            starmap_args = fake_shard.starmap.call_args.args[0]
            self.assertEqual(len(starmap_args), 2)
            for tup in starmap_args:
                self.assertIsInstance(tup[0], str)
                self.assertTrue(tup[0].endswith("runs/run-abc/src.tar.gz"))
            self.assertIsInstance(fake_shard.remote.call_args.args[0], str)


if __name__ == "__main__":
    unittest.main()
