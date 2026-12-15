"""Offline checks for the submitted model download instructions."""

from contextlib import redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from methods import download
from methods.runtime import asset_paths


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, DEPTH_ASSETS_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_preview_and_pair_paths(self):
        out = io.StringIO()
        with redirect_stdout(out):
            download.download_models()
        self.assertEqual(list(self.root.iterdir()), [])
        paths = set()
        for source, dest, rows in download.model_plan():
            self.assertIn(source["revision"], out.getvalue())
            for row in rows:
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                path = dest / row["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                paths.add(path)
        self.assertEqual(set(asset_paths()), paths)
        for stage in ("Log-stage1", "Log-stage2"):
            name = f"depth/{stage}/trainables.safetensors"
            self.assertIn(name, out.getvalue())
            self.assertIn(self.root / "checkpoints/Marigold-V2" / name, paths)

    def test_download_missing_then_verify_offline(self):
        src = {"repo_id": "test/model", "revision": "abc"}
        rows = [
            {"path": name, "bytes": 2, "sha256": hashlib.sha256(b"ok").hexdigest()}
            for name in ("existing", "missing")
        ]
        (self.root / "existing").write_bytes(b"ok")
        hub = Mock()
        info = hub.HfApi.return_value.model_info.return_value
        info.private, info.gated, info.sha = False, False, src["revision"]

        def fetch(**kwargs):
            self.assertEqual(kwargs["allow_patterns"], ["missing"])
            self.assertEqual(kwargs["revision"], src["revision"])
            self.assertIs(kwargs["token"], False)
            (Path(kwargs["local_dir"]) / "missing").write_bytes(b"ok")

        hub.snapshot_download.side_effect = fetch
        plan = [(src, self.root, rows)]
        with patch.object(download, "model_plan", return_value=plan), \
             patch.dict(sys.modules, huggingface_hub=hub), redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                download.download_models(verify_only=True)
            hub.HfApi.assert_not_called()
            info.gated = True
            with self.assertRaises(RuntimeError):
                download.download_models(execute=True)
            hub.snapshot_download.assert_not_called()
            info.gated = False
            download.download_models(execute=True)
            download.download_models(verify_only=True)
            (self.root / "existing").write_bytes(b"xx")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download.download_models(execute=True)
            self.assertEqual((self.root / "existing").read_bytes(), b"xx")
            hub.snapshot_download.assert_called_once()
