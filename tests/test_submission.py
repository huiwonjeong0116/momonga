"""CPU-only checks for a clean copy of the hand-in."""

from contextlib import redirect_stdout
import ast
import io
import subprocess
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from methods.common import ROOT, sha256
from methods.analysis.replay import (
    DEFAULT_CONFIG,
    REFERENCE,
    evaluate,
    load_scores,
    splits,
)
from tools.prepare_upstream import check_bundle
from tools.check_contamination import main as check_inputs


class SanityTests(unittest.TestCase):
    def test_inputs(self):
        check_inputs()

    def test_source_integrity(self):
        metadata = json.loads((ROOT / "manifests/source_map.json").read_text())
        for name, record in {**metadata["copies"], **metadata["extracted"]}.items():
            if name == "configs/paper_reference.csv":
                continue  # This file is intended for manual entry.
            with self.subTest(path=name):
                self.assertEqual(sha256(ROOT / name), record["sha256"])
                if name in {
                    "methods/api.py",
                    "methods/adapters.py",
                    "methods/evaluation.py",
                    "methods/sampling.py",
                }:
                    self.assertEqual(record["original_sha256"], record["sha256"])

    def test_adaptive_study(self):
        from methods.analysis.adaptive.replay import STUDY, correlations, ranks
        self.assertEqual(ranks([4, 2, 4, 3]).tolist(), [3.5, 1.0, 3.5, 2.0])
        test = splits()
        for split, dataset, error, gain in (
            ("nyu_test", "nyuv2", 0.2228, 0.0152),
            ("diode_rest", "diode", 0.3674, -0.0408),
        ):
            row = correlations(STUDY / f"table_{split}.csv", test[dataset])
            self.assertEqual(round(row["rho_error"], 4), error)
            self.assertEqual(round(row["rho_gain4"], 4), gain)

    def test_bundle_integrity(self):
        check_bundle()

    def test_our_import_paths(self):
        # Archive modules can execute on import. Check their paths without running them.
        for folder in ("methods", "tools", "scripts", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        modules = [node.module]
                    else:
                        continue
                    for module in modules:
                        if not module.startswith("methods."):
                            continue
                        source = ROOT.joinpath(*module.split("."))
                        if source.is_dir() and isinstance(node, ast.ImportFrom):
                            for alias in node.names:
                                self.assertTrue(
                                    (source / (alias.name + ".py")).exists()
                                    or (source / alias.name).is_dir(),
                                    (path, alias.name),
                                )
                        self.assertTrue(
                            source.is_dir() or source.with_suffix(".py").exists(),
                            (path, module),
                        )

    def test_commands(self):
        for command in ("evaluate", "check", "setup", "infer", "rescore", "adaptive"):
            with self.subTest(command=command):
                p = subprocess.run(
                    [sys.executable, "-B", "main.py", command, "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("main.py " + command, p.stdout)

    def test_output_protection(self):
        for folder in (REFERENCE / "new", ROOT / "results/studies/new", ROOT / "data"):
            with self.assertRaises(ValueError):
                evaluate(DEFAULT_CONFIG, folder)

    def test_reject_missing_or_duplicate_scores(self):
        lines = (ROOT / "data/test/per_image.csv").read_text().splitlines(keepends=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            for broken in (lines[:-1], lines + [lines[1]]):
                path.write_text("".join(broken))
                with self.assertRaises(ValueError):
                    load_scores(path, splits())


class ParityTests(unittest.TestCase):
    def test_final_table_and_timing(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            result = evaluate(DEFAULT_CONFIG, out)
            self.assertEqual(result["score_rows"], 7950)
            self.assertTrue(result["reference_match"])
            self.assertEqual(
                (out / "summary.csv").read_bytes(),
                (REFERENCE / "summary.csv").read_bytes(),
            )
            for dataset, timings in result["latency"].items():
                saved = json.loads((REFERENCE / dataset / "status.json").read_text())
                for key, values in timings.items():
                    for field, value in values.items():
                        self.assertEqual(
                            value, saved[key][field], (dataset, key, field)
                        )


if __name__ == "__main__":
    unittest.main()
