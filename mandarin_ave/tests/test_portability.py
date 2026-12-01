"""Check CLI relocation without loading recordings or starting experiments."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


class CommandLineTest(unittest.TestCase):
    def run_script(self, name: str, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        env.pop("AVE_SENTENCE_TABLE", None)
        with tempfile.TemporaryDirectory() as cwd:
            return subprocess.run(
                [sys.executable, "-I", "-B", str(PROJECT / "scripts" / name), *args],
                cwd=cwd, env=env, capture_output=True, text=True, timeout=90,
                check=False,
            )

    def test_all_entrypoints_show_help_from_an_unrelated_directory(self) -> None:
        for script in sorted((PROJECT / "scripts").glob("*.py")):
            with self.subTest(script=script.name):
                result = self.run_script(script.name, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_research_entrypoints_require_explicit_input_paths(self) -> None:
        cases = {
            "run_experiment.py": ("ctc", "--name", "portability-check"),
            "analyze_syllables.py": ("--name", "portability-check", "--models", "missing"),
            "rank_candidates.py": ("--name", "portability-check", "--models", "missing"),
            "calibrate_speaker.py": ("--name", "portability-check", "--model", "missing"),
        }
        for script, args in cases.items():
            with self.subTest(script=script):
                result = self.run_script(script, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--cache", result.stderr)
                self.assertIn("--table", result.stderr)
                self.assertIn("required", result.stderr)


if __name__ == "__main__":
    unittest.main()
