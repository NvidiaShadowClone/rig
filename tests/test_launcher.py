"""Blender selection and stuck-job handling. No Blender needed."""
import os, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autorig


class FindBlenderTests(unittest.TestCase):
    def pick(self, *versions):
        with tempfile.TemporaryDirectory() as d:
            for name in versions:
                p = Path(d) / "Blender Foundation" / ("Blender " + name)
                p.mkdir(parents=True)
                (p / "blender.exe").touch()
            env = {"ProgramFiles": d, "ProgramFiles(x86)": "", "LOCALAPPDATA": ""}
            with patch.dict(os.environ, env), patch.object(autorig.sys, "platform", "win32"), \
                    patch.object(autorig.shutil, "which", return_value=None):
                os.environ.pop("BLENDER_PATH", None)
                found = autorig.find_blender()
            return Path(found).parent.name.removeprefix("Blender ")

    def test_tested_version_beats_newer_ones(self):
        self.assertEqual(self.pick("4.3", "4.5", "5.0"), "4.3")

    def test_same_major_version_beats_a_newer_major(self):
        self.assertEqual(self.pick("4.2", "4.5", "5.0"), "4.5")

    def test_versions_compare_as_numbers(self):
        self.assertEqual(self.pick("5.2", "5.10"), "5.10")


class TimeoutTests(unittest.TestCase):
    def run_script(self, code, **kw):
        with tempfile.TemporaryDirectory() as d, \
                patch.object(autorig, "command", return_value=[sys.executable, "-c", code]):
            started = time.monotonic()
            dest, data = autorig.run_job("blender", Path("hero.glb"), Path(d), ["glb"], emit=lambda s: None, **kw)
            return data, time.monotonic() - started

    def test_stuck_job_is_stopped_and_explained(self):
        data, seconds = self.run_script("import time; print('AUTORIG | Importing', flush=True); time.sleep(20)", timeout=1)
        self.assertLess(seconds, 10)
        self.assertEqual(data["status"], "FAIL")
        self.assertIn("time limit", data["error"])

    def test_quick_failure_is_not_called_a_timeout(self):
        data, _ = self.run_script("raise SystemExit(2)", timeout=15)
        self.assertNotIn("time limit", data["error"])

    def test_output_pipe_is_closed(self):
        started = []
        self.run_script("print('AUTORIG | Importing')", timeout=15, on_process=started.append)
        self.assertTrue(started[0].stdout.closed)


if __name__ == "__main__":
    unittest.main()
