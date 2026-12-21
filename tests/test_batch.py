"""Run with python -m unittest discover -s tests. No GPU or weights required."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import batch_canonicalize as batch


def export(source, dest):
    for name in (f"canonical{source.suffix}", "selected_view.png", "pose.json"):
        (dest / name).write_text("ok")


class BatchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "results"
        self.config = self.root / "settings.yaml"
        self.config.write_text("seed: 1")
        self.args = ["--input_dir", str(self.root), "--output_dir", str(self.output),
                     "--config", str(self.config), "--checkpoint_dir", str(self.root)]
        fake = patch.object(batch, "build_runner")
        self.build = fake.start()
        self.addCleanup(fake.stop)
        self.process = self.build.return_value
        self.process.side_effect = export

    def invoke(self, *args):
        self.stdout = io.StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(io.StringIO()):
            return batch.main(self.args + list(args))

    def test_nested_inputs_reuse_and_resume(self):
        (self.root / "nested").mkdir()
        for name in ("a.glb", "a.ply", "nested/a.glb", "b.PCD", "ignore.jpg"):
            (self.root / name).touch()
        self.assertEqual(self.invoke(), 0)
        self.build.assert_called_once()
        self.assertEqual(self.process.call_count, 4)
        self.assertTrue((self.output / "nested/a.glb/canonical.glb").is_file())
        self.assertTrue((self.output / "a.ply/canonical.ply").is_file())
        self.assertEqual(self.invoke(), 0)
        self.build.assert_called_once()
        (self.output / "a.glb/pose.json").write_text("")
        (self.root / "a.ply").write_text("changed")
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.process.call_count, 6)
        self.assertEqual(self.invoke("--num_views", "3"), 0)
        self.assertEqual(self.process.call_count, 10)
        self.assertEqual(self.invoke("--num_views", "3", "--overwrite"), 0)
        self.assertEqual(self.process.call_count, 14)

    def test_retry_failed_only(self):
        def fail_first(source, dest):
            if source.name == "a.ply":
                (dest / "pose.json").touch()
                raise ValueError("invalid points")
            export(source, dest)

        (self.root / "a.ply").touch()
        (self.root / "b.glb").touch()
        self.process.side_effect = fail_first
        self.assertEqual(self.invoke(), 1)
        self.assertFalse((self.output / "a.ply/pose.json").exists())
        self.assertTrue((self.output / "b.glb/complete.json").exists())
        log = self.output / "failures-0.jsonl"
        self.assertEqual(json.loads(log.read_text())["input"], "a.ply")
        self.process.side_effect = export
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.process.call_count, 3)
        self.assertEqual(log.read_text(), "")

    def test_dry_run_shards(self):
        names = {f"{i}.pcd" for i in range(5)}
        for name in names:
            (self.root / name).touch()
        seen = []
        for i in range(2):
            self.assertEqual(self.invoke("--num_shards", "2", "--shard", str(i), "--dry_run"), 0)
            seen.extend(self.stdout.getvalue().splitlines()[1:])
        self.assertCountEqual(seen, names)
        self.assertFalse(self.output.exists())
        self.build.assert_not_called()

    def test_invalid_inputs(self):
        with self.assertRaises(SystemExit):
            self.invoke()
        (self.root / "a.glb").touch()
        for args in (("--output_dir", str(self.root)), ("--shard", "1"), ("--num_views", "0")):
            with self.assertRaises(SystemExit):
                self.invoke(*args)
        self.build.assert_not_called()

    def test_setup_failure_stops_the_run(self):
        (self.root / "a.ply").touch()
        self.build.side_effect = RuntimeError("missing weights")
        with self.assertRaisesRegex(RuntimeError, "missing weights"):
            self.invoke()
