import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


HAS_DEPS = all(importlib.util.find_spec(name) for name in ("pandas", "pyspark"))
if HAS_DEPS:
    from stream.stream_score import stream_threshold, threshold_value


@unittest.skipUnless(HAS_DEPS, "stream dependencies are not installed")
class StreamThresholdTests(unittest.TestCase):
    def test_override_does_not_change_saved_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cost_summary.json"
            path.write_text(json.dumps({"best_threshold": 0.04}))
            self.assertEqual(stream_threshold(path, 0.12), 0.12)
            self.assertEqual(stream_threshold(path, 0), 0)
            self.assertEqual(stream_threshold(path, None), 0.04)
            self.assertEqual(json.loads(path.read_text())["best_threshold"], 0.04)

    def test_invalid_thresholds_are_rejected(self):
        for value in ("-0.1", "1.1", "nan", "not-a-number"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                threshold_value(value)


if __name__ == "__main__":
    unittest.main()
