"""Test the actual Stream class without loading a checkpoint or claiming GPU timings."""
import ast
from pathlib import Path
import threading
import time
import unittest

source = ast.parse(Path(__file__).with_name("bev-serve.py").read_text(encoding="utf-8"))
stream_ast = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Stream")
scope = {"threading": threading, "time": time}
exec(compile(ast.Module(body=[stream_ast], type_ignores=[]), "bev-serve.py:Stream", "exec"), scope)
Stream = scope["Stream"]


class SchedulingTests(unittest.TestCase):
    def test_cooldown_takes_latest_arrival(self):
        stream = Stream()
        stream.push("old")
        deadline = time.perf_counter() + 0.10
        result = []
        worker = threading.Thread(target=lambda: result.append((stream.take(deadline), time.perf_counter())), daemon=True)
        worker.start()
        time.sleep(0.02)
        stream.push("new")
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result[0][0], "new")
        self.assertGreaterEqual(result[0][1], deadline)
        self.assertEqual(stream.dropped, 1)
        self.assertIsNone(stream.slot)

    def test_empty_slot_waits_for_input(self):
        stream = Stream()
        result = []
        worker = threading.Thread(target=lambda: result.append(stream.take()), daemon=True)
        worker.start()
        time.sleep(0.02)
        self.assertEqual(result, [])
        stream.push("first")
        worker.join(timeout=1)
        self.assertEqual(result, ["first"])

    def test_uncapped_slot_is_immediate_and_bounded(self):
        stream = Stream()
        for i in range(100):
            stream.push(i)
        self.assertEqual(stream.dropped, 99)
        self.assertEqual(stream.take(), 99)
        self.assertIsNone(stream.slot)


if __name__ == "__main__":
    unittest.main()
