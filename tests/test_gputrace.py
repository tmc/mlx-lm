# Copyright © 2026 Apple Inc.

import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx


if not hasattr(mx, "new_thread_local_stream"):
    mx.new_thread_local_stream = lambda device=None: mx.default_stream(
        device or mx.default_device()
    )

generate = importlib.import_module("mlx_lm.generate")


class TestGPUTrace(unittest.TestCase):

    def test_filename_generation(self):
        cases = [
            (
                generate.TraceConfig(start="loading"),
                ("loading", None, "end", None),
                "/tmp/mlx_lm.generate_loading_to_end.gputrace",
            ),
            (
                generate.TraceConfig(start="prefill"),
                ("prefill", None, "end", None),
                "/tmp/mlx_lm.generate_prefill_to_end.gputrace",
            ),
            (
                generate.TraceConfig(start="prefill", end="5"),
                ("prefill", None, "token", 5),
                "/tmp/mlx_lm.generate_prefill_to_5.gputrace",
            ),
            (
                generate.TraceConfig(start="5", end="10"),
                ("token", 5, "token", 10),
                "/tmp/mlx_lm.generate_tokens_5_to_10.gputrace",
            ),
            (
                generate.TraceConfig(prefix="/tmp/my_trace", start="5", end="10"),
                ("token", 5, "token", 10),
                "/tmp/my_trace_tokens_5_to_10.gputrace",
            ),
        ]
        for config, args, want in cases:
            with self.subTest(want=want):
                self.assertEqual(config.get_filename(*args), want)

    def test_cleanup_gputrace_removes_file_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "trace.gputrace"
            trace_file.touch()
            generate.cleanup_gputrace(str(trace_file))
            self.assertFalse(trace_file.exists())

            trace_dir = Path(tmp) / "trace_dir.gputrace"
            trace_dir.mkdir()
            (trace_dir / "dummy.txt").touch()
            generate.cleanup_gputrace(str(trace_dir))
            self.assertFalse(trace_dir.exists())

    def test_trace_runtime_state_is_not_stored_on_config(self):
        config = generate.TraceConfig(start="prefill")
        state = generate.TraceState(config)
        state.traced_tokens = 2
        state.trace_overhead = 0.1

        self.assertIs(state.config, config)
        self.assertFalse(hasattr(config, "traced_tokens"))
        self.assertFalse(hasattr(config, "trace_overhead"))

    def test_trace_state_start_failure_resets_state(self):
        state = generate.TraceState(generate.TraceConfig(start="prefill"))
        with patch.object(generate.mx.metal, "is_available", return_value=True):
            with patch.object(
                generate.mx.metal,
                "start_capture",
                side_effect=RuntimeError("capture failed"),
            ):
                state.start_capture("/tmp/test_trace.gputrace")

        self.assertFalse(state.active_capture)
        self.assertIsNone(state.current_file)
        self.assertIsNone(state.trace_start_time)

    def test_trace_state_stop_failure_resets_state(self):
        state = generate.TraceState(generate.TraceConfig(start="prefill"))
        state.active_capture = True
        state.current_file = "/tmp/test_trace.gputrace"
        state.trace_start_time = 1.0

        with patch.object(generate.mx.metal, "is_available", return_value=True):
            with patch.object(
                generate.mx.metal,
                "stop_capture",
                side_effect=RuntimeError("capture failed"),
            ):
                state.stop_capture()

        self.assertFalse(state.active_capture)
        self.assertIsNone(state.current_file)
        self.assertIsNone(state.trace_start_time)


if __name__ == "__main__":
    unittest.main()
