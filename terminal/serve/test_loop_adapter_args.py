"""Unit tests for opt-in --loop-adapter / --loop-passes config and CLI pass-through."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(SERVE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import server  # noqa: E402


class LoopAdapterArgsTest(unittest.TestCase):
    def test_noop_without_loop_settings(self) -> None:
        cfg = {"args": ["--native", "m.gguf", "--spec", "4"], "cwd": "/tmp"}
        out = server.loop_adapter_args(cfg, cfg["args"])
        self.assertEqual(out, ["--native", "m.gguf", "--spec", "4"])

    def test_appends_absolute_and_passes(self) -> None:
        cfg = {
            "args": ["--native", "m.gguf"],
            "cwd": "/workspace",
            "loop_adapter": "/data/loop/loop_adapter_mlx.safetensors",
            "loop_passes": 3,
        }
        out = server.loop_adapter_args(cfg, cfg["args"])
        self.assertEqual(
            out,
            [
                "--native",
                "m.gguf",
                "--loop-adapter",
                "/data/loop/loop_adapter_mlx.safetensors",
                "--loop-passes",
                "3",
            ],
        )

    def test_resolves_relative_path_against_cwd(self) -> None:
        cfg = {
            "args": ["--native", "m.gguf"],
            "cwd": "/home/john/Strata",
            "loop_adapter": "adapters/loop.safetensors",
        }
        out = server.loop_adapter_args(cfg, cfg["args"])
        self.assertEqual(
            out,
            [
                "--native",
                "m.gguf",
                "--loop-adapter",
                os.path.abspath("/home/john/Strata/adapters/loop.safetensors"),
            ],
        )

    def test_does_not_duplicate_existing_flags(self) -> None:
        cfg = {
            "args": ["--native", "m.gguf", "--loop-adapter", "/already/set.safetensors", "--loop-passes", "2"],
            "loop_adapter": "/other/path.safetensors",
            "loop_passes": 3,
        }
        out = server.loop_adapter_args(cfg, cfg["args"])
        self.assertEqual(out, cfg["args"])

    def test_passes_allowed_when_adapter_is_in_args(self) -> None:
        cfg = {"args": ["--loop-adapter", "/a.safetensors"], "loop_passes": 2}
        out = server.loop_adapter_args(cfg, cfg["args"])
        self.assertEqual(out, ["--loop-adapter", "/a.safetensors", "--loop-passes", "2"])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            server.loop_adapter_args({"loop_adapter": ""}, [])
        with self.assertRaises(ValueError):
            server.loop_adapter_args({"loop_adapter": 123}, [])
        with self.assertRaises(ValueError):
            server.loop_adapter_args({"loop_passes": 3}, [])
        with self.assertRaises(ValueError):
            server.loop_adapter_args({"loop_adapter": "/a.safetensors", "loop_passes": 0}, [])
        with self.assertRaises(ValueError):
            server.loop_adapter_args({"loop_adapter": "/a.safetensors", "loop_passes": True}, [])

    def test_engine_args_passthrough(self) -> None:
        cfg = {
            "exe": "/nonexistent/strata-split-qwen4-35b-2",
            "cwd": "/home/john/Strata",
            "args": ["--native", "m.gguf", "--mtp", "nextn", "--spec", "4"],
            "draft_costs": False,
            "loop_adapter": "/data/loop.safetensors",
            "loop_passes": 3,
        }
        out = server.engine_args(cfg, announce=False)
        self.assertIn("--loop-adapter", out)
        self.assertEqual(out[out.index("--loop-adapter") + 1], "/data/loop.safetensors")
        self.assertIn("--loop-passes", out)
        self.assertEqual(out[out.index("--loop-passes") + 1], "3")

    def test_strip_cli_flag(self) -> None:
        args = ["--native", "m.gguf", "--loop-adapter", "/old.st", "--loop-passes=2", "--spec", "4"]
        stripped = server._strip_cli_flag(args, "--loop-adapter")
        stripped = server._strip_cli_flag(stripped, "--loop-passes")
        self.assertEqual(stripped, ["--native", "m.gguf", "--spec", "4"])


if __name__ == "__main__":
    unittest.main()
