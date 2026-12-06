"""Unit tests for Qwen4 serve hardening backports (9fba4053a, 2bdd134a2, 7132dafee)."""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(SERVE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import server  # noqa: E402


class LoopAndMtpOffTest(unittest.TestCase):
    def test_loop_false_strips_stale_loop_flags(self) -> None:
        args = ["--native", "m.gguf", "--loop-adapter", "/old/loop.safetensors", "--loop-passes", "2", "--loop-coda", "compact", "--loop-direct-t1", "--spec", "4"]
        for key in ({"loop": False}, {"loop": "off"}, {"loop_adapter": False}, {"qwen4_loop": False}, {"qwen4_loop": "off"}):
            out = server.loop_adapter_args(key, args)
            self.assertEqual(out, ["--native", "m.gguf", "--spec", "4"])

    def test_qwen4_mtp_mode_off_strips_draft_flags(self) -> None:
        cfg = {
            "exe": "/nonexistent/strata",
            "arch": "qwen4exp",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "draft_costs": False,
            "qwen4_mtp_mode": "off",
            "args": ["--native", "m.gguf", "--mtp", "nextn", "--spec", "4", "--spec-min-p", "0.2"],
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = server.engine_args(cfg, announce=True)
        self.assertNotIn("--mtp", out)
        self.assertNotIn("--spec-min-p", out)
        self.assertIn("--spec", out)

    def test_qwen4_mtp_mode_off_split_engine_keeps_mtp_and_sets_spec_zero(self) -> None:
        cfg = {
            "exe": "/nonexistent/strata-split-qwen4-35b-2",
            "arch": "qwen4exp",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "draft_costs": False,
            "qwen4_mtp_mode": "off",
            "args": ["--native", "m.gguf", "--mtp", "nextn", "--spec", "4", "--spec-min-p", "0.2"],
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = server.engine_args(cfg, announce=True)
        self.assertIn("--mtp", out)
        self.assertNotIn("--spec-min-p", out)
        self.assertEqual(out[out.index("--spec") + 1], "0")


class Qwen4GgufBareVisionTest(unittest.TestCase):
    def test_gguf_strips_positional_vision_shard_keeps_switch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mmproj = Path(td) / "mmproj-BF16.gguf"
            mmproj.write_bytes(b"GGUF")
            cfg = {
                "exe": "/nonexistent/strata",
                "arch": "qwen4exp",
                "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "draft_costs": False,
                "args": ["--native", "trunk.gguf", "--ple-gguf", "ple.gguf", "--vision", "/m/Qwen4-35B-A3B-Vision.strata", "--max-context", "32768"],
                "vision": {"exe": "strata-vision", "mmproj": str(mmproj)},
            }
            out = server.engine_args(cfg, announce=False)
            self.assertIn("--vision", out)
            self.assertNotIn("/m/Qwen4-35B-A3B-Vision.strata", out)
            self.assertEqual(out[out.index("--vision") + 1], "--max-context")

    def test_bare_vision_helper_handles_edges(self) -> None:
        self.assertEqual(server.bare_vision_args(["--a", "--vision", "p.strata", "--b"]), ["--a", "--vision", "--b"])
        self.assertEqual(server.bare_vision_args(["--vision", "--b"]), ["--vision", "--b"])
        self.assertEqual(server.bare_vision_args(["--b", "--vision"]), ["--b", "--vision"])


class Qwen4MissingPreparedFilesTest(unittest.TestCase):
    def test_missing_mmproj_strips_vision_and_announces(self) -> None:
        cfg = {
            "exe": "/nonexistent/strata",
            "arch": "qwen4exp",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "draft_costs": False,
            "args": ["--native", "trunk.gguf", "--vision", "--spec", "4"],
            "vision": {"exe": "strata-vision", "mmproj": "/nonexistent/missing-mmproj.gguf"},
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = server.engine_args(cfg, announce=True)
        self.assertNotIn("--vision", out)
        self.assertIn("missing-mmproj.gguf", buf.getvalue())

    def test_required_files_missing_checks_absolute_paths_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ok_file = Path(td) / "trunk.gguf"
            ok_file.write_bytes(b"ok")
            missing_ple = str(Path(td) / "missing-ple.gguf")
            missing_pack = str(Path(td) / "missing-pack")
            args = ["--native", str(ok_file), "--ple-gguf", missing_ple, "--pack", missing_pack, "--model", "relative.gguf"]
            self.assertEqual(server.qwen4_required_files_missing(args), [missing_ple, missing_pack])

    def test_engine_args_announces_missing_required_files(self) -> None:
        cfg = {
            "exe": "/nonexistent/strata",
            "arch": "qwen4exp",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "draft_costs": False,
            "args": ["--native", "/nonexistent/missing-trunk.gguf", "--spec", "4"],
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            server.engine_args(cfg, announce=True)
        self.assertIn("/nonexistent/missing-trunk.gguf", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
