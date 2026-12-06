"""GitHub #5266: vision_policy, absolute engine reader path, and text-only fallback on reader failure."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import server  # noqa: E402
from serve.server_parts import engines, http_api  # noqa: E402


def reporter_config() -> dict:
    return {
        "exe": "component:strata-engine",
        "arch": "qwen3.8-flash-next",
        "backend": "cuda",
        "model_name": "qwen3.8-flash-next-iq3_s",
        "ui_vision_enabled": False,
        "args": ["--pack", "C:/Strata/packs/iq3_s", "--native", "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf",
                 "--vision", "--vram-reserve-mib", "700", "--max-context", "32768"],
        "vision": {"exe": "C:/Strata/components/engine/0.1.55-cuda13/strata-vision.exe",
                   "mmproj": "C:/Strata/models/IQ3_S/mmproj-BF16.gguf",
                   "model": "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf", "gpu": True, "max_tokens": 1024},
    }


class ReadPicturesBox(unittest.TestCase):
    def test_off_means_no_vision_flag_and_no_reader(self):
        cfg = reporter_config()
        lines: list = []
        out = http_api.vision_policy(cfg, say=lines.append)
        self.assertNotIn("vision", out)
        self.assertNotIn("--vision", out["args"])
        self.assertEqual(out["args"], ["--pack", "C:/Strata/packs/iq3_s", "--native", "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf",
                                       "--vram-reserve-mib", "700", "--max-context", "32768"])
        self.assertIn("vision", cfg)
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(len(lines), 1)
        self.assertIn("Read pictures is off", lines[0])

    def test_a_vision_file_and_the_tuning_flags_go_too(self):
        self.assertEqual(http_api.strip_vision_flags(["--model", "m", "--vision", "C:/m/Vision.strata", "--vision-device", "cpu", "--vision-max-pixels", "1000000", "--spec", "2"]),
                         ["--model", "m", "--spec", "2"])
        self.assertEqual(http_api.strip_vision_flags(["--vision", "--spec", "2"]), ["--spec", "2"])
        self.assertEqual(http_api.strip_vision_flags(["--x", "1"]), ["--x", "1"])

    def test_on_absent_or_a_config_without_pictures_is_untouched(self):
        for flag in (True, None):
            cfg = reporter_config()
            if flag is None:
                cfg.pop("ui_vision_enabled")
            else:
                cfg["ui_vision_enabled"] = True
            self.assertIs(http_api.vision_policy(cfg, say=lambda line: None), cfg)
        plain = {"ui_vision_enabled": False, "args": ["--native", "m"]}
        self.assertIs(http_api.vision_policy(plain, say=lambda line: None), plain)

    def test_main_applies_it_before_the_engine_arguments_are_made(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertRegex(text, r"cfg = vision_policy\(apply_vision_defaults\(with_component_engine\(cfg\)\)\)")


class ReaderFromTheEngineInUse(unittest.TestCase):
    def test_an_absolute_engine_path_gets_the_reader_of_its_own_package(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "engine"
            old, new = engine / "0.1.55-cuda13", engine / "0.1.73-cuda13"
            for folder in (old, new):
                folder.mkdir(parents=True)
                (folder / "strata-vision.exe").write_bytes(b"r")
                (folder / "strata.exe").write_bytes(b"e")
            cfg = {"exe": str(new / "strata.exe"), "vision": {"exe": str(old / "strata-vision.exe"), "mmproj": "m", "model": "x", "gpu": True}}
            out = http_api.with_component_engine(cfg)
            self.assertEqual(Path(out["vision"]["exe"]), new / "strata-vision.exe")
            self.assertEqual(cfg["vision"]["exe"], str(old / "strata-vision.exe"))
            same = {"exe": str(new / "strata.exe"), "vision": {"exe": str(new / "strata-vision.exe")}}
            self.assertIs(http_api.with_component_engine(same), same)


class ReaderThatDoesNotStart(unittest.TestCase):
    def test_the_engine_goes_on_text_only_with_one_plain_line(self):
        cfg = {"args": ["--native", "m", "--vision", "--vram-reserve-mib", "700"], "vision": {"exe": "x"}, "ui_vision_enabled": True}
        lines: list = []
        error = RuntimeError("the vision encoder did not start: exit code 0xC0000005")
        out = http_api.text_only_after_reader_failure(cfg, error, say=lines.append)
        self.assertNotIn("vision", out)
        self.assertEqual(out["args"], ["--native", "m", "--vram-reserve-mib", "700"])
        self.assertEqual(len(lines), 1)
        self.assertIn("answers text only", lines[0])
        self.assertIn("0xC0000005", lines[0])
        self.assertIn("vision", cfg)

    def test_main_wraps_the_reader_start_so_a_failure_never_stops_the_engine(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertRegex(text, r"vision = Vision\(vcfg,[^\n]*\n[^\n]*lazy=lazy\)\n\s+except \(RuntimeError, OSError\) as e:[^\n]*\n\s+cfg = text_only_after_reader_failure\(cfg, e\)\n\s+vision = None")


class LogOfTheReader(unittest.TestCase):
    def test_an_integer_descriptor_is_never_opened_as_a_path(self):
        class WithFd:
            name = 3
        self.assertEqual(engines.vision_log_size(WithFd()), 0)
        self.assertEqual(engines.vision_log_tail(WithFd()), "")


if __name__ == "__main__":
    unittest.main()
