"""The sampling keys a NemoChonk request reaches the engine with (serve/server.py), read from the GEN line itself."""
import io
import queue
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S  # noqa: E402


class _Stdin(io.StringIO):
    """Keeps what was written and answers each GEN with an empty reply."""

    def __init__(self, lines):
        super().__init__()
        self.sent, self._lines = [], lines

    def write(self, s):
        self.sent.append(s)
        if s.startswith("GEN"):
            self._lines.put("DONE 0 1 1.0 0.0 length 0 0\n")
        return len(s)


class _Proc:
    def __init__(self, lines):
        self.stdin = _Stdin(lines)

    def poll(self):
        return None


def gen_line(sampling, *, nemochonk):
    eng = S.StrataEngine.__new__(S.StrataEngine)
    eng.lines = queue.Queue()
    eng.proc = _Proc(eng.lines)
    eng.nemochonk_engine, eng.split_engine, eng.batch, eng.gen = nemochonk, True, 0, 1
    eng.info, eng.alive = {}, lambda: True
    list(eng.generate([1, 2, 3], 4, sampling, threading.Event()))
    return next(s for s in eng.proc.stdin.sent if s.startswith("GEN"))


class NemochonkSamplingKeys(unittest.TestCase):
    def test_top_k_off_and_wide_reach_the_engine_as_asked(self):
        self.assertIn(" top_k=0 ", gen_line({"temperature": 0.7, "top_k": 0}, nemochonk=True))
        self.assertIn(" top_k=200 ", gen_line({"temperature": 0.7, "top_k": 200}, nemochonk=True))

    def test_min_p_off_overrides_the_engine_default(self):
        self.assertIn(" min_p=0.0 ", gen_line({"temperature": 0.7, "min_p": 0}, nemochonk=True))

    def test_other_engines_get_the_same_line_as_before(self):
        self.assertEqual("GEN 4 temperature=0.7 top_k=64 1,2,3\n",
                         gen_line({"temperature": 0.7, "top_k": 0, "min_p": 0}, nemochonk=False))


if __name__ == "__main__":
    unittest.main()
