"""Unit tests for Muse-Glimmer-1.5 serve dialect."""
import unittest
from serve import glimmer_dialect as gd


class TestGlimmerDialect(unittest.TestCase):
    def test_template_detection(self):
        tpl = "{%- set reasoning_effort = reasoning_effort | default('xhigh') -%}<|thought|>"
        self.assertTrue(gd.is_glimmer_template(tpl))
        self.assertFalse(gd.is_glimmer_template("[MODEL_SETTINGS][INST]reasoning_effort"))

    def test_effort_mapping(self):
        self.assertEqual(gd.effort_kwargs(None), {"reasoning_effort": "xhigh"})
        self.assertEqual(gd.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        self.assertEqual(gd.effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(gd.effort_kwargs(False), {"reasoning_effort": "low"})
        self.assertEqual(gd.template_kwargs({"enable_thinking": False}), {"reasoning_effort": "low"})

    def test_streaming_thought_tags(self):
        d = gd.GlimmerDialect()
        chunks = ["<|tho", "ught|>step 1", " step 2<|end_", "thought|>Final answer!"]
        r_all, c_all = [], []
        for ch in chunks:
            r, c = d.feed(ch)
            r_all.append(r)
            c_all.append(c)
        r, c = d.flush()
        r_all.append(r)
        c_all.append(c)
        self.assertEqual("".join(r_all), "step 1 step 2")
        self.assertEqual("".join(c_all), "Final answer!")


if __name__ == "__main__":
    unittest.main()
