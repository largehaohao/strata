"""Unit tests for Muse-Glimmer-1.5 serve dialect (official channel + legacy tags)."""
import unittest
from serve import glimmer_dialect as gd


class TestGlimmerDialect(unittest.TestCase):
    def test_template_detection(self):
        tpl_legacy = "{%- set reasoning_effort = reasoning_effort | default('xhigh') -%}<|thought|>"
        tpl_official = "<|start|>assistant\nto=self<|message|>...<|eom|><|start|>assistant\nto=user<|message|>"
        self.assertTrue(gd.is_glimmer_template(tpl_legacy))
        self.assertTrue(gd.is_glimmer_template(tpl_official))
        self.assertFalse(gd.is_glimmer_template("[MODEL_SETTINGS][INST]reasoning_effort"))

    def test_effort_mapping(self):
        self.assertEqual(gd.effort_kwargs(None), {"reasoning_effort": "xhigh", "reasoning_strength": "xhigh"})
        self.assertEqual(gd.effort_kwargs("max"), {"reasoning_effort": "xhigh", "reasoning_strength": "xhigh"})
        self.assertEqual(gd.effort_kwargs("medium"), {"reasoning_effort": "medium", "reasoning_strength": "medium"})
        self.assertEqual(gd.effort_kwargs(False), {"reasoning_effort": "low", "reasoning_strength": "low"})
        self.assertEqual(
            gd.template_kwargs({"enable_thinking": False}),
            {"reasoning_effort": "low", "reasoning_strength": "low"},
        )
        self.assertEqual(
            gd.template_kwargs({"reasoning_strength": "high"}),
            {"reasoning_effort": "high", "reasoning_strength": "high"},
        )

    def test_streaming_legacy_thought_tags(self):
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

    def test_streaming_official_glimmer15_channels(self):
        stream = (
            "\nto=self<|message|>Let me think step by step.<|eom|>"
            "<|start|>assistant\nto=commentary<|message|>Checking details...<|eom|>"
            "<|start|>assistant\nto=user<|message|>Here is the final answer.<|eot|>"
        )
        # Test char-by-char streaming to stress every tag boundary
        d = gd.GlimmerDialect()
        r_all, c_all = [], []
        for ch in stream:
            r, c = d.feed(ch)
            r_all.append(r)
            c_all.append(c)
        r, c = d.flush()
        r_all.append(r)
        c_all.append(c)
        self.assertEqual("".join(r_all), "Let me think step by step.")
        self.assertEqual("".join(c_all), "Checking details...Here is the final answer.")

    def test_streaming_official_direct_user_channel(self):
        d = gd.GlimmerDialect()
        r1, c1 = d.feed("to=user<|message|>Hello world!")
        r2, c2 = d.flush()
        self.assertEqual(r1 + r2, "")
        self.assertEqual(c1 + c2, "Hello world!")

    def test_streaming_plain_text_fallback(self):
        d = gd.GlimmerDialect()
        r1, c1 = d.feed("Just plain text without tags.")
        r2, c2 = d.flush()
        self.assertEqual(r1 + r2, "")
        self.assertEqual(c1 + c2, "Just plain text without tags.")


if __name__ == "__main__":
    unittest.main()
