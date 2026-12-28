"""CPU-only regression for opt-in reasoning recovery: python -m unittest serve.test_reasoning_loop_recovery."""
import contextlib
import io
import threading
import unittest
from serve import frontend
from serve.server import (HOLD_KEY, Service, ByteTokenizer, MockEngine, HIGH_EFFORT,
                          reasoning_repeat_coverage, focused_recovery_prompt)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []
        self.sampling_objects = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(self.loop), .9)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_user_instruction_is_never_rewritten(self):
        ids = self.tok.encode('<|im_start|>user\n' + HIGH_EFFORT, parse_special=True)
        self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

    def test_preserves_task_and_exact_generated_tokens(self):
        generated = self.tok.encode('中文 partially checked code', parse_special=False)
        prompt = focused_recovery_prompt(self.tok, self.ids, generated)
        self.assertEqual(prompt[-len(generated):], generated)
        self.assertIn('Solve this unchanged task', self.tok.decode(prompt))
        self.assertNotIn('</think>', self.tok.decode(prompt))

    def run_case(self, enabled):
        engine = RecordingEngine(self.tok, [self.loop,
            'I have verified the solution.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = enabled
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        return engine, events

    def test_old_explicit_sampler_recovers_without_mutating_request(self):
        engine = RecordingEngine(self.tok, [self.loop,
            'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        request = {'temperature': .2, 'presence_penalty': 0, 'top_p': .95, 'top_k': 64, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[1]['top_k'], 64)      # a client's top_k and top_p are never touched
        self.assertEqual(engine.sampling_calls[1]['top_p'], .95)
        self.assertEqual(engine.sampling_calls[1]['seed'], request['seed'])
        self.assertEqual(request['temperature'], .2)
        self.assertEqual(request['presence_penalty'], 0)

    def test_frozen_cohort_sampler_is_unchanged_during_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 1.5, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, sampler, threading.Event()))
        self.assertEqual(len(engine.sampling_objects), 2)
        self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
        self.assertIs(engine.sampling_objects[1], sampler)

    def test_a_lower_top_p_and_top_k_are_never_raised_or_lowered(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "recover"
        list(service.run(self.ids, True, [], 40000, {'temperature': 0, 'top_p': .5, 'top_k': 5}, threading.Event()))
        self.assertEqual((engine.sampling_calls[1]['top_p'], engine.sampling_calls[1]['top_k']), (.5, 5))
        self.assertEqual((engine.sampling_calls[1]['temperature'], engine.sampling_calls[1]['presence_penalty']), (1.0, 1.5))

    def test_the_splice_keeps_a_literal_think_tag_as_text(self):
        """#537: the prompt is spliced as token ids, never decoded and encoded again."""
        from serve.frontend import THINK_TAGS
        head = '<|im_start|>system\n' + HIGH_EFFORT
        marked = self.tok.encode(head + '<|im_end|>\n<|im_start|>user\nquote ' + THINK_TAGS['</think>'] +
                                 ' please<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        spliced = focused_recovery_prompt(self.tok, marked, [])
        tail = marked[len(self.tok.encode(head, parse_special=True)):]
        self.assertEqual(spliced[-len(tail):], tail)             # everything after the sentence is the same ids
        self.assertNotEqual(spliced, marked)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine = RecordingEngine(self.tok, ['9^104 = ' + '58747693387' * 3000])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 5000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_disabled_is_one_pass(self):
        engine, events = self.run_case(False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_default_single_token_guard_does_not_detect_passage_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(service.repeat_stop_tokens, 256)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertFalse(any(e.kind == 'content' for kind, e in events if kind == 'event'))

    def test_recovery_is_once_and_never_extends_output_limit(self):
        engine = RecordingEngine(self.tok, [self.loop, self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_repeated_final_text_does_not_change_sampler_or_prompt(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_missing_native_high_hint_skips_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        ids = self.tok.encode('<|im_start|>user\nTask<|im_end|>\n', parse_special=True)
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Unused'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nAnswer.'])
        engine.batch = 2
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], .25)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})

    def test_natural_answer_with_shared_budget_and_preserved_prefix(self):
        engine, events = self.run_case(True)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        head_size = len(focused_recovery_prompt(self.tok, self.ids, []))
        retained = engine.calls[1][0][head_size:]
        self.assertEqual(retained, self.tok.encode(self.loop)[:len(retained)])
        self.assertEqual(engine.calls[1][1], 40000 - len(retained))
        self.assertNotIn('</think>', self.tok.decode(engine.calls[1][0]))


class NemochonkTokenizer(Tokenizer):
    SPECIALS = ['</s>', '[THINK]', '[/THINK]', '[TOOL_CALLS]', '[ARGS]']


class HoldEngine(RecordingEngine):
    """Ends a reply at GEN hold=N:ID as the engine does, and says so in `last`."""
    can_hold = nemochonk_engine = split_engine = True

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        left, end = (sampling or {}).get(HOLD_KEY) or (None, None)
        self.last = {'finish': 'stop'}
        for t in super().generate(ids, max_new, sampling, cancel, **kwargs):
            yield t
            left = None if left is None or t == end else left - 1
            if left == 0:
                self.last = {'finish': 'hold'}
                return


class NemochonkReasoning(unittest.TestCase):
    """The parser reports NemoChonk's thinking as `reasoning_now`; its `state` stays "content"."""

    def setUp(self):
        self.tok = NemochonkTokenizer()
        self.ids = self.tok.encode('Solve this task', parse_special=False)
        self.loop = '[THINK]' + 'Need maybe Agent support agent seven b. ' * 700
        self.addCleanup(frontend.use_family, frontend._FAMILY)

    def run_reply(self, scripts, max_new=40000, sampling=None, engine=RecordingEngine, force=None, **settings):
        engine = engine(self.tok, scripts)
        service = Service(engine, self.tok, None)
        service.set_family('nemochonk')
        service.parser_cls = frontend.NemochonkOutputParser
        service.stop_ids = {256}
        service.answer_room = False
        for k, v in settings.items():
            setattr(service, k, v)
        events = list(service.run(self.ids, True, [], max_new, sampling or {}, threading.Event(), force=force))
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        return engine, [self.tok.decode(c[0]) for c in engine.calls], events[-1][1], content

    def test_stop_mode_ends_a_loop(self):
        _, prompts, done, _ = self.run_reply([self.loop], reasoning_loop_recovery='stop')
        self.assertEqual((len(prompts), done['finish']), (1, 'length'))
        self.assertLess(done['completion_tokens'], 20000)

    def test_a_spent_budget_wins_over_the_loop_check(self):
        # both are due at token 2560: the budget gets an answer, the loop check would end the reply without one
        _, prompts, done, content = self.run_reply([self.loop, 'Final answer.</s>'], reasoning_loop_recovery='stop', reasoning_budget_tokens=2560)
        self.assertEqual((len(prompts), done['finish'], content), (2, 'stop', 'Final answer.'))
        self.assertTrue(prompts[1].endswith('[/THINK]'))

    def test_a_reply_that_ends_in_its_thinking_is_closed_in_the_models_spelling(self):
        _, prompts, done, content = self.run_reply(['[THINK]Partial thought</s>', 'Direct answer.</s>'], reasoning_close_retry=True)
        self.assertEqual((len(prompts), done['finish'], content), (2, 'stop', 'Direct answer.'))
        self.assertTrue(prompts[1].endswith('Partial thought\n[/THINK]'), prompts[1])

    def test_the_log_says_that_max_tokens_ended_the_thinking(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.run_reply(['[THINK]' + 'still thinking ' * 30], max_new=64)
        self.assertIn('reached max tokens while still thinking', out.getvalue())

    def test_a_forced_call_is_opened_when_only_the_short_wrap_up_fits(self):
        _, prompts, _, _ = self.run_reply(['[THINK]' + 'hm ' * 200, '{}</s>'], max_new=100, sampling={'reasoning_budget_tokens': 60}, force='[TOOL_CALLS]f[ARGS]')
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith('[/THINK][TOOL_CALLS]f[ARGS]'), prompts[1][-60:])
        self.assertNotIn('long enough', prompts[1])

    def test_a_forced_call_follows_the_thinking_without_a_blank_line(self):
        _, prompts, _, _ = self.run_reply(['[THINK]hm[/THINK]Text</s>', '{}</s>'], force='[TOOL_CALLS]f[ARGS]')
        self.assertTrue(prompts[1].endswith('[/THINK][TOOL_CALLS]f[ARGS]'), prompts[1][-60:])

    def test_the_engine_holds_at_the_budget(self):
        engine, prompts, done, content = self.run_reply(['[THINK]' + 'a' * 300, 'Answer.</s>'], sampling={'reasoning_budget_tokens': 100}, engine=HoldEngine)
        self.assertEqual(engine.sampling_calls[0][HOLD_KEY], (100, self.tok.encode('[/THINK]', parse_special=True)[0]))
        self.assertNotIn(HOLD_KEY, engine.sampling_calls[1])
        self.assertEqual((len(prompts), done['finish'], content), (2, 'stop', 'Answer.'))
        # the second prompt goes on from exactly what the engine wrote
        self.assertTrue(prompts[1].startswith('Solve this task[THINK]' + 'a' * 99 + '\n\nI have thought'), prompts[1][:140])


if __name__ == '__main__':
    unittest.main()
