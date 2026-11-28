"""Behavior tests: orchestration boundaries, memory, failure safety and API contract."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from coach import (
    AskedQuestion, Config, DemoBackend, InterviewCoach, LLMBackend, LLMError,
    LLMSettings, MemoryStore, Plan, Rating, Reflection, Scorecard,
    average_scores, sample_context, write_report,
)


class FixedBackend(DemoBackend):
    def __init__(self, score=4, more=False):
        self.score, self.more, self.calls = score, more, []

    def generate(self, task, payload, schema):
        self.calls.append(schema)
        if schema is Reflection:
            rating = Rating(score=self.score, quote=payload["answer"], reason="测试证据")
            return Reflection(scores=Scorecard(**{k: rating for k in ["technical", "structure", "evidence", "tradeoffs", "communication"]}),
                              strengths=["可解释"], gaps=["验证不足"] if self.score < 4 else [],
                              improved_answer="【待补充：真实验证结果】", practice_task="做一次对照实验", needs_followup=self.more)
        return super().generate(task, payload, schema)


class CoachTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make(self, backend=None, config=None, context=None):
        return InterviewCoach.start(context or sample_context(), backend or FixedBackend(), self.root, config or Config(topic_count=1))

    def complete(self, coach):
        while coach.next_question():
            coach.submit("这是我的实际回答，包含可验证的个人贡献。")
        return coach

    def test_strong_answers_still_receive_three_followups(self):
        coach = self.complete(self.make())
        self.assertEqual([t.followup_index for t in coach.session.turns], [0, 1, 2, 3])

    def test_weak_answers_stop_at_five_followups(self):
        coach = self.complete(self.make(FixedBackend(2, True)))
        self.assertEqual([t.followup_index for t in coach.session.turns], list(range(6)))

    def test_low_score_extends_even_if_model_says_stop(self):
        coach = self.complete(self.make(FixedBackend(2, False)))
        self.assertEqual(len(coach.session.turns), 6)

    def test_configured_cap_and_topic_progress(self):
        coach = self.complete(self.make(FixedBackend(1, True), Config(topic_count=2, max_followups=3)))
        self.assertEqual([(t.topic_index, t.followup_index) for t in coach.session.turns],
                         [(i, j) for i in range(2) for j in range(4)])

    def test_pending_question_is_not_regenerated_after_restore(self):
        backend = FixedBackend()
        coach = self.make(backend)
        coach.next_question()
        coach.submit("可验证的实际回答")
        pending = coach.next_question()
        calls = backend.calls.count(AskedQuestion)
        restored = InterviewCoach.restore(coach.checkpoint, backend)
        self.assertEqual(restored.next_question(), pending)
        self.assertEqual(backend.calls.count(AskedQuestion), calls)
        self.assertEqual(len(restored.session.turns), 1)

    def test_empty_answer_has_no_side_effect(self):
        coach = self.make()
        pending = coach.next_question()
        before = coach.checkpoint.read_bytes()
        with self.assertRaises(ValueError):
            coach.submit("   ")
        self.assertEqual(coach.checkpoint.read_bytes(), before)
        self.assertEqual(coach.next_question(), pending)
        self.assertEqual(len(coach.session.turns), 0)

    def test_failed_reflection_keeps_answer_pending(self):
        coach = self.make()
        pending = coach.next_question()
        with patch.object(coach.backend, "generate", side_effect=LLMError("模拟超时")):
            with self.assertRaises(LLMError):
                coach.submit("我的回答")
        restored = InterviewCoach.restore(coach.checkpoint, FixedBackend())
        self.assertEqual(restored.next_question(), pending)
        self.assertFalse(restored.session.turns)

    def test_corrupt_memory_is_not_overwritten(self):
        path = self.root / "memory.json"
        path.write_text("{broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.make()
        self.assertEqual(path.read_text(encoding="utf-8"), "{broken")

    def test_memory_isolates_candidate_and_role_and_prioritizes_weak_skill(self):
        coach = self.make(FixedBackend(1), Config(topic_count=2))
        self.complete(coach)
        memory = coach.memory.checklist(coach.session.context)
        self.assertEqual(len(memory), 2)
        other_person = sample_context().model_copy(update={"profile_id": "another-person"})
        other_role = sample_context().model_copy(update={"target_role": "另一个岗位"})
        self.assertFalse(coach.memory.checklist(other_person))
        self.assertFalse(coach.memory.checklist(other_role))
        # Force RAG below Python while preserving real session grouping.
        data = coach.memory.read()
        records = data.contexts[coach.session.context.key()]
        for record in records:
            if record.skill == "Python / API":
                record.score = 60
        (self.root / "memory.json").write_text(data.model_dump_json(), encoding="utf-8")
        next_coach = self.make(config=Config(topic_count=2))
        self.assertEqual(next_coach.session.plan.topics[0].skill, "RAG / 评测")

    def test_two_distinct_strong_sessions_clear_weak_topic_without_export_inflation(self):
        weak = self.complete(self.make(FixedBackend(1)))
        self.assertEqual(len(weak.memory.checklist(weak.session.context)), 1)
        strong1 = self.complete(self.make(FixedBackend(4)))
        self.assertEqual(len(strong1.memory.checklist(strong1.session.context)), 1)
        strong1.memory.record(strong1.session)
        self.assertEqual(len(strong1.memory.read().contexts[strong1.session.context.key()]), 2)
        strong2 = self.complete(self.make(FixedBackend(4)))
        self.assertFalse(strong2.memory.checklist(strong2.session.context))
        weak.memory.record(weak.session)  # Re-exporting old work must not move it to the end.
        self.assertFalse(weak.memory.checklist(weak.session.context))

    def test_report_uses_answered_turns_and_closes_session(self):
        coach = self.make(FixedBackend(4), Config(topic_count=2))
        coach.next_question()
        coach.submit("只回答一题，不把未答题记为零分。")
        report = coach.finish(self.root / "export")
        content = report.read_text(encoding="utf-8")
        self.assertIn("80.0/100", content)
        self.assertIn("提前结束", content)
        self.assertIn("1/2", content)
        self.assertIn("(radar.png)", content)
        self.assertTrue((report.parent / "radar.png").is_file())
        self.assertTrue((report.parent / "session.json").is_file())
        self.assertIsNone(coach.next_question())
        with self.assertRaises(ValueError):
            coach.submit("不能继续已结束的会话")

    def test_score_formula(self):
        coach = self.make()
        coach.next_question()
        feedback = coach.submit("引用证据")
        self.assertEqual(feedback.scores.total(), 80)
        self.assertEqual(set(average_scores(coach.session).values()), {4})

    def test_invalid_round_limits_are_rejected(self):
        for kwargs in [dict(min_followups=2), dict(max_followups=6), dict(min_followups=5, max_followups=3)]:
            with self.assertRaises(ValidationError):
                Config(**kwargs)

    def test_checkpoint_tampering_is_rejected(self):
        coach = self.make()
        coach.next_question()
        coach.submit("实际回答")
        data = json.loads(coach.checkpoint.read_text(encoding="utf-8"))
        data["turns"][0]["followup_index"] = 3
        coach.checkpoint.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "损坏"):
            InterviewCoach.restore(coach.checkpoint, FixedBackend())

    def test_demo_never_uses_network(self):
        with patch.object(httpx.Client, "post", side_effect=AssertionError("不应访问网络")):
            self.complete(self.make(DemoBackend()))

    def test_markdown_does_not_embed_answer_html(self):
        coach = self.make()
        coach.next_question()
        coach.submit('<img src="https://example.invalid/tracker"> [link](https://example.invalid)')
        content = coach.finish(self.root / "escaped").read_text(encoding="utf-8")
        self.assertNotIn('<img src=', content)
        self.assertNotIn('[link](https://', content)


class APITests(unittest.TestCase):
    def settings(self):
        return LLMSettings(api_key="synthetic-test-key", model="synthetic-model", base_url="https://example.invalid/v1")

    def client(self, handler):
        return httpx.Client(transport=httpx.MockTransport(handler))

    def response(self, text, finish="stop"):
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}]})

    def test_chat_completions_request_and_json_repair(self):
        calls = []
        def handler(request):
            calls.append(request)
            self.assertEqual(str(request.url), "https://example.invalid/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-test-key")
            body = json.loads(request.content)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            return self.response("not-json" if len(calls) == 1 else '{"text": "有效追问"}')
        with self.client(handler) as client:
            result = LLMBackend(self.settings(), client).generate("测试", {}, AskedQuestion)
        self.assertEqual(result.text, "有效追问")
        self.assertEqual(len(calls), 2)

    def test_fabricated_quote_is_rejected_and_repaired(self):
        fixture = FixedBackend().generate("", {"answer": "别的回答"}, Reflection).model_dump_json()
        with self.client(lambda _: self.response(fixture)) as client:
            with self.assertRaisesRegex(LLMError, "证据"):
                LLMBackend(self.settings(), client).generate("测试", {"answer": "当前回答"}, Reflection)

    def test_wrong_topic_count_is_rejected(self):
        plan = DemoBackend().generate("", {"context": sample_context().model_dump(), "memory": [], "topic_count": 1}, Plan)
        with self.client(lambda _: self.response(plan.model_dump_json())) as client:
            with self.assertRaises(LLMError):
                LLMBackend(self.settings(), client).generate("", {"topic_count": 2}, Plan)

    def test_authentication_error_is_not_retried_or_leaked(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(401, text="synthetic-test-key: confidential diagnostic")
        with self.client(handler) as client:
            with self.assertRaises(LLMError) as caught:
                LLMBackend(self.settings(), client).generate("测试", {}, AskedQuestion)
        self.assertEqual(len(requests), 1)
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("synthetic-test-key", str(caught.exception))
        self.assertNotIn("synthetic-test-key", repr(self.settings()))

    def test_transient_error_retried_once(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(503) if len(calls) == 1 else self.response('{"text":"恢复成功"}')
        with self.client(handler) as client, patch("coach.time.sleep"):
            self.assertEqual(LLMBackend(self.settings(), client).generate("", {}, AskedQuestion).text, "恢复成功")
        self.assertEqual(len(calls), 2)

    def test_truncated_output_is_explicit_error(self):
        with self.client(lambda _: self.response('{"text":', "length")) as client:
            with self.assertRaisesRegex(LLMError, "截断"):
                LLMBackend(self.settings(), client).generate("", {}, AskedQuestion)

    def test_remote_plaintext_and_missing_key_rejected(self):
        with self.assertRaises(ValidationError):
            LLMSettings(api_key="x", model="x", base_url="http://example.com")
        with self.assertRaises(ValidationError):
            LLMSettings(api_key="replace_with_your_key", model="x")


if __name__ == "__main__":
    unittest.main()
