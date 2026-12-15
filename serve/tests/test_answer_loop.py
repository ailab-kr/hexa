"""Opt-in limits on repeated one- and two-token text."""
from serve.tests.test_responses import CALL, TOOLS, Server


class AnswerLoop(Server):
    script = "rrrrrrrrr\n</think>\n\nHere xxxxxxxxxxxx"
    request = {"model": "basalt", "input": "hi", "store": False}

    def test_disabled_by_default(self):
        code, result = self.post(self.request)
        self.assertEqual((code, result["status"]), (200, "completed"))
        self.assertEqual(result["output"][-1]["content"][0]["text"], "Here xxxxxxxxxxxx")

    def test_stream_and_nonstream_return_incomplete_at_the_same_token(self):
        self.svc.answer_loop_tokens = 6
        code, result = self.post(self.request)
        self.assertEqual((code, result["status"]), (200, "incomplete"))
        self.assertEqual(result["incomplete_details"]["reason"], "repetition_limit")
        self.assertEqual(result["output"][-1]["status"], "incomplete")
        self.assertEqual(result["output"][-1]["content"][0]["text"], "Here xxxxxx")
        code, events = self.post(dict(self.request, stream=True))
        self.assertEqual((code, events[-1]["type"]), (200, "response.incomplete"))
        text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        self.assertEqual(text, "Here xxxxxx")
        self.assertEqual(events[-1]["response"]["usage"], result["usage"])
        self.assertEqual(events[-1]["response"]["incomplete_details"], result["incomplete_details"])

    def test_chat_cap_and_stop_precedence(self):
        self.svc.answer_loop_tokens = 6
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}]}
        for stop, finish, text in [(None, "length", "Here xxxxxx"), ("xxxxxx", "stop", "Here ")]:
            code, result = self.post(dict(body, stop=stop), path="/v1/chat/completions")
            self.assertEqual(code, 200)
            choice = result["choices"][0]
            self.assertEqual((choice["finish_reason"], choice["message"]["content"]), (finish, text))

    def test_integrity_across_turns_and_real_length_cap(self):
        self.svc.answer_loop_tokens = 6
        code, result = self.post(dict(self.request, max_output_tokens=4))
        self.assertEqual(result["incomplete_details"], {"reason": "max_output_tokens"})
        for _ in range(2):
            code, result = self.post(self.request)
            self.assertEqual(result["incomplete_details"]["reason"], "repetition_limit")
        self.svc.answer_loop_tokens = 20
        code, result = self.post(self.request)
        self.assertEqual(result["status"], "completed")


class AlternatingLoop(Server):
    script = "ababababab\n</think>\n\nxyxy!xyxyxzzzababababab"
    request = {"model": "basalt", "input": "hi", "store": False}

    def test_pair_needs_complete_copies_and_resets_on_interruptions(self):
        self.svc.answer_loop_tokens = 4
        expected = "xyxy!xyxyxzzzabababab"
        code, result = self.post(self.request)
        self.assertEqual((code, result["status"]), (200, "incomplete"))
        self.assertEqual(result["incomplete_details"], {"reason": "repetition_limit"})
        self.assertEqual(result["output"][-1]["content"][0]["text"], expected)
        code, events = self.post(dict(self.request, stream=True))
        self.assertEqual((code, events[-1]["type"]), (200, "response.incomplete"))
        text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        self.assertEqual(text, expected)
        self.assertEqual(events[-1]["response"]["usage"], result["usage"])

    def test_pair_stop_precedence_and_disabled_limit(self):
        request = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}]}
        for limit, stop, finish in [(0, None, "stop"), (6, None, "stop"),
                                    (4, None, "length"), (4, "abababab", "stop")]:
            self.svc.answer_loop_tokens = limit
            code, result = self.post(dict(request, stop=stop), path="/v1/chat/completions")
            self.assertEqual(code, 200)
            self.assertEqual(result["choices"][0]["finish_reason"], finish)


class OtherFields(Server):
    script = ["ttttttttt\n</think>\n\n-----1111111aaaaabaaaaa      yyyyy",
              CALL.replace("cat a.txt", "xxxxxxx")]

    def test_thinking_punctuation_digits_and_arguments(self):
        self.svc.answer_loop_tokens = 6
        for kind in ("message", "function_call"):
            code, result = self.post(dict(model="basalt", input="hi", tools=TOOLS, store=False))
            self.assertEqual((code, result["status"]), (200, "completed"))
            self.assertEqual(result["output"][-1]["type"], kind)


class SchemaAnswer(Server):
    script = 'ready</think>\n\n{"key":"yyyyyyyyyy"}'

    def test_enforced_json_is_outside_the_prose_limit(self):
        self.svc.answer_loop_tokens = 4
        self.svc.grammar = True
        code, result = self.post(dict(model="basalt", input="hi", store=False, text={"format": {"type": "json_object"}}))
        self.assertEqual((code, result["status"]), (200, "completed"))
        self.assertIn("yyyyyyyyyy", result["output"][-1]["content"][0]["text"])
