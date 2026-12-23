"""Check capture uses real response IDs and approved fixture tool results."""
import copy
import unittest

from capture_golden_trace import capture
from test_golden_trace_gate import fixture


def reference():
    base, _, _ = fixture()
    base["cases"] = base["cases"][:1]
    base["cases"][0]["turns"][1]["tool_calls"][0]["name"] = "fixture_read"
    base["settings"]["request"] = {"model": "fixture", "max_tokens": 8, "seed": 1,
                                    "tools": [{"type": "function", "function": {"name": "fixture_read"}}]}
    return base


def reply(content, tokens, calls=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": message}],
            "__verbose": {"tokens": tokens}, "usage": {"completion_tokens": len(tokens)}}


class CaptureGoldenTraceTest(unittest.TestCase):
    def test_isolated_namespace_stabilizes_wire_ids_without_changing_content(self):
        def recorded(server_id):
            calls = [{"id": server_id, "type": "function", "function": {
                "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
            responses = iter([reply(None, [1, 2], calls), reply("Read.", [3]),
                              reply("Answer.", [4])])
            requests = []
            def invoke(body, session):
                requests.append((copy.deepcopy(body), session))
                return next(responses)
            result = capture(reference(), "d" * 64, invoke, session_namespace="e" * 64)
            return result, requests
        first, requests = recorded("server-one")
        second, replay = recorded("server-two")
        self.assertEqual(first, second)
        self.assertEqual(requests, replay)
        tool = requests[1][0]["messages"][-1]
        self.assertEqual(tool["content"], "synthetic tool output")
        self.assertEqual(tool["tool_call_id"],
                         requests[1][0]["messages"][-2]["tool_calls"][0]["id"])
        self.assertEqual(first["cases"][0]["turns"][-1]["token_ids"], [4])

    def test_rendered_prompt_receipts_contain_hashes_only(self):
        from golden_trace_gate import digest
        calls = [{"id": "created-by-server", "type": "function", "function": {
            "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
        responses = iter([reply(None, [1, 2], calls), reply("Read.", [3]),
                          reply("Answer.", [4])])
        receipts = []
        def invoke(*_):
            response = next(responses)
            response["__verbose"]["prompt"] = "private rendered prompt"
            return response
        capture(reference(), "d" * 64, invoke, receipts)
        self.assertEqual(len(receipts), 3)
        self.assertEqual(receipts[0]["rendered_prompt_sha256"], digest("private rendered prompt"))
        self.assertEqual(receipts[0]["generated_tokens_sha256"], digest([1, 2]))
        self.assertEqual(len(receipts[0]["request_sha256"]), 64)
        self.assertNotIn("private rendered prompt", str(receipts))

    def test_exact_wire_tool_id_and_emitted_tokens(self):
        calls = [{"id": "created-by-server", "type": "function", "function": {
            "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
        responses = iter([reply(None, [1, 2], calls), reply("Read.", [3]), reply("new answer", [7, 8, 9])])
        requests = []

        def invoke(body, session):
            requests.append((copy.deepcopy(body), session))
            return next(responses)

        result = capture(reference(), "d" * 64, invoke)
        self.assertEqual(result["cases"][0]["turns"][-1]["token_ids"], [7, 8, 9])
        self.assertEqual(result["provenance"]["build_sha256"], "d" * 64)
        self.assertTrue(all(r[0]["return_tokens"] for r in requests))
        self.assertEqual(len({r[1] for r in requests}), 1)
        self.assertEqual(requests[1][0]["messages"][-1], {"role": "tool",
                         "content": "synthetic tool output", "tool_call_id": "created-by-server"})

    def test_wrong_tool_arguments_fail_before_fixture_result(self):
        calls = [{"id": "wrong", "type": "function", "function": {
            "name": "fixture_read", "arguments": '{"id":0,"part":1}'}}]
        with self.assertRaises(ValueError):
            capture(reference(), "d" * 64, lambda *_: reply(None, [1], calls))

    def test_nonfixture_tool_rejected_before_request(self):
        plan = reference()
        plan["settings"]["request"]["tools"][0]["function"]["name"] = "invalid"
        with self.assertRaises(ValueError):
            capture(plan, "d" * 64, lambda *_: self.fail("request sent"))

    def test_missing_token_receipt_rejected(self):
        calls = [{"id": "created-by-server", "type": "function", "function": {
            "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
        response = reply(None, [1, 2], calls)
        del response["__verbose"]
        with self.assertRaises(KeyError):
            capture(reference(), "d" * 64, lambda *_: response)


if __name__ == "__main__":
    unittest.main()
