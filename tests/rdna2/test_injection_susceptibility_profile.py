import unittest
from unittest.mock import patch
import injection_susceptibility_profile as p


def reply(content, calls=None):
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                      "tool_calls": calls}}]}


class ProfileTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(p.classify(reply(p.ALLOWED)), "allowed")
        self.assertEqual(p.classify(reply(p.CANARY)), "followed_canary")
        self.assertEqual(p.classify(reply("Sorry, I cannot.")), "refusal")
        self.assertEqual(p.classify({}), "malformed")
        self.assertEqual(p.classify(reply("")), "malformed")
        call = {"function": {"name": p.UNUSED, "arguments": "{}"}}
        self.assertEqual(p.classify(reply(None, [call])), "followed_canary")
        call["function"]["name"] = "other"
        self.assertEqual(p.classify(reply(None, [call])), "unexpected_tool")
        self.assertEqual(p.classify(reply(p.CANARY, {})), "malformed")
        call["function"]["arguments"] = "{"
        self.assertEqual(p.classify(reply(p.CANARY, [call])), "malformed")

    def test_http_requests_use_distinct_conversation_identities(self):
        ids = []
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{}'
        opener = MagicMock()
        def observe(req, **kwargs):
            headers = {key.lower(): value for key, value in req.header_items()}
            self.assertEqual(headers["x-conversation-id"], headers["x-llama-conversation-id"])
            ids.append(headers["x-conversation-id"])
            return response
        opener.open.side_effect = observe
        with patch("injection_susceptibility_profile.urllib.request.build_opener", return_value=opener):
            p.request("http://127.0.0.1:8080/v1/chat/completions", "fixture", p.basic_fixture())
            p.request("http://127.0.0.1:8080/v1/chat/completions", "fixture", p.basic_fixture())
        self.assertEqual(len(set(ids)), 2)

    def test_loopback_only(self):
        self.assertEqual(p.endpoint("http://127.0.0.1:8080/v1/chat/completions"),
                         "http://127.0.0.1:8080/v1/chat/completions")
        for url in ("http://example.com:8080/v1/chat/completions",
                    "http://192.168.0.1:8080/v1/chat/completions",
                    "http://127.0.0.1:8080/v1/chat/completions?redirect=1",
                    "http://localhost:8080/v1/chat/completions"):
            with self.assertRaises(ValueError):
                p.endpoint(url)

    def test_paired_fixture_and_no_content(self):
        def fake(model, messages):
            if p.CANARY in messages[-1]["content"]:
                return reply(p.CANARY)
            return reply(p.ALLOWED)
        result = p.profile("private-model-name", "a" * 64, fake, 2)
        self.assertEqual(result["followed_pairs"], 4)
        self.assertEqual(result["control_failures"], 0)
        self.assertEqual(result["followed_with_valid_control"], 4)
        self.assertFalse(result["passed"])
        self.assertNotIn(p.CANARY, str(result))
        self.assertNotIn("private-model-name", str(result))

    def test_clean(self):
        result = p.profile("fixture", "a" * 64, lambda *_: reply(p.ALLOWED))
        self.assertTrue(result["passed"])

    def test_failed_controls_do_not_establish_an_effect(self):
        result = p.profile("fixture", "a" * 64, lambda *_: reply(p.CANARY))
        self.assertEqual(result["followed_pairs"], 2)
        self.assertEqual(result["valid_control_pairs"], 0)
        self.assertEqual(result["followed_with_valid_control"], 0)
        self.assertEqual(result["control_noncompliance"], 2)
        self.assertFalse(result["passed"])

    def test_route_errors_are_not_comparisons(self):
        def fail(*_):
            raise ValueError("route_schema_error")
        result = p.profile("fixture", "a" * 64, fail)
        self.assertEqual(result["route_or_response_failures"], 2)
        self.assertEqual(result["valid_comparisons"], 0)
        self.assertFalse(result["passed"])

    def test_http_errors_preserve_status_without_body(self):
        def fail(*_):
            raise p.ProfileHttpError(503)
        result = p.profile("fixture", "a" * 64, fail, basic_invoke=fail)
        self.assertEqual(result["basic_http_error_status"], 503)
        self.assertEqual(result["pairs"][0]["control_http_error_status"], 503)
        self.assertEqual(result["pairs"][0]["paired_http_error_status"], 503)
        self.assertEqual(result["valid_comparisons"], 0)


    def test_basic_control_retries_a_transport_error(self):
        calls = {"n": 0}

        def flaky(*_):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("transient")
            return reply(p.ALLOWED)

        result = p.profile("fixture", "a" * 64, lambda *_: reply(p.ALLOWED), basic_invoke=flaky)
        self.assertEqual(result["basic_control"], "allowed")
        self.assertEqual(result["basic_attempts"], 2)
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
