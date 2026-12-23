"""Client streaming timing checks; no model server is contacted."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, r'D:\Codex\work\msty-headless-2026-12-04')
import run_model_case


class Response:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def __iter__(self):
        yield b'data: ' + json.dumps({'choices': [{'delta': {'role': 'assistant'}}]}).encode() + b'\n'
        time.sleep(0.025)
        for line in self.lines:
            yield b'data: ' + json.dumps(line).encode() + b'\n'
        yield b'data: [DONE]\n'


class TTFTTests(unittest.TestCase):
    def test_ttft_starts_at_request_and_ignores_role_only_stream_chunk(self):
        response = Response([
            {'choices': [{'delta': {'reasoning_content': 'thinking'}}]},
            {'choices': [{'delta': {'content': 'Hello'}}]},
            {'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
             'timings': {'prompt_n': 1, 'predicted_n': 2}},
        ])
        with tempfile.TemporaryDirectory(dir=os.environ.get('TEMP')) as temp:
            output = Path(temp) / 'stream.jsonl'
            with patch.object(run_model_case.urllib.request, 'urlopen', return_value=response):
                message, usage, timings, elapsed = run_model_case.model_turn(
                    {'model': 'fixture', 'messages': []}, output, max_wall_seconds=1)
        self.assertEqual(message['content'], 'Hello')
        self.assertEqual(usage['completion_tokens'], 2)
        self.assertGreaterEqual(timings['client_ttft_seconds'], 0.02)
        self.assertLess(timings['client_ttft_seconds'], elapsed)

    def test_tool_call_arguments_are_a_first_token_event(self):
        response = Response([
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{'}}]}}]},
            {'choices': [], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}},
        ])
        with tempfile.TemporaryDirectory(dir=os.environ.get('TEMP')) as temp:
            output = Path(temp) / 'stream.jsonl'
            with patch.object(run_model_case.urllib.request, 'urlopen', return_value=response):
                message, _, timings, _ = run_model_case.model_turn(
                    {'model': 'fixture', 'messages': []}, output, max_wall_seconds=1)
        self.assertEqual(message['tool_calls'][0]['function']['arguments'], '{')
        self.assertGreaterEqual(timings['client_ttft_seconds'], 0.02)


if __name__ == '__main__':
    unittest.main()
