#!/usr/bin/env python3
"""Offline unit tests for econ_eval.py (no GPU, localhost fake SSE server)."""
import http.server
import json
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import econ_eval


class FakeHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(n).decode())
        effort = body.get('reasoning_effort', 'none')
        thinking = body.get('chat_template_kwargs', {}).get('thinking', True)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()

        def send(obj):
            self.wfile.write(b'data: ' + json.dumps(obj).encode() + b'\n\n')
            self.wfile.flush()

        ids = [11, 12, 13, 14]
        if effort != 'none':
            send({'model': body['model'], 'choices': [{'delta': {'reasoning_content': 'Let me '}, 'finish_reason': None}]})
            time.sleep(0.12)  # thinking delta precedes content by 120 ms
            send({'model': body['model'], 'choices': [{'delta': {'content': '42'}, 'finish_reason': None}]})
            send({'model': body['model'], 'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 0}},
                  'tensorfold': {'token_ids': ids, 'drafts': body['draft'], 'enable_thinking': True, 'prefill_seconds': 0.05},
                  'speculative': {'proposer': {'profile': 'L3', 'target_layers_per_round': 40}}})
        else:
            send({'model': body['model'], 'choices': [{'delta': {'content': '42'}, 'finish_reason': None}]})
            send({'model': body['model'], 'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 0}},
                  'tensorfold': {'token_ids': ids, 'drafts': body['draft'], 'enable_thinking': False, 'prefill_seconds': 0.02}})


class TestEconEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), FakeHandler)
        cls.url = f'http://127.0.0.1:{cls.srv.server_port}'
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_thinking_ttft_uses_reasoning_delta_not_content(self):
        opts = dict(thinking='on', reasoning_effort=75, max_tokens=64, native=False, cache_prompt=False, timeout=5)
        r = econ_eval.run_stream(self.url, 'm-test', dict(id='t1', kind='math', prompt='what?', expected=42), opts)
        self.assertIsNone(r['error'])
        # ttft is at the first reasoning delta (~0 ms), answer_start_ms ~120 ms later; ttft must NOT equal answer_start
        self.assertIsNotNone(r['ttft_ms'])
        self.assertIsNotNone(r['answer_start_ms'])
        self.assertLess(r['ttft_ms'] + 80, r['answer_start_ms'])
        self.assertEqual(r['answer_chars'], 2)
        self.assertGreater(r['reasoning_chars'], 0)

    def test_thinking_off_ttft_and_length_cap_fail(self):
        opts = dict(thinking='off', reasoning_effort=75, max_tokens=64, native=True, cache_prompt=False, timeout=5)
        r = econ_eval.run_stream(self.url, 'm-test', dict(id='t1', kind='math', prompt='what?', expected=42), opts)
        self.assertIsNone(r['error'])
        self.assertTrue(r['success'])
        # cap-out finish='length' must be failed solve by default
        self.assertFalse(econ_eval.grade_task(dict(kind='math', expected=42), '42', 'length'))
        self.assertFalse(econ_eval.grade_task(dict(kind='math', expected=42), '', 'stop'))

    def test_graders_and_mcnemar(self):
        self.assertTrue(econ_eval.grade_math('The result is \\boxed{7/22}', '7/22'))
        self.assertFalse(econ_eval.grade_math('Answer: 1/3', '7/22'))
        self.assertEqual(round(econ_eval.mcnemar_exact_p(0, 5), 4), 0.0625)
        self.assertAlmostEqual(econ_eval.mcnemar_exact_p(5, 5), 1.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
