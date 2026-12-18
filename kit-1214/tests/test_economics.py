"""CPU only, no SSH or HTTP. Run from kit-1214: python3 -B -m unittest tests.test_economics"""
from io import BytesIO
import json
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from economics import STOCK, compare, economics, solve
from economics_panel import Task
from economics_power import integrate, pair_joules


def stream(text, finish='stop', model=STOCK, done=True):
    events = [dict(choices=[dict(delta=dict(role='assistant'))]),
              dict(choices=[dict(delta=dict(content=text))]),
              dict(choices=[dict(delta={}, finish_reason=finish)],
                   tensorfold=dict(drafts=False, enable_thinking=False, token_ids=[1, 2, 3], prefill_seconds=0.1)),
              dict(choices=[], usage=dict(prompt_tokens=20, completion_tokens=3))]
    lines = [b'data: ' + json.dumps(dict(model=model, **e)).encode() + b'\n' for e in events]
    if done:
        lines.append(b'data: [DONE]\n')
    return BytesIO(b''.join(lines))


def answer(*streams):
    args = SimpleNamespace(tokens=256, attempts=len(streams), native=True)
    task = Task('difference', 'Subtract 2 from 7.', 5)
    with patch('urllib.request.urlopen', side_effect=streams):
        return solve(STOCK, task, args, 0, threading.Barrier(1))


class Screening(unittest.TestCase):
    def test_strict_data(self):
        task = Task('data', 'Return the counts.', {'bins': [1, 0], 'rest': None})
        self.assertTrue(task.matches('{"rest":null, "bins":[1, 0]}'))
        for bad in ('{"bins":[true,false], "rest":null}', '{"bins":[1,0], "rest":0, "rest":null}',
                    '{"bins":[1,0], "rest":null} ...'):
            self.assertFalse(task.matches(bad))

    def test_expression_structure(self):
        task = Task('slice', 'Reverse xs with one slice.', 'xs[::-1]', True)
        self.assertTrue(task.matches(' (xs[:: -1]) '))
        self.assertFalse(task.matches('xs[::-1] or side_effect()'))
        self.assertFalse(task.matches('xs[::-1]; xs.clear()'))

    def test_retries_charge_all_attempts_and_use_batch_wall_time(self):
        rows = answer(stream('5', 'length'), stream('5'), stream('0')) + answer(stream('6'))
        stats = economics(rows, 7.5, 90)
        self.assertEqual((stats['tasks'], stats['successes'], stats['first_try_successes']), (2, 1, 0))
        self.assertEqual(stats['attempts_per_success'], 3)
        self.assertEqual(stats['generated_per_success'], 9)
        self.assertEqual(stats['seconds_per_success'], 7.5)
        self.assertEqual(stats['joules_per_success'], 90)

    def test_invalid_streams_cannot_score(self):
        for bad in (stream('5', model=STOCK + '-efficient'), stream('5', done=False)):
            stats = economics(answer(bad), 1.0, None)
            self.assertEqual(stats['errors'], 1)
            self.assertEqual(stats['successes'], 0)
            self.assertIsNone(stats['seconds_per_success'])
            self.assertIsNone(stats['generated'])

    def test_sensor_coverage_and_partial_pair(self):
        # Ramp from 10 W at t=0 to 20 W at t=0.1; clip the idle margins.
        points = [(-0.05, 5), (0.05, 15), (0.15, 25)]
        self.assertAlmostEqual(integrate(points, 0.1), 1.5)
        self.assertIsNone(integrate(points, 0.2))
        self.assertIsNone(integrate([(0, 10), (2, 10)], 2))
        nodes = {'strix3': {'joules': 1.5}, 'strix4': {'joules': None}}
        self.assertIsNone(pair_joules(nodes))
        nodes['strix4']['joules'] = 2.5
        self.assertEqual(pair_joules(nodes), 4)

    def test_reverse_order_does_not_reverse_cost_delta(self):
        baseline = dict(models=['A'], repetition=2, summary=economics(answer(stream('3')), 6, None))
        candidate = dict(models=['B'], repetition=2, summary=economics(answer(stream('5')), 8, 24))
        result, = compare([candidate, baseline], ['A', 'B'])
        self.assertEqual(result['extra_successes'], 1)
        self.assertEqual(result['seconds_per_extra_success'], 2)
        self.assertIsNone(result['joules_per_extra_success'])
        reverse, = compare([candidate, baseline], ['B', 'A'])
        self.assertIsNone(reverse['seconds_per_extra_success'])
