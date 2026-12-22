"""Fixed direct-answer screening tasks. Score data or constrained syntax, never run replies."""
import ast
import json
from typing import NamedTuple


class Task(NamedTuple):
    name: str
    question: str
    expected: object
    code: bool = False

    def prompt(self):
        form = 'one Python expression' if self.code else 'one JSON value (use integers for numbers)'
        return f'{self.question}\nReturn only {form}, without Markdown or explanation.'

    def matches(self, reply):
        # All panel answers fit comfortably; bound parser depth/size on runaway generations.
        if len(reply) > 1024:
            return False
        try:
            if self.code:
                return syntax(reply.strip()) == syntax(self.expected)
            value = json.loads(reply, object_pairs_hook=unique_keys)
            # Python equality otherwise conflates true, 1 and 1.0, even in nested values.
            return json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(self.expected, sort_keys=True)
        except (ValueError, SyntaxError, RecursionError):
            return False


def syntax(text):
    return ast.dump(ast.parse(text, mode='eval'))


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate key')
    return obj


# Each code prompt fixes the expression form so the check can compare syntax trees,
# not accept arbitrary Python that happens to contain a target substring.
PANEL = (
    Task('dedupe', 'Remove duplicates from iterable xs in first-seen order. Call list on dict.fromkeys with xs as its only argument.', 'list(dict.fromkeys(xs))', True),
    Task('ledger', 'Sum signed deltas by account, omit net-zero accounts, and return an object mapping account to net. Entries: A:+5 B:-4 C:+3 A:-2 C:-3 B:+1.', {'A': 3, 'B': -3}),
    Task('alias', 'What is x after this Python?\nx = [[0]] * 3\nx[1].append(5)\nx[0] = [9]', [[9], [0, 5], [0, 5]]),
    Task('alignment', 'How many bytes of padding are needed to align a 1001-byte buffer length to the next multiple of 64?', 23),
    Task('intervals', 'Merge overlapping or touching closed intervals [[6,9],[1,3],[2,5],[9,12],[14,14],[7,8]]. Return sorted pairs.', [[1, 5], [6, 12], [14, 14]]),

    Task('clamp', 'Clamp x to [0, 255]. Use outer max with 0 first and inner min with 255 first. No other operations.', 'max(0, min(255, x))', True),
    Task('latest', 'For each device keep the state with greatest timestamp; on ties keep the last reading. Return device to state map. (a,3,on), (b,5,off), (a,2,off), (b,5,on), (c,1,off).', {'a': 'on', 'b': 'on', 'c': 'off'}),
    Task('closure', 'What list does Python produce?\nf = [lambda: i for i in range(4)]\n[g() for g in f]', [3, 3, 3, 3]),
    Task('transfer', 'A link delivers 80 percent of 10 decimal gigabits per second. How many milliseconds does it take to send 250 decimal megabytes?', 250),
    Task('route', 'Directed edges with costs: A>B 5, A>C 2, C>B 1, B>D 3, C>D 8, D>E 2, B>E 7. Return the cheapest A to E route as an array of vertex names.', ['A', 'C', 'B', 'D', 'E']),

    Task('tail', 'Drop the first two and last three elements of seq with one slice, omitting the step and using a negative stop index.', 'seq[2:-3]', True),
    Task('inventory', 'Return an array of out-of-stock SKU strings in input order. Missing qty means unknown, not zero. Rows: [{"sku":"02","qty":0},{"sku":"10"},{"sku":"01","qty":2},{"sku":"05","qty":0}].', ['02', '05']),
    Task('division', 'What list does Python produce?\n[-7 // 3, -7 % 3, 7 // -3, 7 % -3]', [-3, 2, -3, -2]),
    Task('capacity', 'A device has 16 MiB, of which 1 MiB is reserved. How many whole 96 KiB records fit?', 160),
    Task('cache', 'An empty LRU cache holds three keys. Access A B C A D C B in this order. Return the final keys from least to most recently used.', ['D', 'C', 'B']),

    Task('lookup', 'Read key "port" from dict cfg, defaulting to integer 8080 when missing. Use exactly one get method call with positional arguments.', "cfg.get('port', 8080)", True),
    Task('join', 'Join user IDs {1:Ada,2:Bob,3:Cy} to ticket owner IDs [3,1,4,1]. Return the corresponding names in ticket order; use null for unknown.', ['Cy', 'Ada', None, 'Ada']),
    Task('iterator', 'What is out in Python?\nit = iter(range(7))\nout = [next(it), sum(it), list(it)]', [0, 21, []]),
    Task('workers', 'Five workers finish one job each every 7 seconds, starting together at time 0. How many seconds until all 38 jobs finish?', 56),
    Task('prefix', 'Compute inclusive prefix sums of [3,-4,9,-2,-6,5]. Return an array.', [3, -1, 8, 6, 0, 5]),

    Task('bitmask', 'Clear the lowest set bit in positive integer n using one bitwise AND with n on the left and one subtraction of 1 on the right.', 'n & (n - 1)', True),
    Task('group', 'Group the words ant,bat,ape,bee,ark by first letter. Return a map to arrays retaining input order.', {'a': ['ant', 'ape', 'ark'], 'b': ['bat', 'bee']}),
    Task('slice-mutation', 'What is a after this Python?\na = [1,2,3,4,5]\na[1:4] = a[::2]\na.reverse()', [5, 5, 3, 1, 1]),
    Task('wire', 'Each packet can carry at most 128 payload bytes plus a 12-byte header. How many total wire bytes are needed to send 901 payload bytes with the minimum number of packets and no padding?', 997),
    Task('windows', 'Find the maximum in each contiguous window of size 3 in [1,3,-1,-3,5,3,6,7]. Return an array in order.', [3, 3, 5, 5, 6, 7]),

    Task('strict-zip', 'Pair xs and ys in that order, raising if lengths differ. Use list on a call to zip with the strict keyword.', 'list(zip(xs, ys, strict=True))', True),
    Task('patch', 'Apply these JSON Patch operations in sequence to ["a","b","c"]: remove /0, add "x" at /1, replace /2 with "y". Return the final array.', ['b', 'x', 'y']),
    Task('zip-alias', 'What list does Python produce?\nit = iter(range(7))\n[list(pair) for pair in zip(it, it)]', [[0, 1], [2, 3], [4, 5]]),
    Task('discount', 'A price of 12500 cents is reduced by 20 percent, then taxed at 7 percent on the reduced price. Return the total cents.', 10700),
    Task('topological', 'Order jobs A,B,C,D,E,F. Dependencies: A requires C, C requires D, F requires A and E, E requires B. At each step choose the alphabetically first ready job. Return the job names as an array.', ['B', 'D', 'C', 'A', 'E', 'F']),

    Task('extension', 'Get the text after the last dot of filename. Use one rsplit call with two positional arguments, splitting at most once, then subscript its result with a negative integer.', "filename.rsplit('.', 1)[-1]", True),
    Task('grounding', 'Based solely on: "Run 18 completed in 71 seconds. Run 19 was cancelled." Return an object mapping "18" and "19" to their durations in seconds, null if not stated.', {'18': 71, '19': None}),
    Task('defaults', 'What is out in Python?\ndef f(x, seen=[]):\n    seen.append(x)\n    return len(seen)\nout = [f(3), f(4, []), f(5)]', [1, 1, 2]),
    Task('subnet', 'How many usable IPv4 host addresses are in a /27 subnet, excluding the network and broadcast addresses?', 30),
    Task('edits', 'What is the Levenshtein distance between kitten and sitting, with insertion, deletion and substitution each costing one?', 3),

    Task('parse-int', 'Convert string s from base sixteen to an integer using one int call with two positional arguments, second a decimal integer literal.', 'int(s, 16)', True),
    Task('versions', 'Sort these dotted version strings numerically by components, ascending: 1.9.4, 1.10.0, 1.9.12, 1.2.11. Return an array of strings.', ['1.2.11', '1.9.4', '1.9.12', '1.10.0']),
    Task('dictionary', 'What list does Python 3.11 produce?\nd = dict(a=1,b=2,c=3)\nd["b"] = 4\nd["a"] = d.pop("a")\nlist(d)', ['b', 'c', 'a']),
    Task('energy', 'Two devices draw 85 W and 95 W simultaneously for 90 s, then both draw 30 W each for 15 s. Return total joules.', 17100),
    Task('rle', 'Run-length encode aaabccccaa as a list of [character, count] pairs preserving consecutive runs.', [['a', 3], ['b', 1], ['c', 4], ['a', 2]]),
)
