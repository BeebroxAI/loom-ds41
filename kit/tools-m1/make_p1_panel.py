#!/usr/bin/env python3
"""Generate deterministic M1 task panels (P1 48-task screen + 8-task smoke).

Task kinds: math (exact numeric), python (unit tests run locally with 5 s timeout),
json (canonical JSON comparison). No external dataset downloads.
"""
import hashlib
import json
import sys

MATH_TASKS = [
    ('m01', 'Compute 348 * 27 + 15. Put the final number on the last line.', 9411),
    ('m02', 'A rectangle has length 17.5 cm and width 8 cm. What is its perimeter in cm? Put the final number on the last line.', 51),
    ('m03', 'What is 25% of 640 plus 18% of 250? Put the final number on the last line.', 205),
    ('m04', 'Solve for x: 7x - 13 = 92. Put the value of x on the last line.', 15),
    ('m05', 'How many integers between 1 and 200 inclusive are divisible by 3 or 7 but not both?', 76),
    ('m06', 'Compute the sum of the first 35 positive odd integers. Put the final number on the last line.', 1225),
    ('m07', 'A shirt originally costs $85 and is discounted by 20%, then taxed at 8% of the discounted price. What is the final price in dollars? Give exact cents. Put the final number on the last line.', 73.44),
    ('m08', 'What is the greatest common divisor of 1512 and 1890? Put the final number on the last line.', 378),
    ('m09', 'A bag has 5 red balls and 7 blue balls. Two are drawn without replacement. What is the probability both are blue? Express as a fraction p/q. Put the answer on the last line.', '7/22'),
    ('m10', 'Compute log base 2 of 8192 plus log base 3 of 729. Put the final number on the last line.', 19),
    ('m11', 'A sequence starts a1 = 3 and satisfies a_n = 2*a_(n-1) + 1. Find a_8. Put the final number on the last line.', 511),
    ('m12', 'How many distinct permutations of the letters in the word BANANA exist? Put the final number on the last line.', 60),
    ('m13', 'In a right triangle with legs 33 and 56, find the length of the hypotenuse. Put the final number on the last line.', 65),
    ('m14', 'Evaluate the sum from k=1 to 20 of k^2. Put the final number on the last line.', 2870),
    ('m15', 'Three people working at equal constant rates can paint a fence in 8 hours. How many hours will it take 5 equally fast people to paint an identical fence? Put the exact number on the last line.', 4.8),
    ('m16', 'Find the remainder when 7^100 is divided by 13. Put the final number on the last line.', 9),
]

PYTHON_TASKS = [
    ('p01', 'Implement `def is_balanced(s: str) -> bool` returning True iff parentheses, square brackets and curly braces in s are properly nested and matched. Ignore all other characters.',
     'assert is_balanced("")\nassert is_balanced("({[]})")\nassert not is_balanced("([)]")\nassert is_balanced("a{b[c]d}e")\nassert not is_balanced("(((")\n'),
    ('p02', 'Implement `def compress_rle(s: str) -> str` that compresses consecutive runs of identical characters into char+count, e.g. "aaabbc" -> "a3b2c1". Always include the integer count.',
     'assert compress_rle("") == ""\nassert compress_rle("aaabbc") == "a3b2c1"\nassert compress_rle("abcd") == "a1b1c1d1"\nassert compress_rle("zzzzz") == "z5"\n'),
    ('p03', 'Implement `def merge_intervals(intervals)` taking a list of `[start, end]` lists (end >= start) and returning merged overlapping or touching intervals sorted by start (touching intervals like [1,3] and [3,5] merge). Return list of lists.',
     'assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,6],[1,2],[2,3]]) == [[1,3],[5,6]]\n'),
    ('p04', 'Implement `def two_sum_sorted(nums, target)` where `nums` is sorted ascending; return 1-based indices `[i, j]` (i<j) of two numbers summing to target (exactly one solution exists, do not reuse same element).',
     'assert two_sum_sorted([2,7,11,15], 9) == [1,2]\nassert two_sum_sorted([2,3,4], 6) == [1,3]\nassert two_sum_sorted([-3,-1,0,4,9], 6) == [2,5]\n'),
    ('p05', 'Implement `def longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.',
     'assert longest_unique_substring("") == 0\nassert longest_unique_substring("abcabcbb") == 3\nassert longest_unique_substring("bbbbb") == 1\nassert longest_unique_substring("pwwkew") == 3\n'),
    ('p06', 'Implement `def group_anagrams(words)` returning a list of lists of strings: group words that are anagrams together, sort each inner group alphabetically, and sort the outer list by each group\'s first element. Only lowercase a-z input.',
     'out = group_anagrams(["eat","tea","tan","ate","nat","bat"])\nassert out == [["ate","eat","tea"],["bat"],["nat"]], out\nassert group_anagrams([]) == []\n'),
    ('p07', 'Implement `def coin_change_min(coins, amount)` returning the minimum number of coins needed to make up `amount` (unlimited supply per coin denomination), or -1 if impossible.',
     'assert coin_change_min([1,2,5], 11) == 3\nassert coin_change_min([2], 3) == -1\nassert coin_change_min([1], 0) == 0\nassert coin_change_min([2,5,10], 27) == 4\n'),
    ('p08', 'Implement `def kth_smallest(nums, k)` returning the k-th smallest value (1-based k, duplicates count) in list `nums` without modifying the input list.',
     'arr = [7, 1, 3, 3, 9]\nassert kth_smallest(arr, 1) == 1\nassert kth_smallest(arr, 3) == 3\nassert kth_smallest(arr, 5) == 9\nassert arr == [7, 1, 3, 3, 9]\n'),
    ('p09', 'Implement `def flatten_dict(d, sep="/")` flattening a nested dict of ints into a flat dict with keys joined by `sep`, preserving insertion order of leaves. Empty dicts contribute nothing.',
     'd = {"a": {"b": 1, "c": {"d": 2}}, "e": 3}\nassert flatten_dict(d) == {"a/b": 1, "a/c/d": 2, "e": 3}\nassert flatten_dict({}) == {}\n'),
    ('p10', 'Implement `def binary_search_insert(a, x)` returning the index where x is found in sorted list `a` or should be inserted to keep it sorted (leftmost position if duplicates exist).',
     'assert binary_search_insert([1,3,5,7], 5) == 2\nassert binary_search_insert([1,3,5,7], 0) == 0\nassert binary_search_insert([1,3,5,7], 9) == 4\nassert binary_search_insert([2,2,2], 2) == 0\n'),
    ('p11', 'Implement `def roman_to_int(s: str) -> int` converting a valid Roman numeral (standard subtractive notation, range 1..3999) to integer.',
     'assert roman_to_int("III") == 3\nassert roman_to_int("IV") == 4\nassert roman_to_int("MCMXCIV") == 1994\nassert roman_to_int("LVIII") == 58\n'),
    ('p12', 'Implement `def moving_median(nums, k)` returning list of medians (ints or floats equal numerically) of each contiguous window of length k. Assume k >= 1 and k <= len(nums).',
     'assert moving_median([1,3,-1,-3,5,3,6,7], 3) == [1, -1, -1, 3, 5, 6]\nassert moving_median([2,4,6], 2) == [3, 5]\n'),
    ('p13', 'Implement `def count_vowels(s: str) -> int` counting vowels a, e, i, o, u (case-insensitive, y is NOT a vowel) in string s.',
     'assert count_vowels("hello") == 2\nassert count_vowels("AEIOUaeiou") == 10\nassert count_vowels("xyzrhythm") == 0\nassert count_vowels("") == 0\n'),
    ('p14', 'Implement `def decode_zigzag(s: str, rows: int) -> str` inverting standard zigzag write order back to the original string.',
     'assert decode_zigzag("PAHNAPLSIIGYIR", 3) == "PAYPALISHIRING"\nassert decode_zigzag("A", 1) == "A"\nassert decode_zigzag("ABCD", 2) == "ACBD"\n'),
    ('p15', 'Implement `def topological_order(nodes, edges)` where nodes is a list and edges is a list of `[u, v]` meaning u must precede v: return any valid topological ordering as a list containing each node once, or [] if a cycle exists.',
     'r = topological_order(["a","b","c"], [["a","b"],["b","c"]])\nassert r.index("a") < r.index("b") < r.index("c") and set(r) == {"a","b","c"}\nassert topological_order(["a","b"], [["a","b"],["b","a"]]) == []\nassert topological_order([], []) == []\n'),
    ('p16', 'Implement `def rotate_matrix(m)` rotating a square NxN matrix (list of lists) 90 degrees clockwise in place; return m.',
     'm = [[1,2],[3,4]]\nout = rotate_matrix(m)\nassert out == [[3,1],[4,2]]\nm2 = [[1,2,3],[4,5,6],[7,8,9]]\nassert rotate_matrix(m2) == [[7,4,1],[8,5,2],[9,6,3]]\n'),
    ('p17', 'Implement `def common_prefix(strings)` returning the longest common prefix string among a non-empty list of strings (empty string if none).',
     'assert common_prefix(["flower","flow","flight"]) == "fl"\nassert common_prefix(["dog","racecar","car"]) == ""\nassert common_prefix(["same"]) == "same"\n'),
    ('p18', 'Implement `def max_subarray_sum(nums)` returning the maximum sum of a non-empty contiguous subarray (Kadane algorithm semantics, integers can be negative).',
     'assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-2,-3]) == -2\nassert max_subarray_sum([1]) == 1\n'),
    ('p19', 'Implement `def parse_kv(s: str)` parsing a query string like "a=1&b=two%20words&c=&d" into a dict {"a":"1","b":"two words","c":"","d":""} (URL-decode %20 and + as space).',
     'assert parse_kv("a=1&b=two%20words&c=&d") == {"a":"1","b":"two words","c":"","d":""}\nassert parse_kv("x=hello+world") == {"x":"hello world"}\n'),
    ('p20', 'Implement `def dedupe_stable(items)` returning a new list with duplicates removed keeping first occurrence order (elements are hashable).',
     'assert dedupe_stable([3,1,3,2,1,4]) == [3,1,2,4]\nassert dedupe_stable([]) == []\nassert dedupe_stable([1,1,1]) == [1]\n'),
]

JSON_TASKS = [
    ('j01', 'Output ONLY a JSON object (no prose) describing a book with title "Dune", author "Frank Herbert", year 1965, tags ["classic","scifi"], and available true.', {'title': 'Dune', 'author': 'Frank Herbert', 'year': 1965, 'tags': ['classic', 'scifi'], 'available': True}),
    ('j02', 'Output ONLY JSON for a config with keys port (8080), host ("127.0.0.1"), tls false, retries 3, endpoints ["/a","/b"] in that order.', {'port': 8080, 'host': '127.0.0.1', 'tls': False, 'retries': 3, 'endpoints': ['/a', '/b']}),
    ('j03', 'A list of two objects in an array: first {"id":1,"role":"admin"}, second {"id":2,"role":"user"}. Output ONLY valid JSON.', [{'id': 1, 'role': 'admin'}, {'id': 2, 'role': 'user'}]),
    ('j04', 'Output ONLY JSON object with keys "name" (string "M1"), "metrics" object containing {"latency_ms": 12.5, "rps": 40}, and "ok" (boolean true).', {'name': 'M1', 'metrics': {'latency_ms': 12.5, 'rps': 40}, 'ok': True}),
    ('j05', 'Convert these CSV rows to ONLY a JSON object under key "rows": CSV header is name,score then ana,90 then bob,85. Values for score must be JSON numbers.', {'rows': [{'name': 'ana', 'score': 90}, {'name': 'bob', 'score': 85}]}),
    ('j06', 'Output ONLY JSON with keys "min", "max", "mean" computed for the numbers 4, 8, 15, 16, 23, 42 (mean exact 18).', {'min': 4, 'max': 42, 'mean': 18}),
    ('j07', 'Output ONLY JSON representing this nested structure: key "server" is an object with "addr" = "10.0.0.1", "ports" = [80, 443], and "enabled" = true.', {'server': {'addr': '10.0.0.1', 'ports': [80, 443], 'enabled': True}}),
    ('j08', 'Convert to ONLY valid JSON with no markdown fences: status is "pass", count is 12, items is an empty array.', {'status': 'pass', 'count': 12, 'items': []}),
    ('j09', 'Output ONLY a JSON object with key "letters" holding array ["a", "b", "c"] and key "length" equal to 3.', {'letters': ['a', 'b', 'c'], 'length': 3}),
    ('j10', 'Output ONLY JSON object with "temperature" (number 21.5), "unit" (string "C"), and "sensor" (string "thermo-7").', {'temperature': 21.5, 'unit': 'C', 'sensor': 'thermo-7'}),
    ('j11', 'Output ONLY JSON object with "result" = -7, "reason" = "timeout", "retryable" = true.', {'result': -7, 'reason': 'timeout', 'retryable': True}),
    ('j12', 'Output ONLY a JSON array of exactly three numbers: squares of 2, 3 and 4 in ascending order.', [4, 9, 16]),
]


def main(out_dir):
    tasks = []
    for tid, q, ans in MATH_TASKS:
        tasks.append(dict(id=tid, kind='math', prompt=q, expected=ans))
    for tid, q, tests in PYTHON_TASKS:
        tasks.append(dict(id=tid, kind='python', prompt=q + '\nReturn the complete Python code (a fenced code block is fine), no explanation needed.', tests=tests))
    for tid, q, exp in JSON_TASKS:
        tasks.append(dict(id=tid, kind='json', prompt=q, expected=exp))
    assert len(tasks) == 48
    p1 = f'{out_dir}/panel_p1.json'
    json.dump(tasks, open(p1, 'w'), indent=2)
    smoke = [t for t in tasks if t['id'] in ('m01', 'm05', 'm12', 'p03', 'p08', 'p12', 'j02', 'j06')]
    ps = f'{out_dir}/panel_smoke.json'
    json.dump(smoke, open(ps, 'w'), indent=2)
    for p in (p1, ps):
        b = open(p, 'rb').read()
        print(p, len(json.load(open(p))), 'tasks sha256=' + hashlib.sha256(b).hexdigest())


if __name__ == '__main__':
    main(sys.argv[1])
