"""make workspace ADAPTER=/path/to/mixture88-1214: HIP entry vs CPU FP64.

Oracle: jasontitus/mlx-stq-trainer 96dfadf0a7ef28f210e78208d16bdef84bf63462,
src/exl3_mlx/loop.py:_rms, entry_apply and the frozen lag in final_states_multi.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from .lora import bf16, widen


def weights(root):
    raw = (root / 'entry.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '7f9c92d1bfb6e670954fdfe664c3041dd8fed10f23dcad5ab86d4402df0ae826':
        raise ValueError('not the corrected Mixture88 1214 entry')
    size, = struct.unpack_from('<Q', raw)
    headers = json.loads(raw[8:8 + size])
    headers.pop('__metadata__', None)
    body = memoryview(raw)[8 + size:]
    result = {}
    shapes = {'a': [10240, 128], 'b': [128, 5120], 'gs': [4, 5120], 'gm': [4, 5120]}
    for p in (1, 2):
        for name, shape in shapes.items():
            desc = headers.pop(f'entry.p{p}.{name}')
            if desc['dtype'] != 'F32' or desc['shape'] != shape:
                raise ValueError(f'wrong entry.p{p}.{name} layout')
            start, end = desc['data_offsets']
            tensor = np.frombuffer(body[start:end], '<f4').reshape(shape)
            if p == 1:
                result[name] = tensor
    if headers:
        raise ValueError('unexpected entry tensors')
    return result


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def compare(proc, w):
    rng = np.random.default_rng(1214)
    anchor = bf16(rng.standard_normal((17, 4, 5120)) * np.array([0.01, 0.1, 1, 2])[:, None])
    state = bf16(rng.standard_normal(anchor.shape))
    # Exercise both epsilons: rms(ns) is far from one for a tiny first pass.
    state[0] = bf16(widen(state[0]) * np.array([0, 1e-8, 1e-6, 1e-3])[:, None])
    anchor[1, :2] = 0
    state[1, 0] = 0
    pre = rng.standard_normal((17, 4)).astype('<f4')
    for data in (w['a'].T, w['b'], w['gs'], w['gm'], anchor, pre, state):
        proc.stdin.write(memoryview(np.ascontiguousarray(data)).cast('B'))
    proc.stdin.close()

    def read(n, width, dtype='<f4'):
        data = proc.stdout.read(n * 4 * width * np.dtype(dtype).itemsize)
        return np.frombuffer(data, dtype).reshape(n, 4, width)

    batches = [(read(n, 1), read(n, 10240), read(n, 1), read(n, 128), read(n, 5120, '<u2'))
               for n in (1, 5, 17)]
    if proc.wait():
        raise SystemExit('workspace kernel runner failed')
    for batch in batches[:-1]:
        for short, full in zip(batch, batches[-1]):
            np.testing.assert_array_equal(short, full[:len(short)])
    lag, pair, ratio, mid, out = batches[-1]
    np.testing.assert_array_equal(lag[..., 0].view('<u4'), pre.view('<u4'))

    a, s = widen(anchor).astype(np.float64), widen(state).astype(np.float64)
    ns, na = s / rms(s), a / rms(a)
    ref_pair = np.concatenate((ns, na), axis=-1)
    ref_ratio = rms(a) / rms(ns)
    ref_mid = ref_pair @ w['a']
    np.testing.assert_allclose(pair, ref_pair, rtol=6e-7, atol=0)
    np.testing.assert_allclose(ratio, ref_ratio, rtol=8e-7, atol=0)
    np.testing.assert_allclose(mid, ref_mid, rtol=2e-6, atol=2e-6)
    carry = np.tanh(w['gs'].astype(np.float64)) * (ns * ref_ratio - a)
    update = w['gm'] * (ref_mid @ w['b'])
    expected = a + carry + update
    # Permit the adjacent BF16 value only at an FP32 rounding boundary.
    eps = 3e-7 + 2e-6 * (np.abs(a) + np.abs(carry) + np.abs(update))
    actual = widen(out)
    np.testing.assert_array_less(actual, np.nextafter(widen(bf16(expected + eps)), np.float32(np.inf)))
    np.testing.assert_array_less(np.nextafter(widen(bf16(expected - eps)), np.float32(-np.inf)), actual)
    print('WorkspaceEntry p1: anchor, lag, normalized pair, ratio, projection and BF16 result passed (1/5/17 rows)')


def main():
    if len(sys.argv) != 2 or not sys.argv[1]:
        raise SystemExit('set ADAPTER=/path/to/mixture88-1214')
    w = weights(Path(sys.argv[1]))
    with subprocess.Popen(['build/workspace', 'build/decode.hsaco'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        compare(proc, w)


if __name__ == '__main__':
    main()
