"""make lora ADAPTER=/path/to/tiny-erc1-or-1214-loop: real core/coda factors vs CPU matmul.

Oracle: jasontitus/mlx-stq-trainer 950005056c539cfbf43794d9d0a46aff0fa594a9,
src/exl3_mlx/block.py:lora_apply and vllm_looped_dsv41/vllm_looped_dsv41/lora.py:_add.
Use FP64 for the independent dot products. The base is the supplied projection
(BF16 at query/KV and grouped wo_a sites); the update itself must not be rounded to BF16.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


def bf16(x):
    bits = np.asarray(x, dtype='<f4').view('<u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')


def widen(x):
    return (x.astype('<u4') << 16).view('<f4')


def tensors(root, group, expected):
    raw = (root / group / 'adapter.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'wrong {group} tensor digest')
    size, = struct.unpack_from('<Q', raw)
    headers = json.loads(raw[8:8 + size])
    headers.pop('__metadata__', None)
    body = memoryview(raw)[8 + size:]
    result = {}
    for key, desc in headers.items():
        if desc['dtype'] != 'F32':
            raise ValueError(f'wrong dtype: {key}')
        start, stop = desc['data_offsets']
        result[key] = np.frombuffer(body[start:stop], '<f4').reshape(desc['shape'])
    return result


def project(proc, x, a, b, base, fp32, shared=None):
    k, rank = a.shape[-2:]
    n = b.shape[-1]
    groups = a.shape[0] if a.ndim == 3 else 1
    proc.stdin.write(struct.pack('<6I', k, n, rank, groups, fp32, shared is not None))
    for data in (a.swapaxes(-1, -2), b, x, base, shared):
        if data is None:
            continue
        proc.stdin.write(memoryview(np.ascontiguousarray(data)).cast('B'))
    proc.stdin.flush()

    def read(m, width, dtype):
        data = proc.stdout.read(m * width * np.dtype(dtype).itemsize)
        return np.frombuffer(data, dtype).reshape(m, width)

    results = [(read(m, groups * rank, '<f4'), read(m, groups * n, base.dtype)) for m in (1, 5, 17)]
    mid, out = results[-1]
    for short_mid, short_out in results[:-1]:
        np.testing.assert_array_equal(short_mid, mid[:len(short_mid)])
        np.testing.assert_array_equal(short_out, out[:len(short_out)])
    # Keep groups separate in the oracle; GPU storage interleaves them by token.
    ref_x = widen(x).astype(np.float64).reshape(17, groups, k).swapaxes(0, 1)
    ref_mid = ref_x @ a
    np.testing.assert_allclose(mid, ref_mid.swapaxes(0, 1).reshape(mid.shape), rtol=2e-6, atol=1e-6)
    delta = 2.0 * (ref_mid @ b).swapaxes(0, 1).reshape(out.shape)
    if shared is not None:
        delta += shared
    if fp32:
        np.testing.assert_allclose(out, base + delta, rtol=2e-6, atol=1e-8)
    else:
        # Allow either BF16 neighbor only at an FP32 reduction-order boundary.
        expected = widen(base) + delta
        eps = 1e-8 + 2e-6 * np.abs(delta)
        np.testing.assert_array_less(widen(out), np.nextafter(widen(bf16(expected + eps)), np.float32(np.inf)))
        np.testing.assert_array_less(np.nextafter(widen(bf16(expected - eps)), np.float32(-np.inf)), widen(out))
    return out


def compare(proc, root, manifest, group, li):
    weights = tensors(root, group, manifest['adapters'][group]['adapter_sha256'])
    rng = np.random.default_rng(1214 + li)
    targets = ['wq_a', 'wkv', 'wq_b', 'wo_b', 'shexp_w2']
    if manifest['lora_rank'] == 16:
        targets.extend(['shexp_w1', 'shexp_w3', 'wo_a'])
    for target in targets:
        if target == 'wo_a':
            for start in (0, 4):
                keys = [f'blocks.{li}.attn.linears.wo_a.g{g}.lora_' for g in range(start, start + 4)]
                a = np.stack([weights[key + 'a'] for key in keys])
                b = np.stack([weights[key + 'b'] for key in keys])
                x = bf16(rng.standard_normal((17, 4, 4096)))
                base = bf16(rng.normal(0, 0.001, (17, 4 * 1024)))
                base[0, ::2] = 0
                project(proc, x, a, b, base, False)
            print(f'L{li} wo_a g0..7: 1/5/17 rows passed')
            continue
        site = 'ffn.shared_experts.' + target[6:] if target.startswith('shexp_') else 'attn.linears.' + target
        key = f'blocks.{li}.{site}.lora_'
        a, b = weights[key + 'a'], weights[key + 'b']
        x = bf16(rng.standard_normal((17, a.shape[0])))
        base = rng.normal(0, 0.001, (17, b.shape[1])).astype('<f4')
        base[0, ::2] = 0
        if target in ('wo_b', 'shexp_w2'):
            # Rank-local A slices must sum to the *unsharded* update, with
            # neither a second scale nor a rounding of either partial.
            shared = None
            if target == 'shexp_w2' and manifest['lora_rank'] == 16:
                shared = rng.normal(0, 0.001, base.shape).astype('<f4')
            parts = [project(proc, xx, aa, b, base / 2, True, shared)
                     for xx, aa in zip(np.hsplit(x, 2), np.vsplit(a, 2))]
            ref = base + 2.0 * ((widen(x).astype(np.float64) @ a) @ b)
            if shared is not None:
                ref += 2 * shared
            np.testing.assert_allclose(parts[0] + parts[1], ref, rtol=2e-6, atol=1e-8)
        else:
            fp32 = target in ('shexp_w1', 'shexp_w3')
            shards = 2 if fp32 or target == 'wq_b' else 1
            for bb, yy in zip(np.hsplit(b, shards), np.hsplit(base if fp32 else bf16(base), shards)):
                project(proc, x, a, bb, yy, fp32)
        print(f'L{li} {target}: 1/5/17 rows passed')


def main():
    if len(sys.argv) != 2 or not sys.argv[1]:
        raise SystemExit('set ADAPTER=/path/to/tiny-erc1-or-1214-loop')
    root = Path(sys.argv[1])
    raw = (root / 'loop.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() not in {
        '44c8253a6fef681b72994b029c0102c208524dc47ef2c04b71f7020b85ce8e47',
        'f7ff424da6069037e3fc8e03f5dd7e62bdff62354fd87cfd13b639bee64fa05a',
    }:
        raise ValueError('not the pinned TinyERC1 or Mixture88 1214 manifest')
    manifest = json.loads(raw)
    with subprocess.Popen(['build/lora', 'build/decode.hsaco'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        compare(proc, root, manifest, 'core', manifest['core'][0])
        compare(proc, root, manifest, 'coda', 37)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit('LoRA kernel runner failed')


if __name__ == '__main__':
    main()
