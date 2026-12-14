"""Compare single-row Loom projections with the deployed DS4.1 HIP kit."""
import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct
import subprocess

import numpy as np


INPUTS = Path.home() / 'models/tf-port/inputs-tp2-c178a012'
KIT = Path.home() / 'tfp/deploy/0145d7f1e594/native-hip/share/tensorfold/hip/gfx1151/dsv41'


def oracle():
    manifest = json.loads((KIT / 'manifest.json').read_bytes())
    if manifest['abi_version'] != 1 or manifest['arch'] != 'gfx1151':
        raise ValueError('incompatible deployed HIP kit')
    obj, = (o for o in manifest['objects'] if o['origin'] == 'exl3.hip')
    path = KIT / obj['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != obj['sha256']:
        raise ValueError(f'wrong oracle digest: {path}')
    return path


def cases(rank):
    # cache key, K, bits, full local N, first strip, strip count, SK, WK.
    # SK/WK are exl3_linear.zig plan(K, full local N), before slicing.
    def shard(width):
        return (rank * width, (rank + 1) * width)

    for layer, bits in [(0, 6), (1, 5)]:
        yield f'layers.{layer}.attn.wq_a|None|None', 5120, bits, 1280, 2 + rank, 3, 8, 4
        yield f'layers.{layer}.attn.wkv|None|None', 5120, bits, 512, rank * 2, 2, 8, 4
    yield f'layers.0.attn.wo_b|None|{shard(4096)}', 4096, 5, 5120, 38, 2, 8, 4
    yield 'layers.2.attn.indexer.wq_b|None|None', 1280, 5, 4096, 7 + rank, 3, 2, 4
    for layer, bits in [(1, 5), (14, 4)]:
        yield f'layers.{layer}.engram.wkv|None|{shard(3072)}', 3072, bits, 25600, 99, 2, 1, 8
    yield f'head|{shard(64640)}|None', 5120, 6, 64640, 252, 1, 1, 8


def offsets(cache, report, fixtures):
    with cache.open('rb') as f:
        end = f.seek(-16, 2)
        at, magic = struct.unpack('<Q8s', f.read(16))
        if magic != b'TFDSRK01' or at != report['data_bytes'] or end - at != report['index_bytes']:
            raise ValueError(f'invalid rank-cache footer: {cache}')
        f.seek(at)
        wanted = {case[0] for case in fixtures}
        index = {name: fields for name, *fields in json.loads(f.read(end - at))
                 if name.rsplit('|', 1)[0] in wanted}

    def offset(name, dtype, shape):
        kind, dims, pos, size = index[name]
        if (kind, dims, size) != (dtype, shape, 2 * prod(shape)) or not 0 <= pos <= at - size:
            raise ValueError(f'unexpected tensor layout: {name}')
        return pos

    yield str(len(fixtures))
    for key, k, bits, width, start, count, sk, wk in fixtures:
        if not 0 <= start < start + count <= width // 128:
            raise ValueError(f'invalid strip range: {key}')
        tr = offset(key + '|tr', 'int16', [k // 16, width // 16, 16 * bits])
        suh = offset(key + '|suh', 'float16', [k])
        svh = offset(key + '|svh', 'float16', [width])
        yield f'{k} {bits} {width} {start} {count} {sk} {wk} {tr} {suh} {svh}'


def errors(ref, out):
    ref = ref.astype(np.float64)
    delta = ref - out
    norm = np.linalg.norm(ref)
    return (np.linalg.norm(delta) / norm if norm else np.inf), np.abs(delta).max()


def grade(raw, label, n):
    ref, out = np.frombuffer(raw, '<f4', 2 * n).reshape(2, n)
    packed = np.frombuffer(raw, '<u2', 2 * n, 8 * n).reshape(2, n)
    ref_b, out_b = (packed.astype('<u4') << 16).view('<f4')
    if not all(np.isfinite(v).all() for v in (ref, out, ref_b, out_b)):
        print(f'FAIL {label}: nonfinite output')
        return False

    # Dot pairs, split reduction and Hadamard order must match the HIP kit.
    f_err, f_max = errors(ref, out)
    b_err, b_max = errors(ref_b, out_b)
    # conversion.float_formats: the bf16 epilogue must actually round to
    # nearest even, not merely fall within the linear's statistical budget.
    u = out.view('<u4')
    rne = (u + 0x7fff + ((u >> 16) & 1)) >> 16
    bad_round = np.count_nonzero(rne != packed[1])
    moved = np.count_nonzero(packed[0] != packed[1])
    passed = f_max == 0 and not moved and not bad_round
    # Negative control: these strips must expose a column-indexing error.
    if errors(ref, np.roll(out, 1))[0] <= 1e-5:
        raise ValueError(f'{label}: shifted columns escaped the f32 gate')
    print(f'{"PASS" if passed else "FAIL"} {label} '
          f'f32 nrmse={f_err:.3g} max_abs={f_max:.3g} '
          f'bf16 nrmse={b_err:.3g} max_abs={b_max:.3g} changed={moved}/{n} bad_rne={bad_round}')
    return passed


def main():
    manifest = json.loads((INPUTS / 'inputs_manifest.json').read_bytes())
    checkpoint = manifest['declared_checkpoint']
    if (manifest['synthetic_fixture'] or manifest['status'] != 'pass' or checkpoint['codebook'] != 'mul1'
            or checkpoint['revision'] != 'c178a01284fc5c0e859d8668cffaac81ca8f4042'):
        raise ValueError('expected the prepared c178a012 mul1 checkpoint')
    args = ['build/compare', oracle()]
    commands, expected = [], []
    for rank in (0, 1):
        entry, = (e for e in manifest['rank_caches'] if e['rank'] == rank)
        cache = INPUTS / entry['file']
        report = entry['build']['report']
        if (report['rank'], report['world'], report['file']) != (rank, 2, cache.name):
            raise ValueError(f'wrong TP2 cache: {cache}')
        args.append(cache)
        fixtures = list(cases(rank))
        if os.getenv('PROFILE_EXL3'):
            fixtures = [(key, k, b, n, 0, n // 128, sk, wk)
                        for key, k, b, n, _, _, sk, wk in fixtures]
        commands.extend(offsets(cache, report, fixtures))
        for key, k, bits, _, first, count, _, _ in fixtures:
            expected.append((f'rank{rank} {key.split("|")[0]} K={k} bits={bits} strips={first}+{count}', 128 * count))
    raw = memoryview(subprocess.check_output(args, input=('\n'.join(commands) + '\n').encode()))
    if not expected or len(raw) != sum(12 * n for _, n in expected):
        raise ValueError(f'incomplete HIP comparison: {len(raw)} output bytes')
    passed = 0
    for label, n in expected:
        passed += grade(raw[:12 * n], label, n)
        raw = raw[12 * n:]
    print(f'Loom vs deployed glinear: {passed}/{len(expected)} single-row projections passed')
    return int(passed != len(expected))


if __name__ == '__main__':
    raise SystemExit(main())
