#!/usr/bin/env python3
"""Build N disjoint-token 65,536-token novel prompts from real text via tokenizer.json ByteLevel BPE.

Guarantees:
- every prompt is exactly 65,536 integer token IDs in [0, 128000)
- blocks of 1,024 tokens are disjoint across ALL prompts (no prompt shares a 1,024-token passage with any other)
- a unique random 32-token salt prefix makes position-0..63 prefixes pairwise disjoint
"""
import json
import random
import regex
import sys

tok_path, corpus_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
N_PROMPTS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 20261223
L = 65536

d = json.load(open(tok_path))
m = d['model']
vocab = m['vocab']
inv = {v: k for k, v in vocab.items()}
merges = []
for x in m['merges']:
    if isinstance(x, str):
        a, b = x.split(' ', 1)
    else:
        a, b = x
    merges.append((a, b))
rank = {p: i for i, p in enumerate(merges)}

# Extract regex pattern from pre_tokenizer Sequence (ByteLevel Split)
patterns = []
def find_re(node):
    if isinstance(node, dict):
        if node.get('type') == 'Split' and 'pattern' in node:
            p = node['pattern']
            patterns.append(p.get('Regex') or p.get('String'))
        for v in node.values():
            find_re(v)
    elif isinstance(node, list):
        for v in node:
            find_re(v)
find_re(d.get('pre_tokenizer'))
pat = None
for p in patterns:
    if p and '\\p{L}' in p and len(p) > 60:
        pat = p
        break
assert pat is not None, f'word pre-tokenizer regex not found among {patterns}'
if pat is None:
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
byte_enc = {b: chr(c) for b, c in zip(bs, cs)}
rx = regex.compile(pat)

piece_cache = {}
def bpe_piece(piece):
    if piece in piece_cache:
        return piece_cache[piece]
    syms = list(piece)
    while len(syms) > 1:
        best_i, best_r = -1, None
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best_r is None or r < best_r):
                best_i, best_r = i, r
        if best_i < 0:
            break
        syms[best_i:best_i + 2] = [syms[best_i] + syms[best_i + 1]]
    out = []
    for s in syms:
        tid = vocab.get(s)
        if tid is None:
            # fallback to single bytes
            out.extend(vocab[byte_enc[b]] for b in s.encode('utf-8') if byte_enc[b] in vocab)
        else:
            out.append(tid)
    piece_cache[piece] = out
    return out

text = open(corpus_path, errors='ignore').read()
ids = []
# tokenize paragraph chunks for speed
paras = [p for p in text.split('\n') if p.strip()]
rnd = random.Random(SEED)
rnd.shuffle(paras)
for i, p in enumerate(paras):
    for mtc in rx.finditer(p):
        s = ''.join(byte_enc[b] for b in mtc.group(0).encode('utf-8'))
        ids.extend(bpe_piece(s))
    if len(ids) > N_PROMPTS * L * 2:
        break
uniq_ids = len(set(ids))
print(f'Tokenized pool: {len(ids)} real BPE tokens from {len(piece_cache)} unique pieces, {uniq_ids} distinct vocab ids', flush=True)
assert uniq_ids > 10000, f'too few distinct vocab ids ({uniq_ids}) — tokenizer split wrong'
cap = N_PROMPTS * L * 2
ids = ids[:max(cap, 880000)]

BLK = 1024
nblocks = len(ids) // BLK
blocks = list(range(nblocks))
rnd.shuffle(blocks)
need = N_PROMPTS * (L // BLK)
assert len(blocks) >= need, f'Need {need} blocks but only have {nblocks}'

prompts = []
used_first = set()
for k in range(N_PROMPTS):
    arr = []
    # unique 32-token prefix salt from vocab range (avoid special tokens >= 128000)
    salt = [rnd.randint(200, 100000) for _ in range(32)]
    arr.extend(salt)
    sel = blocks[k * (L // BLK):(k + 1) * (L // BLK)]
    for b in sel:
        arr.extend(ids[b * BLK:(b + 1) * BLK])
    arr = arr[:L]
    assert len(arr) == L
    used_first.add(tuple(arr[:256]))
    prompts.append(arr)
assert len(used_first) == N_PROMPTS, 'prompt prefixes not pairwise unique'
json.dump({'length': L, 'prompts': prompts}, open(out_path, 'w'))
print(f'Wrote {N_PROMPTS} disjoint {L}-token prompts to {out_path}', flush=True)
