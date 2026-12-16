"""Single-row Loom projections for DeepSeek V4.1's TP2 rank-cache strips.

TensorFold's loader already groups eight N tiles per 128-column strip and
rotates the input to fp16. Do not transpose again or apply suh twice.
"""


def _kernel(name, groups_per_strip, args, body, threads):
    return f'''kernel.def export("{name}") @{name}(%strips: index) {{
  %factor = index.constant {groups_per_strip} : index
  %groups = index.mul %strips, %factor : index
  %threads = index.constant {threads} : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%count: index, {', '.join('%'+a+': buffer' for a in args)}) {{
  %blocks = index.assume %count [range(%count, 1, 505)] : index
  %gx = kernel.workgroup.id<x> : index
  %factor = index.constant {groups_per_strip} : index
  %block = index.div %gx, %factor : index
  %strip = index.assume %block [lt(%block, %blocks)] : index
  %group = index.rem %gx, %factor : index
  %lane = kernel.workitem.id<x> : index
  %step = index.constant {threads} : index
  %start = index.mul %group, %step : index
  %ordinal = index.add %start, %lane : index
  %job = index.assume %ordinal [range(%ordinal, 0, {groups_per_strip*threads-1})] : index
  %off = index.constant 0 : offset
{body}
  kernel.return
}}
'''


def _butterfly(lines, values, prefix):
    """Sylvester stages in the exact f32 order the rotations already use."""
    lanes = len(values)
    for bit in range(lanes.bit_length() - 1):
        stage = []
        for i in range(lanes):
            lo, hi = i & ~(1 << bit), i | (1 << bit)
            result = f'%{prefix}{bit}_{i}'
            op = 'addf' if lo == i else 'subf'
            lines.append(f'  {result} = scalar.{op} {values[lo]}, {values[hi]} : f32')
            stage.append(result)
        values = stage
    return values


def finish(sk, wk, dtype):
    """Reduce wave partials, then splits, in glinear order. H128 stays in one wave."""
    src = f'view<[%blocks]x{sk*wk}x128xf32>'
    dst = f'view<[%blocks]x128x{dtype}>'
    side = 'view<[%blocks]x128xf16>'
    lines = [f'  %src = buffer.view %x[%off] : buffer -> {src}',
             f'  %dst = buffer.view %y[%off] : buffer -> {dst}',
             f'  %sv = buffer.view %side[%off] : buffer -> {side}',
             '  %four = index.constant 4 : index',
             '  %base = index.mul %job, %four : index',
             '  %width = scalar.constant 32 : i32',
             '  %norm = scalar.constant 0.08838834764831845 : f32']
    for j in range(4):
        lines += [f'  %d{j} = index.constant {j} : index',
                  f'  %pos{j} = index.add %base, %d{j} : index',
                  f'  %i{j} = index.assume %pos{j} [range(%pos{j}, 0, 127)] : index']
    total = None
    for s in range(sk):
        for w in range(wk):
            slot = s*wk+w
            lines.append(f'  %slot{slot} = index.constant {slot} : index')
            for j in range(4):
                lines.append(f'  %v{slot}_{j} = view.load %src[%strip, %slot{slot}, %i{j}] : {src} -> f32')
            if w:
                for j in range(4):
                    lines.append(f'  %a{slot}_{j} = scalar.addf {partial[j]}, %v{slot}_{j} : f32')
            partial = [f"%{'a' if w else 'v'}{slot}_{j}" for j in range(4)]
        if total is None:
            total = partial
        else:
            for j in range(4):
                lines.append(f'  %t{s}_{j} = scalar.addf {total[j]}, {partial[j]} : f32')
            total = [f'%t{s}_{j}' for j in range(4)]
    values = _butterfly(lines, total, 'b')
    for m in (1, 2, 4, 8, 16):
        lines += [f'  %dist{m} = scalar.constant {m} : i32',
                  f'  %mod{m} = index.constant {2*m} : index',
                  f'  %bit{m} = index.constant {m} : index',
                  f'  %lane{m} = index.rem %job, %mod{m} : index',
                  f'  %upper{m} = index.cmp uge, %lane{m}, %bit{m} : index']
        for j, v in enumerate(values):
            p = f'{m}_{j}'
            lines += [f'  %o{p}, %ok{p} = kernel.subgroup.shuffle<xor> {v}, %dist{m}, %width : f32, i32, i32',
                      f'  %neg{p} = scalar.negf {v} : f32',
                      f'  %own{p} = scf.select %upper{m}, %neg{p}, {v} : f32',
                      f'  %h{p} = scalar.addf %o{p}, %own{p} : f32']
            values[j] = f'%h{p}'
    for j, v in enumerate(values):
        lines += [f'  %s{j} = view.load %sv[%strip, %i{j}] : {side} -> f16',
                  f'  %f{j} = scalar.extf %s{j} : f16 to f32',
                  f'  %n{j} = scalar.mulf {v}, %norm : f32',
                  f'  %z{j} = scalar.mulf %n{j}, %f{j} : f32']
        value = f'%z{j}'
        if dtype == 'bf16':
            lines.append(f'  %y{j} = scalar.fptrunc {value} : f32 to bf16')
            value = f'%y{j}'
        lines.append(f'  view.store {value}, %dst[%strip, %i{j}] : {dtype}, {dst}')
    return _kernel(f'finish_s{sk}_w{wk}_{dtype}', 1, ['x', 'side', 'y'], '\n'.join(lines), 32)


# Dot the four bytes of state * 0x83dcd12d with ones. Their sum fits in
# ten bits, so adding it to 0x3c00 encodes exactly 1 + sum/1024 in f16.
# The single half FMA is the original mul1 codebook's only rounding.
MUL1_CONSTANTS = '''  %mult = scalar.constant -2082680531 : i32
  %ones = scalar.constant 1 : i8
  %onesv = vector.splat %ones : vector<4xi8>
  %base16 = scalar.constant 15360 : i32
  %seed = vector.splat %base16 : vector<1xi32>
  %slope = scalar.constant 6.9296875 : f16
  %bias = scalar.constant -10.3828125 : f16'''


def mul1(r):
    return f'''    %p{r} = scalar.muli %state{r}, %mult : i32
    %pvec{r} = vector.splat %p{r} : vector<1xi32>
    %bytes{r} = vector.bitcast %pvec{r} : vector<1xi32> to vector<4xi8>
    %dot{r} = vector.dot4i<u8u8> %bytes{r}, %onesv, %seed : vector<4xi8>, vector<4xi8>, vector<1xi32>
    %halves{r} = vector.bitcast %dot{r} : vector<1xi32> to vector<2xf16>
    %half{r} = vector.extract %halves{r}[0] : vector<2xf16> -> f16
    %val{r} = scalar.fmaf %half{r}, %slope, %bias : f16'''


def matvec(k, bits, parts):
    if not k or k % (32*parts) or bits not in (4, 5, 6):
        raise ValueError('unsupported EXL3 geometry')
    words = bits * 8
    w = f'view<[%blocks]x{k//16}x8x{words}xi32>'
    unroll = 2
    # One lane per column and contiguous K partition, with the two
    # half-tile accumulators of the kit's v_dot2 path kept independent.
    xview = f'view<{k}xf16>'
    out = f'view<[%blocks]x{parts}x128xf32>'
    body = f'''  %xv = buffer.view %x[%off] : buffer -> {xview}
  %wv = buffer.view %packed[%off] : buffer -> {w}
{MUL1_CONSTANTS}
  %yv = buffer.view %y[%off] : buffer -> {out}
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %skip_bits = index.constant {4*bits} : index
  %eight = index.constant 8 : index
  %sixteen = index.constant 16 : index
  %limit = index.constant {k//16//parts} : index
  %columns = index.constant 128 : index
  %part = index.div %job, %columns : index
  %column = index.rem %job, %columns : index
  %first = index.mul %part, %limit : index
  %tiles = index.constant {k//16} : index
  %stride = index.constant {bits} : index
  %words = index.constant {words} : index
  %last = index.constant {words-1} : index
  %empty = scalar.constant 0.0 : f32
  %mask = scalar.constant 65535 : i32
  %one32 = scalar.constant 1 : i32
  %maxshift = scalar.constant 31 : i32
  %ct0 = index.div %column, %sixteen : index
  %ct = index.assume %ct0 [range(%ct0, 0, 7)] : index
  %col = index.rem %job, %sixteen : index
  %cl = index.rem %col, %eight : index
  %ch = index.div %col, %eight : index
  %base = index.mul %cl, %stride : index
  %before = index.add %base, %last : index
  %prev = index.rem %before, %words : index
  %offset = index.mul %ch, %skip_bits : index
  %left = index.cast %offset : index to i32
  %right = scalar.subi %maxshift, %left : i32
  %unroll = index.constant {unroll} : index
  %sum0, %sum1 = scf.for %i = [%zero to %limit step %unroll](%acc0 = %empty : f32, %acc1 = %empty : f32) -> (f32, f32) {{
    %tile = index.add %first, %i : index
    %rt0 = index.assume %tile [lt(%tile, %tiles)] : index'''
    lines = [body, '    %start_k = index.mul %rt0, %sixteen : index']
    for z in range(bits+1):
        addr = '%prev'
        if z:
            lines += [f'    %d{z} = index.constant {z-1} : index',
                      f'    %raw{z} = index.add %base, %d{z} : index']
            addr = f'%raw{z}'
        lines.append(f'    %idx{z} = index.assume {addr} [range({addr}, 0, {words-1})] : index')
    lines += ['    %next = index.add %tile, %one : index',
              '    %rt1 = index.assume %next [lt(%next, %tiles)] : index']
    acc = ['%acc0', '%acc1']
    for tile in range(unroll):
        first = tile*(bits+1)
        for z in range(bits+1):
            lines.append(f'    %word{first+z} = view.load %wv[%strip, %rt{tile}, %ct, %idx{z}] : {w} -> i32')
        for z in range(first, first+bits):
            # Split the right shift so a zero left shift never shifts by 32.
            lines += [f'    %top{z} = scalar.shli %word{z}, %left : i32',
                      f'    %tmp{z} = scalar.shrui %word{z+1}, %one32 : i32',
                      f'    %low{z} = scalar.shrui %tmp{z}, %right : i32',
                      f'    %win{z} = scalar.ori %top{z}, %low{z} : i32']
        lines.append(f'    %win{first+bits} = scalar.shli %word{first+bits}, %left : i32')
    # The trellis wraps at each tile, but the accumulator must not.
    for r in range(16*unroll):
        tile, row = divmod(r, 16)
        pos = 8*((row%8)//2) + 2*(row//8) + row%2
        q, shift = divmod((pos+1)*bits, 32)
        q += tile*(bits+1)
        value = f'%win{q}'
        if shift:
            lines += [f'    %sh{r} = scalar.constant {32-shift} : i32',
                      f'    %lo{r} = scalar.shrui %win{q+1}, %sh{r} : i32']
            value = f'%lo{r}'
            if shift < 16:
                lines += [f'    %ls{r} = scalar.constant {shift} : i32',
                          f'    %hi{r} = scalar.shli %win{q}, %ls{r} : i32',
                          f'    %pair{r} = scalar.ori %hi{r}, %lo{r} : i32']
                value = f'%pair{r}'
        lines += [f'    %state{r} = scalar.andi {value}, %mask : i32',
                  mul1(r),
                  f'    %r{r} = index.constant {r} : index',
                  f'    %j{r} = index.add %start_k, %r{r} : index',
                  f'    %k{r} = index.assume %j{r} [range(%j{r}, 0, {k-1})] : index',
                  f'    %h{r} = view.load %xv[%k{r}] : {xview} -> f16']
        if r % 2:
            half = row // 8
            for pair, src in [('x', 'h'), ('w', 'val')]:
                lines += [f'    %{pair}a{r} = vector.splat %{src}{r-1} : vector<2xf16>',
                          f'    %{pair}p{r} = vector.insert %{src}{r} into %{pair}a{r}[1] : f16, vector<2xf16>']
            lines += [f'    %prev{r} = vector.splat {acc[half]} : vector<1xf32>',
                      f'    %pairdot{r} = vector.dot2f %xp{r}, %wp{r}, %prev{r} : vector<2xf16>, vector<2xf16>, vector<1xf32>',
                      f'    %next{r} = vector.extract %pairdot{r}[0] : vector<1xf32> -> f32']
            acc[half] = f'%next{r}'
    body = '\n'.join(lines) + f'''
    scf.yield {acc[0]}, {acc[1]} : f32, f32
  }}
  %sum = scalar.addf %sum0, %sum1 : f32
  view.store %sum, %yv[%strip, %part, %column] : f32, {out}'''
    return _kernel(f'mul1_{k}_k{bits}_p{parts}', 4*parts, ['x', 'packed', 'y'], body, 32)


if __name__ == '__main__':
    for k, bits, parts in ((5120, 5, 32), (5120, 6, 32), (4096, 5, 32),
                           (3072, 4, 8), (3072, 5, 8), (1280, 6, 8), (5120, 6, 8)):
        print(matvec(k, bits, parts))
    for sk, wk in ((8, 4), (2, 4), (1, 8)):
        for dtype in ('f32', 'bf16'):
            print(finish(sk, wk, dtype))
