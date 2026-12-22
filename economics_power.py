"""Read both ranks' amdgpu hwmon sensors. Not wall power or per-process attribution."""
from concurrent.futures import ThreadPoolExecutor
import select
import shlex
import socket
import subprocess
import sys
import threading
import time


NODES = ('strix4', 'strix3')
PERIOD = 0.1
# The remote side is read-only. Echoing a sample per ping lets us use the client's
# monotonic clock for both ranks without assuming synchronized host clocks.
READER = '''
from pathlib import Path
import socket, sys
sensors = [p for p in Path('/sys/class/hwmon').glob('hwmon*')
           if (p / 'name').read_text().strip() == 'amdgpu']
if len(sensors) != 1:
    sys.exit('Expected one amdgpu sensor')
for name in ('power1_average', 'power1_input'):
    sensor = sensors[0] / name
    try:
        if int(sensor.read_text()) > 0:
            break
    except (OSError, ValueError):
        continue
else:
    sys.exit('No amdgpu power reading')
print(socket.gethostname().split('.')[0], sensor)
for line in sys.stdin:
    print(int(sensor.read_text()))
'''


def read_line(proc, timeout):
    if not select.select([proc.stdout], [], [], timeout)[0]:
        raise TimeoutError('sensor timeout')
    line = proc.stdout.readline()
    if not line:
        raise OSError('sensor unavailable or SSH failed')
    return line.strip()


def sample(node, ready, stop):
    samples = []
    result = dict(samples=samples, error=None)
    if socket.gethostname().split('.')[0] == node:
        cmd = [sys.executable, '-uc', READER]
    else:
        cmd = ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
               '-oUpdateHostKeys=no', '-oConnectTimeout=3', node,
               shlex.join(['python3', '-uc', READER])]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True) as proc:
            try:
                host, result['source'] = read_line(proc, 6).split()
                if host != node:
                    raise ValueError(f'wrong sensor host: {host}')
                while True:
                    final = stop.is_set()
                    start = time.monotonic()
                    proc.stdin.write('\n')
                    proc.stdin.flush()
                    microwatts = int(read_line(proc, 1))
                    end = time.monotonic()
                    if microwatts <= 0 or end - start > PERIOD:
                        raise ValueError('invalid or delayed reading')
                    samples.append([(start + end) / 2, microwatts / 1e6])
                    ready.set()
                    if final:
                        break
                    stop.wait(PERIOD)
            finally:
                proc.kill()
    except (OSError, ValueError) as exc:
        result['error'] = str(exc)
    finally:
        ready.set()
    return result


def integrate(samples, duration):
    """Trapezoids clipped to the measured batch, no extrapolation across gaps."""
    if len(samples) < 2 or samples[0][0] > 0 or samples[-1][0] < duration:
        return None
    joules = 0.0
    for (t, p), (u, q) in zip(samples, samples[1:]):
        a, b = max(t, 0), min(u, duration)
        if b <= a:
            continue
        if u - t > 3 * PERIOD:
            return None
        joules += (b - a) * (p + (q - p) * ((a + b) / 2 - t) / (u - t))
    return joules


def measure(work):
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=len(NODES)) as pool:
        ready = {node: threading.Event() for node in NODES}
        readers = {node: pool.submit(sample, node, ready[node], stop) for node in NODES}
        try:
            for event in ready.values():
                event.wait()
            start = time.monotonic()
            rows = work(start)
            duration = time.monotonic() - start
        finally:
            stop.set()
    nodes = {node: reader.result() for node, reader in readers.items()}
    for result in nodes.values():
        for point in result['samples']:
            point[0] -= start
        result['joules'] = None
        if not result['error']:
            result['joules'] = integrate(result['samples'], duration)
            if result['joules'] is None:
                result['error'] = 'insufficient sample coverage'
    return rows, duration, nodes


def pair_joules(nodes):
    readings = [nodes[node]['joules'] for node in NODES]
    return sum(readings) if None not in readings else None
