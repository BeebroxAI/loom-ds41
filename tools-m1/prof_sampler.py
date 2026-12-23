#!/usr/bin/env python3
"""Lightweight per-node sampler (0.25s) reading only /proc and /sys: GPU, RAM/reclaim, NVMe, RDMA, CPU, engine process IO/CPU."""
import glob
import json
import os
import sys
import time

out_path = sys.argv[1]
stop_file = sys.argv[2]


def read_int(p):
    try:
        with open(p) as f:
            return int(f.read().strip())
    except Exception:
        return None


def find_file(patterns):
    for pat in patterns:
        for p in glob.glob(pat):
            return p
    return None


hwmon_base = None
for h in sorted(glob.glob('/sys/class/hwmon/hwmon*')):
    try:
        if open(os.path.join(h, 'name')).read().strip() == 'amdgpu':
            hwmon_base = h
            break
    except Exception:
        pass

pp_dir = find_file(['/sys/class/drm/card1/device/pp_dpm_sclk', '/sys/class/drm/card0/device/pp_dpm_sclk'])
gpu_busy_p = find_file(['/sys/class/drm/card1/device/gpu_busy_percent', '/sys/class/drm/card0/device/gpu_busy_percent'])
rdma_c = '/sys/class/infiniband/rocep101s0/ports/1/counters'

pids = {}
pids_time = 0.0


def find_pids(now):
    global pids, pids_time
    if now - pids_time < 5.0 and pids:
        return pids
    pids_time = now
    found = {}
    for d in glob.glob('/proc/[0-9]*'):
        try:
            comm = open(os.path.join(d, 'comm')).read().strip()
        except Exception:
            continue
        if comm in ('tensorfold-nati', 'tf-dsv41-lanes'):
            found[d.split('/')[2]] = comm
    pids = found
    return found


with open(out_path, 'w', buffering=1) as out:
    while not os.path.exists(stop_file):
        t = time.time()
        rec = {'t': t}
        if hwmon_base:
            rec['pw_w'] = (read_int(os.path.join(hwmon_base, 'power1_average')) or 0) / 1e6
            rec['temp_c'] = (read_int(os.path.join(hwmon_base, 'temp1_input')) or 0) / 1000.0
        if gpu_busy_p:
            rec['gpu_busy'] = read_int(gpu_busy_p)
        if pp_dir:
            try:
                for line in open(pp_dir):
                    if '*' in line:
                        rec['sclk_mhz'] = float(line.split()[1].replace('Mhz', '').replace('Mhz*', ''))
            except Exception:
                pass
        mem = {}
        try:
            for line in open('/proc/meminfo'):
                k = line.split()[0]
                if k in ('MemAvailable:', 'Cached:', 'SwapFree:'):
                    mem[k[:-1]] = int(line.split()[1])
        except Exception:
            pass
        rec['mem_avail_mb'] = mem.get('MemAvailable', 0) // 1024
        rec['cached_mb'] = mem.get('Cached', 0) // 1024
        rec['swap_free_mb'] = mem.get('SwapFree', 0) // 1024
        vm = {}
        try:
            for line in open('/proc/vmstat'):
                p = line.split()
                if p[0] in ('pswpin', 'pswpout', 'allocstall_normal', 'pgsteal_direct'):
                    vm[p[0]] = int(p[1])
        except Exception:
            pass
        rec['vm'] = vm
        try:
            for line in open('/proc/diskstats'):
                p = line.split()
                if p[2] == 'nvme0n1':
                    # fields: 3=reads done, 5=sectors read, 6=ms reading, 8=ios in flight
                    rec['nvme'] = [int(p[3]), int(p[5]) * 512, int(p[6]), int(p[11])]
        except Exception:
            pass
        rec['rdma_xmit_b'] = read_int(os.path.join(rdma_c, 'port_xmit_data'))
        rec['rdma_rcv_b'] = read_int(os.path.join(rdma_c, 'port_rcv_data'))
        rec['rdma_xmit_pkt'] = read_int(os.path.join(rdma_c, 'port_xmit_packets'))
        rec['rdma_rcv_pkt'] = read_int(os.path.join(rdma_c, 'port_rcv_packets'))
        ps = find_pids(t)
        procs = {}
        for pid, name in ps.items():
            try:
                st = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
                ut_st = (int(st[11]) + int(st[12])) / os.sysconf('SC_CLK_TCK')  # st[11]=utime(14-3)
                thr = int(st[17])
                io = {}
                for line in open(f'/proc/{pid}/io'):
                    k, v = line.split(':')
                    if k in ('read_bytes', 'syscr', 'rchar'):
                        io[k] = int(v)
                procs[pid] = {'name': name, 'cpu_s': ut_st, 'threads': thr, 'read_bytes': io.get('read_bytes', 0), 'syscr': io.get('syscr', 0), 'rchar': io.get('rchar', 0)}
            except Exception:
                pass
        rec['procs'] = procs
        try:
            rec['load1'] = os.getloadavg()[0]
        except Exception:
            rec['load1'] = 0
        out.write(json.dumps(rec) + '\n')
        time.sleep(0.25)
