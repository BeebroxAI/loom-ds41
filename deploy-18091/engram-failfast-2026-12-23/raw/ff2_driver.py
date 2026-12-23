#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time, threading, urllib.request, urllib.error

BASE = "http://127.0.0.1:18143"
OUT = sys.argv[1]
D = os.path.expanduser("~/loom/sched-20261220/m1")
ARMUNIT = "dsv41-ff-arm"

# Build pair-ff.sh: rank-1-only LD_PRELOAD at engine exec line
s = open(f"{D}/pair-p65.sh").read()
old = 'taskset -c "$ENGINE_CPUS" env -i "${SERVE_ENV[@]}" "${SERVE_CMD[@]}" </dev/null >&2 &'
new = ('if [[ $RANK == 1 ]]; then taskset -c "$ENGINE_CPUS" env -i "${SERVE_ENV[@]}" '
       '"LD_PRELOAD=$HOME/loom/sched-20261220/m1/ff_inject/fault_pread.so" "${SERVE_CMD[@]}" </dev/null >&2 & '
       'else ' + old + ' fi')
assert old in s, "env -i anchor missing"
open(f"{OUT}/pair-ff.sh", "w").write(s.replace(old, new, 1))
os.chmod(f"{OUT}/pair-ff.sh", 0o755)


def sh(cmd, timeout=20):
    try:
        return subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)
    except Exception:
        class R: stdout = ""; stderr = ""; returncode = 1
        return R()


def gone_once():
    r = sh("c0=$(pgrep -c -x tensorfold-nati || true); l0=$(pgrep -c -x tf-dsv41-lanes || true); "
           "echo \"$c0 $l0\"", timeout=5).stdout.split()
    c4 = list(map(int, (r + ["0", "0"])[:2]))
    r3 = sh("ssh -T -o BatchMode=yes -o ConnectTimeout=4 strix3 'c=$(pgrep -c -x tensorfold-nati || true); l=$(pgrep -c -x tf-dsv41-lanes || true); echo \"$c $l\"'", timeout=8).stdout.split()
    r3p = list(map(int, (r3 + ["0", "0"])[:2]))
    ports = sh("ss -H -ltn '( sport = :18143 or sport = :29743 or sport = :29759 )' 2>/dev/null | wc -l").stdout.strip()
    return sum(c4) == 0 and sum(r3p) == 0 and ports == "0"


def clean_and_gone():
    sh("rm -f /tmp/engram_fault_inject /tmp/engram_fault_log /tmp/engram_fault_consumed_*", timeout=5)
    sh("systemctl --user stop dsv41-ff-arm.service 2>/dev/null || true", timeout=25)
    sh("systemctl --user reset-failed dsv41-ff-arm.service 2>/dev/null || true", timeout=10)
    pkill_cmd = "pkill -x tensorfold-nati 2>/dev/null || true; pkill -x tf-dsv41-lanes 2>/dev/null || true"
    sh(pkill_cmd, timeout=10)
    sh("ssh -T -o BatchMode=yes -o ConnectTimeout=5 strix3 'rm -f /tmp/engram_fault_inject /tmp/engram_fault_log; " + pkill_cmd + "'", timeout=12)
    for _ in range(45):
        if gone_once():
            return True
        time.sleep(2)
    return gone_once()


def arm_fault_eio_once():
    sh("ssh -T -o BatchMode=yes strix3 'rm -f /tmp/engram_fault_log'", timeout=10)
    t0 = time.time()
    sh("ssh -T -o BatchMode=yes strix3 'echo EIO > /tmp/engram_fault_inject'", timeout=10)
    return t0


def get_prompt(n):
    data = json.load(open(f"{D}/pf_prompts32.json"))["prompts"]
    for p in data:
        if len(p) >= n + 50:
            return p[:n]
    p = max(data, key=len)
    out = list(p[:n])
    while len(out) < n:
        out += out[: n - len(out)]
    return out


def do_chat():
    body = {
        "model": "dsv41-1214-loom-ab",
        "messages": [{"role": "user", "content": "Compute 11*12. Reply with just the number."}],
        "max_tokens": 16, "temperature": 0, "draft": True, "enable_thinking": False,
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            o = json.loads(r.read().decode())
            return {"ok": True, "content": o["choices"][0]["message"]["content"][:60]}
    except Exception as e:
        return {"ok": False, "err": str(e)[:120]}


def http_blocking(body, timeout, t_ref):
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t_send = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            o = json.loads(r.read().decode())
            return {"ok": True, "status": r.status, "t_done": time.time(), "content": str(o.get("choices", [{}])[0].get("text", ""))[:80]}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "t_done": time.time(), "err": e.read().decode()[:200]}
    except Exception as e:
        return {"ok": False, "status": None, "t_done": time.time(), "err": f"{type(e).__name__}: {e}"}


def http_stream_decode(body, timeout, on_first_token):
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t_send = time.time()
    before, after = 0, 0
    armed = False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                payload = line[5:].strip()
                txt = ""
                try:
                    o = json.loads(payload)
                    ch = (o.get("choices") or [{}])[0]
                    txt = ch.get("text") or ""
                except Exception:
                    pass
                if not armed and txt:
                    armed = True
                    t0 = on_first_token()
                if armed:
                    after += 1
                else:
                    before += 1
            return {"ok": True, "status": 200, "chunks_before": before, "chunks_after": after, "t_end": time.time()}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "chunks_before": before, "chunks_after": after, "t_end": time.time(), "err": e.read().decode()[:200]}
    except Exception as e:
        return {"ok": False, "status": None, "chunks_before": before, "chunks_after": after, "t_end": time.time(), "err": f"{type(e).__name__}: {e}"}


def run_scenario(arm_name, bindir, scen):
    key = f"{arm_name}_{scen}"
    print(f"=== {key} ===", flush=True)
    rec = {}
    for attempt in (1, 2):
        if not clean_and_gone():
            rec["fatal"] = "processes/ports never freed"
            return rec
        envs = [
            "--setenv=TF_DS_DSPARK=1", "--setenv=TF_DS_INTERACTIVE=0", "--setenv=TF_DS_STREAMS=4",
            "--setenv=TF_DS_ENABLE_TINYERC1=1", "--setenv=TF_DS_ENABLE_LOOP_MAX=1", "--setenv=TF_DS_MAX_TOKENS_CAP=8192",
            "--setenv=TF_DS_FILL_SLICE_ROWS=1024",
        ]
        if bindir:
            envs.append(f"--setenv=TF_DS_BIN_DIR={bindir}")
        pair_log = open(f"{OUT}/{key}_attempt{attempt}_pair.log", "w")
        jf = open(f"{OUT}/{key}_user_journal.jsonl", "w")
        jproc = subprocess.Popen(["journalctl", "--user", "-u", "dsv41-ff-arm.service", "-f", "-n", "0", "--no-pager"], stdout=jf, stderr=subprocess.DEVNULL)

        r = subprocess.run(["systemd-run", "--user", f"--unit={ARMUNIT}", "--quiet",
                            "-p", "KillMode=control-group", "-p", "TimeoutStopSec=60",
                            "-p", "LimitMEMLOCK=infinity", "--working-directory=" + os.path.expanduser("~/loom/deepseek-v4.1-flash-1214-18091"),
                            *envs, f"{OUT}/pair-ff.sh", "--serve-compact"], capture_output=True, text=True)
        print(f"{key} attempt {attempt}: systemd-run rc={r.returncode}", flush=True)
        t_start = time.time()
        ready = False
        while time.time() - t_start < 200:
            h = sh(f"curl -fs -m 2 {BASE}/health || true").stdout.replace(" ", "")
            if '"status":"ok"' in h and '"warming":false' in h:
                ready = True
                break
            failed = sh(f"systemctl --user is-failed {ARMUNIT}.service || true").stdout.strip() == "failed"
            if failed:
                break
            time.sleep(2)
        rec["ready"] = ready
        rec["startup_s"] = round(time.time() - t_start, 1)
        print(f"{key} attempt {attempt}: ready={ready} after {rec['startup_s']}s", flush=True)
        if not ready:
            pair_log.close(); jproc.terminate(); jf.close()
            continue

        try:
            rec["pre_smoke"] = do_chat()
            env_s = sh("ssh -T -o BatchMode=yes strix3 'p=$(pgrep -x tf-dsv41-lanes | head -1); cat /proc/$p/environ 2>/dev/null | strings | grep LD_PRELOAD || true'").stdout.strip()
            rec["rank1_ld_preload_env"] = env_s
            print(f"{key} smoke={rec['pre_smoke']} preload={env_s!r}", flush=True)
            if "fault_pread.so" not in env_s:
                rec["fatal"] = "LD_PRELOAD missing on rank 1"
                return rec
            time.sleep(1.5)

            holder = {}
            if scen == "PF_EIO":
                # reference epoch set at arming
                ref = {}
                def run_pf():
                    # submit and block
                    holder["r"] = http_blocking({"prompt": get_prompt(6000), "max_tokens": 32, "temperature": 0, "draft": False}, 100, ref.get("t0", time.time()))
                th = threading.Thread(target=run_pf)
                t_pre = time.time()
                ref["t0"] = t_pre  # will overwrite at fault
                th.start()
                time.sleep(2.0)
                sh("ssh -T -o BatchMode=yes strix3 'rm -f /tmp/engram_fault_log'", timeout=10)
                t0 = arm_fault_eio_once()
                rec["t_fault"] = t0
                deadline = t0 + 50
                t_r0_dead = t_r1_dead = None
                while time.time() < deadline:
                    now = time.time()
                    c0, c1 = int(sh("pgrep -c -x tensorfold-nati || true").stdout.strip() or "0"), 0
                    c1 = int(sh("ssh -T -o BatchMode=yes -o ConnectTimeout=3 strix3 'pgrep -c -x tf-dsv41-lanes || true'", timeout=6).stdout.strip() or "0")
                    if c1 == 0 and t_r1_dead is None: t_r1_dead = now
                    if c0 == 0 and t_r0_dead is None: t_r0_dead = now
                    if t_r0_dead and t_r1_dead and now - t0 > 5:
                        time.sleep(2)
                        break
                    time.sleep(0.15)
                th.join(timeout=70)
                r = holder.get("r", {"err": "hung"})
                rec.update({
                    "http_ok": r.get("ok"), "http_status": r.get("status"), "http_err": r.get("err", ""),
                    "http_content": r.get("content", ""),
                    "http_dt_s": round(r["t_done"] - t0, 3) if "t_done" in r else None,
                    "r1_exit_dt_s": round(t_r1_dead - t0, 3) if t_r1_dead else None,
                    "r0_exit_dt_s": round(t_r0_dead - t0, 3) if t_r0_dead else None,
                })
            else:
                ref = {}
                def on_tok():
                    sh("ssh -T -o BatchMode=yes strix3 'rm -f /tmp/engram_fault_log'", timeout=10)
                    t0 = arm_fault_eio_once()
                    ref["t0"] = t0
                    return t0
                t_end_holder = {}
                def run_dec():
                    holder["r"] = http_stream_decode({"prompt": get_prompt(512), "max_tokens": 192, "temperature": 0, "draft": False, "stream": True}, 100, on_tok)
                th = threading.Thread(target=run_dec)
                th.start()
                t_w = time.time()
                while "t0" not in ref and time.time() - t_w < 40:
                    time.sleep(0.02)
                if "t0" not in ref:
                    rec["error"] = "no streamed token within 40s"
                else:
                    t0 = ref["t0"]
                    deadline = t0 + 50
                    t_r0_dead = t_r1_dead = None
                    while time.time() < deadline:
                        now = time.time()
                        c0 = int(sh("pgrep -c -x tensorfold-nati || true").stdout.strip() or "0")
                        c1 = int(sh("ssh -T -o BatchMode=yes -o ConnectTimeout=3 strix3 'pgrep -c -x tf-dsv41-lanes || true'", timeout=6).stdout.strip() or "0")
                        if c1 == 0 and t_r1_dead is None: t_r1_dead = now
                        if c0 == 0 and t_r0_dead is None: t_r0_dead = now
                        if t_r0_dead and t_r1_dead and now - t0 > 5:
                            time.sleep(2)
                            break
                        time.sleep(0.15)
                    th.join(timeout=70)
                    r = holder.get("r", {"err": "hung"})
                    t_end = r.get("t_end")
                    rec.update({
                        "http_ok": r.get("ok"), "http_status": r.get("status"), "http_err": r.get("err", ""),
                        "chunks_before": r.get("chunks_before"), "chunks_after": r.get("chunks_after"),
                        "http_dt_s": round(t_end - t0, 3) if t_end else None,
                        "r1_exit_dt_s": round(t_r1_dead - t0, 3) if t_r1_dead else None,
                        "r0_exit_dt_s": round(t_r0_dead - t0, 3) if t_r0_dead else None,
                    })

            rec["procs_alive_after"] = [int(sh("pgrep -c -x tensorfold-nati || true").stdout.strip() or "0"),
                                        int(sh("ssh -T -o BatchMode=yes -o ConnectTimeout=3 strix3 'pgrep -c -x tf-dsv41-lanes || true'", timeout=6).stdout.strip() or "0")]
            inj = sh("ssh -T -o BatchMode=yes strix3 'cat /tmp/engram_fault_log 2>/dev/null || true'").stdout
            rec["injected_count"] = len([l for l in inj.splitlines() if l.strip()])
        finally:
            pair_log.close()
            jproc.terminate()
            try: jproc.wait(timeout=5)
            except Exception: jproc.kill()
            jf.close()
            clean_and_gone()
        break
    print(f"{key} result: " + json.dumps(rec)[:600], flush=True)
    return rec


results = {}
for arm_name, bindir in [("M2_stock", ""), ("FailFast", "loom/sched-20261220/bin-failfast")]:
    results[arm_name] = {}
    for scen in ["PF_EIO", "DEC_EIO"]:
        results[arm_name][scen] = run_scenario(arm_name, bindir, scen)
        json.dump(results, open(f"{OUT}/fault_results.json", "w"), indent=2)

print("ALL_FAULT_SCENARIOS_DONE", flush=True)
