#!/usr/bin/env python3
"""A/B 吞吐对比：实例 A（GPU0-2 + node0，:18000）vs 实例 B（GPU3-5 + node8，:18001）。

两条实例配置完全一致（TP3/DCP=3、int8 KV、512k、chunk 4096、MTP 5、util 0.90），
只换设备集与 NUMA 节点，因此差异只来自 socket（CPU/DRAM）与共享资源。
prefill 每次都用**全新随机种子**的 48k prompt，避开前缀缓存假数。

用法：python3 tools/ab_compare.py
环境变量：ONECAT_A_URL / ONECAT_B_URL / ONECAT_A_MODEL / ONECAT_B_MODEL /
          ONECAT_API_KEY_FILE / ONECAT_CMP_PREFILL(默认 4)
"""
import json, os, random, threading, time, urllib.request

INST = [
    ("A gpu0-2+node0", os.environ.get("ONECAT_A_URL", "http://127.0.0.1:18000"),
     os.environ.get("ONECAT_A_MODEL", "qwen4")),
    ("B gpu3-5+node8", os.environ.get("ONECAT_B_URL", "http://127.0.0.1:18001"),
     os.environ.get("ONECAT_B_MODEL", "qwen4b")),
]
KP = int(os.environ.get("ONECAT_CMP_PREFILL", "4"))
AUTH = ""
try:
    AUTH = open(os.environ.get("ONECAT_API_KEY_FILE", "/home/wade/1catrt/.catkey")).read().strip()
except OSError:
    pass
W = ["ledger", "harbor", "quantum", "meadow", "cobalt", "cipher", "willow", "orbit", "granite", "falcon"]


def mk(chars, seed):
    s = seed

    def rnd():
        nonlocal s
        s = (s * 1664525 + 1013904223) % (2 ** 32)
        return s / 2 ** 32

    out, n, tot = [], 0, 0
    while tot < chars:
        p = "Rec %d #%d %s-%s q%d" % (n, int(rnd() * 1e9), W[int(rnd() * len(W))], W[int(rnd() * len(W))], int(rnd() * 997))
        out.append(p)
        tot += len(p) + 1
        n += 1
    return " ".join(out)


def post(base, model, prompt, mt, seed=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    h = {"Content-Type": "application/json"}
    if AUTH:
        h["Authorization"] = "Bearer " + AUTH
    r = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=3600) as f:
        j = json.loads(f.read().decode())
    dt = time.perf_counter() - t0
    u = j.get("usage") or {}
    return dt, u.get("completion_tokens") or 0, u.get("prompt_tokens") or 0


def health(base):
    with urllib.request.urlopen(base + "/health", timeout=5) as f:
        return json.loads(f.read().decode())


def idle(base, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if (health(base).get("running_reqs") or 0) == 0:
                time.sleep(3)
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)


def single(base, model):
    prime = "Count from 1 to 400, comma separated, nothing else. [cmp %d]" % random.randrange(10 ** 9)
    post(base, model, prime, 8)
    vals = []
    for i in range(3):
        dt, ct, _ = post(base, model, prime, 300, seed=7000 + i)
        vals.append(ct / dt)
    return vals


def agg(base, model, n=4):
    prime = "Count from 1 to 400, comma separated, nothing else. [cmpagg %d]" % random.randrange(10 ** 9)
    post(base, model, prime, 8)
    res = [None] * n

    def one(i):
        res[i] = post(base, model, prime, 300, seed=8000 + i)

    ths = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return sum(r[1] for r in res) / (time.perf_counter() - t0)


def prefill(base, model, k=KP):
    vals = []
    for _ in range(k):
        dt, ct, pt = post(base, model, mk(80000, random.randrange(1, 2 ** 31)) + " Reply with the single word: ok", 4)
        vals.append(pt / dt)
    return vals


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if isinstance(v, list) else v


if __name__ == "__main__":
    report = {}
    for name, base, model in INST:
        idle(base)
        h = health(base)
        sg, ag, pf = single(base, model), agg(base, model), prefill(base, model)
        report[name] = {"single": sg, "agg4": ag, "prefill": pf, "kv_free": h.get("kv_blocks_free")}
        print("--- %s ---" % name, flush=True)
        print("  kv_free=%s" % h.get("kv_blocks_free"), flush=True)
        print("  single = %s -> med %.0f" % (["%.0f" % v for v in sg], med(sg)), flush=True)
        print("  agg4   = %.0f" % ag, flush=True)
        print("  prefill= %s -> med %.0f" % (["%.0f" % v for v in pf], med(pf)), flush=True)
    print()
    print("=== side by side (median) ===", flush=True)
    for k in ("single", "agg4", "prefill"):
        row = ["%.0f" % med(report[name][k]) for name, _, _ in INST]
        a, b = float(row[0]), float(row[1])
        print("  %-8s A=%-7s B=%-7s  B/A=%+.1f%%" % (k, row[0], row[1], 100.0 * (b - a) / a), flush=True)
    with open("/tmp/ab_report.json", "w") as f:
        json.dump(report, f, indent=1)
    print("wrote /tmp/ab_report.json", flush=True)
