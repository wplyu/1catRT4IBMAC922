#!/usr/bin/env python3
"""吞吐测量（同口径）：单流 prime decode / 聚合 n=4 / 长 prompt prefill。

用法：python3 tools/bench.py
环境变量：ONECAT_BASE_URL（默认 http://127.0.0.1:18000）、ONECAT_API_KEY_FILE（可选）、
          ONECAT_MODEL（默认 qwen4）、ONECAT_AGG（默认 4）。

⚠ 测量纪律：
  * 每个测量臂之前必须重启服务 —— 否则前缀缓存命中会给出 300,000+ tok/s 的假数；
  * 测前轮询 /health 到 running_reqs == 0 再 +6 s settle；
  * 单次读数不足以判增益（方差 single ±1% / agg4 ±4% / prefill ±5%），要 3 次独立重启取中位。
"""
import json, os, threading, time, urllib.request

BASE = os.environ.get("ONECAT_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
MODEL = os.environ.get("ONECAT_MODEL", "qwen4")
KEY_FILE = os.environ.get("ONECAT_API_KEY_FILE", "/home/wade/1catrt/.catkey")
AGG = int(os.environ.get("ONECAT_AGG", "4"))
AUTH = ""
try:
    AUTH = open(KEY_FILE).read().strip()
except OSError:
    pass

PRIME = "Count from 1 to 400, comma separated, nothing else."
W = ["ledger", "harbor", "quantum", "meadow", "cobalt", "cipher", "willow", "orbit", "granite", "falcon"]


def mk(chars, seed):
    """确定性填充文本（避免重复 token 影响 fill rate）。"""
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


def post(prompt, mt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    h = {"Content-Type": "application/json"}
    if AUTH:
        h["Authorization"] = "Bearer " + AUTH
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers=h, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=1800) as f:
        j = json.loads(f.read().decode())
    u = j.get("usage") or {}
    return time.perf_counter() - t0, u.get("completion_tokens") or 0, u.get("prompt_tokens") or 0


def wait_idle(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as f:
                j = json.loads(f.read().decode())
            if (j.get("running_reqs") or 0) == 0 and (j.get("waiting_reqs") or 0) == 0:
                time.sleep(6)
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def single(mt=300):
    post(PRIME, 8)
    best = 0.0
    for _ in range(2):
        dt, ct, _ = post(PRIME, mt)
        best = max(best, ct / dt)
    return best


def conc(n, mt=300):
    post(PRIME, 8)
    res = [None] * n
    best = 0.0

    def one(i):
        res[i] = post(PRIME, mt)

    for _ in range(2):
        ths = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.perf_counter() - t0
        best = max(best, sum(r[1] for r in res) / wall)
    return best


def pref(chars, seed):
    post(mk(chars, seed) + " Reply with the single word: ok", 4)
    best, tok = 0.0, 0
    for s in range(2):
        dt, ct, pt = post(mk(chars, seed + 13 * (s + 1)) + " Reply with the single word: ok", 4)
        if pt / dt > best:
            best, tok = pt / dt, pt
    return best, tok


if __name__ == "__main__":
    wait_idle()
    sg = single()
    ag = conc(AGG)
    p_rate, p_tok = pref(80000, 0x3333)
    print("RESULT single=%.0f agg%d=%.0f prefill29k=%.0f (%d tok)" % (sg, AGG, ag, p_rate, p_tok), flush=True)
