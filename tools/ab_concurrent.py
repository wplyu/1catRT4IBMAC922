#!/usr/bin/env python3
"""Simultaneous load on both instances: does running A + B in parallel cost throughput?

Sends one fresh prefill to each instance at the same time (and one 4-stream decode burst),
then prints per-instance rates so they can be compared with the solo numbers.

用法：python3 tools/ab_concurrent.py
环境变量：ONECAT_A_URL / ONECAT_B_URL / ONECAT_A_MODEL / ONECAT_B_MODEL / ONECAT_API_KEY_FILE
"""
import json, os, random, threading, time, urllib.request

A = (os.environ.get("ONECAT_A_URL", "http://127.0.0.1:18000"), os.environ.get("ONECAT_A_MODEL", "qwen4"))
B = (os.environ.get("ONECAT_B_URL", "http://127.0.0.1:18001"), os.environ.get("ONECAT_B_MODEL", "qwen4b"))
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


def run_both(fn):
    res = {}

    def one(key, inst):
        res[key] = fn(inst[0], inst[1])

    ths = [threading.Thread(target=one, args=("A", A)), threading.Thread(target=one, args=("B", B))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return res


def prefill(base, model):
    dt, ct, pt = post(base, model, mk(80000, random.randrange(1, 2 ** 31)) + " Reply with the single word: ok", 4)
    return pt, dt, pt / dt


def decode(base, model):
    prime = "Count from 1 to 400, comma separated, nothing else. [conc %d]" % random.randrange(10 ** 9)
    post(base, model, prime, 8)
    dt, ct, _ = post(base, model, prime, 300, seed=random.randrange(10 ** 6))
    return ct, dt, ct / dt


if __name__ == "__main__":
    print("=== concurrent prefill (both instances at once) ===")
    r = run_both(prefill)
    for k in ("A", "B"):
        pt, dt, rate = r[k]
        print("  %s: %d tok in %.2fs -> %.0f tok/s" % (k, pt, dt, rate))

    print("=== concurrent single-stream decode ===")
    r = run_both(decode)
    for k in ("A", "B"):
        ct, dt, rate = r[k]
        print("  %s: %d tok in %.2fs -> %.0f tok/s" % (k, ct, dt, rate))
