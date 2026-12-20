#!/usr/bin/env python3
"""发一条 48k token 的长 prefill，打印实测 tok/s（配合 profiler 用）。

用法（服务端要先开 `ONECAT_PREFILL_PROFILE=1` 并重启）：
  python3 tools/prof_req.py            # 发请求并打印 tok/s
  python3 tools/prof_parse.py 4096     # 然后按 rank 汇总子相表

⚠ profiler 开着会同步流 → 这里的 tok/s 只用于确认请求跑通（约 7 千），不作为性能基准；
   基准请用 tools/bench.py 且在 profiler 关闭时测。

环境变量：ONECAT_BASE_URL / ONECAT_API_KEY_FILE / ONECAT_MODEL / ONECAT_PROMPT_CHARS(默认 80000)。
"""
import json, os, time, urllib.request

BASE = os.environ.get("ONECAT_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
MODEL = os.environ.get("ONECAT_MODEL", "qwen4")
KEY_FILE = os.environ.get("ONECAT_API_KEY_FILE", "/home/wade/1catrt/.catkey")
CHARS = int(os.environ.get("ONECAT_PROMPT_CHARS", "80000"))
SEED = 0x3333
AUTH = ""
try:
    AUTH = open(KEY_FILE).read().strip()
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


prompt = mk(CHARS, SEED) + " Reply with the single word: ok"
body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4,
        "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
h = {"Content-Type": "application/json"}
if AUTH:
    h["Authorization"] = "Bearer " + AUTH
r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                           headers=h, method="POST")
t0 = time.perf_counter()
with urllib.request.urlopen(r, timeout=3600) as f:
    j = json.loads(f.read().decode())
dt = time.perf_counter() - t0
u = j.get("usage") or {}
print("PREFILLED prompt_tokens=%s in %.2fs -> %.0f tok/s" %
      (u.get("prompt_tokens"), dt, (u.get("prompt_tokens") or 0) / dt), flush=True)
