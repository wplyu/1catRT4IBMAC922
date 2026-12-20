#!/usr/bin/env python3
"""Greedy 参考集采集 / 比对（offload 与并行改动的正确性门）。

用法：
  python3 tools/greedy_ref.py /tmp/g_new.json               # 采集并写文件
  python3 tools/greedy_ref.py /tmp/g_new.json --compare docs/greedy_reference.json

判据（本部署的恒定预期）：与参考集 **4/6 逐字节一致**，差异固定为 `prose` 与 `zh`
（同义改写）。掉到 0/6、1/6 就是数值事故（最可能是 replicated 张量 offload 后没广播，
见 MANUAL §12），不是"模型不稳定"。

环境变量：ONECAT_BASE_URL / ONECAT_API_KEY_FILE / ONECAT_MODEL。
"""
import hashlib, json, os, sys, urllib.request

BASE = os.environ.get("ONECAT_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
MODEL = os.environ.get("ONECAT_MODEL", "qwen4")
KEY_FILE = os.environ.get("ONECAT_API_KEY_FILE", "/home/wade/1catrt/.catkey")
AUTH = ""
try:
    AUTH = open(KEY_FILE).read().strip()
except OSError:
    pass

PROMPTS = [
    ("ok", "Reply with the single word: ok"),
    ("math", "Compute 137*241 and reply with only the number."),
    ("prime", "Which is the largest prime below 100? Reply with only the number."),
    ("code", "Write a Python function rev(s) that reverses a string. Output only the code."),
    ("prose", "In two sentences, explain why NVLink helps GPU memory bandwidth."),
    ("zh", "用一句话解释什么是混合专家模型（MoE）。"),
]


def ask(prompt, mt=64):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": 0.0, "top_p": 1.0, "seed": 1234,
            "chat_template_kwargs": {"enable_thinking": False}}
    h = {"Content-Type": "application/json"}
    if AUTH:
        h["Authorization"] = "Bearer " + AUTH
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=600) as f:
        j = json.loads(f.read().decode())
    return j["choices"][0]["message"]["content"], j.get("usage", {})


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/tmp/greedy_new.json"
    ref_path = sys.argv[sys.argv.index("--compare") + 1] if "--compare" in sys.argv else None

    res = {}
    for name, p in PROMPTS:
        txt, usage = ask(p)
        res[name] = {"prompt": p, "text": txt, "sha": hashlib.sha256(txt.encode()).hexdigest()[:16],
                     "completion_tokens": usage.get("completion_tokens")}
        print("%-6s %s  |  %s" % (name, res[name]["sha"], txt[:70].replace("\n", " ")))
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("wrote", out_path)

    if ref_path:
        try:
            a = json.load(open(ref_path))
        except OSError:
            print("no reference at", ref_path)
            return
        same = [k for k in a if a[k]["sha"] == res.get(k, {}).get("sha")]
        diffs = sorted(set(a) - set(same))
        print("MATCH %d/%d  diffs=%s" % (len(same), len(a), diffs))
        ok = len(same) >= 4 and set(diffs) <= {"prose", "zh"}
        print("RESULT", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
