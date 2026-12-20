#!/usr/bin/env python3
"""三步验收：/health 状态 + 真实请求 + 关键字段。用法：python3 tools/verify.py

为什么不是"curl /health 看 200 就行"：
  * 配置/权重出问题时引擎会返回 HTTP 200 但 {"status":"unavailable"}；
  * 不关思考（enable_thinking=false）时 content 可能为空，会误判成服务坏。
环境变量：ONECAT_BASE_URL（默认 http://127.0.0.1:18000）、ONECAT_API_KEY_FILE（可选）、
          ONECAT_MODEL（默认 qwen4）。
"""
import json, os, sys, urllib.request

BASE = os.environ.get("ONECAT_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
MODEL = os.environ.get("ONECAT_MODEL", "qwen4")
KEY_FILE = os.environ.get("ONECAT_API_KEY_FILE", "/home/wade/1catrt/.catkey")
AUTH = ""
try:
    AUTH = open(KEY_FILE).read().strip()
except OSError:
    pass


def headers():
    h = {"Content-Type": "application/json"}
    if AUTH:
        h["Authorization"] = "Bearer " + AUTH
    return h


def get(path):
    req = urllib.request.Request(BASE + path, headers=headers())
    with urllib.request.urlopen(req, timeout=10) as f:
        return json.loads(f.read().decode())


def post(body, timeout=180):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers=headers(), method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read().decode())


ok = True
try:
    h = get("/health")
except Exception as e:  # noqa: BLE001
    print("FAIL /health 不可达:", e)
    sys.exit(1)

print("health    status=%s kv_free=%s/%s running=%s" %
      (h.get("status"), h.get("kv_blocks_free"), h.get("kv_blocks_total"), h.get("running_reqs")))
if h.get("status") != "ok":
    ok = False
    print("  !! status 不是 ok —— 引擎启动阶段出过错，别被 HTTP 200 骗了")

try:
    r = post({"model": MODEL, "max_tokens": 24, "temperature": 0.0,
              "messages": [{"role": "user", "content": "Count from 1 to 10, comma separated, nothing else."}],
              "chat_template_kwargs": {"enable_thinking": False}})
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    print("request   content=%r" % txt[:80])
    if not txt:
        ok = False
        print("  !! content 为空 —— 检查是否带 enable_thinking=false")
except Exception as e:  # noqa: BLE001
    ok = False
    print("FAIL 真实请求失败:", e)

print("RESULT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
