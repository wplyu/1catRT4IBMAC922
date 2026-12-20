#!/usr/bin/env python3
"""把 systemd journal 里的 `PROF fwd rK ...` 行按 rank 汇总成子相表。

用法：python3 tools/prof_parse.py [tokens]        # tokens 可选，例如 4096 / 2048
输出：每个 label 在 r0/r1/r2 的每 chunk 中位耗时（ms）与占比，以及墙钟估算。

环境变量：
  ONECAT_UNIT        默认 onecat-qwen4-tp3（journalctl -u 用）
  ONECAT_SUDO_PW_FILE 默认 /tmp/.pw（sudo 读 journal 的口令文件；没有就试免密）
  ONECAT_JOURNAL_LINES 默认 6000

⚠ 判读纪律（这两个陷阱曾让结论出错）：
  * 数字是**每 rank 每 chunk**；`cnt` 是三 rank 之和，`cnt/3` 才是每 rank 每 forward 的调用次数。
  * r1/r2 的 all-reduce 时间比 r0 长，往往是**在等 r0**（不均 TP3 分片），不是通信慢。
"""
import os, re, statistics, subprocess, sys

UNIT = os.environ.get("ONECAT_UNIT", "onecat-qwen4-tp3")
PW_FILE = os.environ.get("ONECAT_SUDO_PW_FILE", "/tmp/.pw")
NLINES = os.environ.get("ONECAT_JOURNAL_LINES", "6000")

pw = open(PW_FILE).read().strip() if os.path.exists(PW_FILE) else ""
cmd = ["sudo", "-S", "-p", "", "journalctl", "-u", UNIT, "--no-pager", "-n", NLINES]
out = subprocess.run(cmd, input=pw, capture_output=True, text=True).stdout
if not out.strip():
    out = subprocess.run(["journalctl", "-u", UNIT, "--no-pager", "-n", NLINES],
                         capture_output=True, text=True).stdout

lines = [l for l in out.splitlines() if "PROF fwd" in l]
if len(sys.argv) > 1:
    lines = [l for l in lines if ("tokens=%s " % sys.argv[1]) in l]
if not lines:
    print("no PROF fwd lines (profiler 没开？需要 ONECAT_PREFILL_PROFILE=1 并重启服务)")
    sys.exit(1)

per_rank = {}
for l in lines:
    m = re.search(r"PROF fwd r(\d+) tokens=(\d+) total=([0-9.]+)ms", l)
    if not m:
        continue
    row = {"__total__": float(m.group(3))}
    for name, v in re.findall(r"(\w+)=([0-9.]+)ms/\d+", l):
        row[name] = float(v)
    per_rank.setdefault(int(m.group(1)), []).append(row)

ranks = sorted(per_rank)
print("ranks:", ranks, "lines/rank:", [len(per_rank[r]) for r in ranks])


def med(r, k):
    vs = [row.get(k, 0.0) for row in per_rank[r]]
    n = len(vs)
    vs = vs[n // 3: 2 * n // 3] or vs        # 去掉首尾各 1/3（启动/收尾噪声）
    return statistics.median(vs)


labels = sorted({k for r in ranks for row in per_rank[r] for k in row})
tot = {r: med(r, "__total__") for r in ranks}
tmax = max(tot.values())
print("  %-12s" % "label" + "".join("%10s" % ("r%d" % r) for r in ranks) + "%10s" % "max" + "  %6s" % "pct")
for k in sorted(labels, key=lambda k: -max(med(r, k) for r in ranks)):
    vals = [med(r, k) for r in ranks]
    print("  %-12s" % k + "".join("%10.2f" % v for v in vals) + "%10.2f" % max(vals)
          + "  %5.1f%%" % (100.0 * max(vals) / tmax))
print("  %-12s" % "TOTAL" + "".join("%10.2f" % tot[r] for r in ranks))
print("per-chunk wall (max rank) = %.1f ms" % tmax)
