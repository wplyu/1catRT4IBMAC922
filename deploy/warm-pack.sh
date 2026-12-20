#!/bin/bash
# warm-pack.sh — 把 TP3 pack 顺序预热进页缓存（冷启动前用）。
#
# 为什么需要它（实测 AC922）：
#   pack 在 5400rpm 机械盘上，顺序读只有 84-89 MB/s（三个分片共 26.5 GB ≈ 5 分钟）；
#   引擎启动要读完整 pack，冷读会撞 systemd 的 TimeoutStartSec。
#   顺序预热一遍（就是本脚本，5 分钟）之后，引擎从页缓存启动：
#   **实测 `/ready=200` 只要 11 s**（第二个实例 B 的实测数据）。
#   注意：引擎是三个 rank 并行 pread，冷读的实际速率未实测，只会比顺序读更慢。
#
# 用法：
#   bash deploy/warm-pack.sh                      # 用默认 pack 目录，绑 node0
#   ONECAT_PACK_DIR=/disk2/q4/packs/xxx bash deploy/warm-pack.sh
#   ONECAT_WARM_NODE=0 bash deploy/warm-pack.sh   # 预热到哪个 NUMA 节点（默认 0）
#
# 注意：**不能**用 `dd iflag=direct`——direct IO 绕过页缓存，等于没预热。
set -u
PACK_DIR="${ONECAT_PACK_DIR:-/disk2/q4/packs/qwen4_35b_tp3x}"
NODE="${ONECAT_WARM_NODE:-0}"
TOTAL=0
T0=$(date +%s)
for f in "$PACK_DIR"/rank*.1cw; do
  [ -e "$f" ] || { echo "no such file: $f"; exit 1; }
  SZ=$(stat -c %s "$f")
  TOTAL=$((TOTAL + SZ))
  T1=$(date +%s)
  numactl --cpunodebind="$NODE" --membind="$NODE" dd if="$f" of=/dev/null bs=8M 2>/dev/null
  echo "  $(basename "$f")  $(( SZ / 1048576 )) MB  in $(( $(date +%s) - T1 ))s"
done
DT=$(( $(date +%s) - T0 ))
[ "$DT" -lt 1 ] && DT=1
echo "warmed $(( TOTAL / 1048576 )) MB in ${DT}s  (avg $(( TOTAL / 1048576 / DT )) MB/s)"
echo "next: start the service (engine load will read from page cache at ~13.8 GB/s)"
