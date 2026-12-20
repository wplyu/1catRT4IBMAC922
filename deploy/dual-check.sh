#!/bin/bash
# dual-check.sh — 两个 TP3 实例（跑满六卡）的一屏体检。
# 打印：两实例 health/KV、6 张卡显存、两个 NUMA 节点内存、以及页缓存占用。
# 用法：bash deploy/dual-check.sh
set -u
echo "=== endpoints ==="
for pair in "A 18000 qwen4" "B 18001 qwen4b"; do
  set -- $pair
  tag=$1; port=$2; model=$3
  h=$(curl -s -m 5 "http://127.0.0.1:$port/health" 2>/dev/null)
  if [ -z "$h" ]; then
    echo "  $tag :$port  NOT RESPONDING"
  else
    echo "$h" | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('  $tag :$port  status=%-11s kv_free=%s/%s running=%s' % (
    d.get('status'), d.get('kv_blocks_free'), d.get('kv_blocks_total'), d.get('running_reqs')))"
  fi
  r=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/ready" 2>/dev/null)
  m=$(curl -s -m 5 "http://127.0.0.1:$port/v1/models" 2>/dev/null | python3 -c "
import json,sys
try: print(','.join(x['id'] for x in json.load(sys.stdin)['data']))
except Exception: print('?')")
  echo "         ready=$r models=$m"
done

echo "=== GPUs (MiB used / total) ==="
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk '{gsub(/,/,""); printf "  gpu%-2s %6s / %-6s MiB\n", $1, $2, $3}'

echo "=== NUMA nodes ==="
numastat -vm 2>/dev/null | awk '/^(MemTotal|MemUsed|MemFree|Active\(anon\)|Active\(file\)|Shmem )/ {printf "  %-14s node0 %10.1f  node8 %10.1f MB\n", $1, $2, $3}'

echo "=== processes ==="
ps -eo pid,rss,args | grep '[o]necat serve' | awk '{printf "  pid=%s rss=%.1f GB\n", $1, $2/1048576}'

echo "=== systemd ==="
for u in onecat-qwen4-tp3 onecat-qwen4-tp3b; do
  printf "  %-22s %s (%s)\n" "$u" "$(systemctl is-active $u 2>/dev/null)" "$(systemctl is-enabled $u 2>/dev/null)"
done
