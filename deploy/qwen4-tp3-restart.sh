#!/bin/bash
# qwen4-tp3-restart.sh — 1CatRT Qwen4-35B TP3 512k 生产服务的安全重启协议
#
# 为什么需要它：AC922 是 POWER9 + NVLink2 统一内存（GPU 显存被映射为 host NUMA 节点
# 250-255）。服务用 `systemctl restart` 重启时旧进程拿不到优雅退出（unit 原先是
# KillSignal=SIGKILL），实测停服后 GPU0-2 仍残留 383/441/457 MiB 未归还；新实例于是
# 在"少了 ~400 MiB"的显存上启动，graph capture / 首个请求就可能 OOM 并让引擎变
# unavailable。因此重启前必须确认显存归零（或确认残留量），并把 KillSignal 改成 SIGTERM。
#
# 用法：sudo bash deploy/qwen4-tp3-restart.sh [start|stop|restart|check]
#       管理第二个实例（GPU3-5 + node8，:18001）：加 ONECAT_SUFFIX=b
#         ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh restart
# 环境：ONECAT_SUFFIX（空 = 实例 A；b = 实例 B）
#       ONECAT_RESTART_MAX_RESIDUAL_MB（默认 500，超过则打印警告仍继续）
#       ONECAT_READY_POLLS（默认 200，×3 s = 600 s；冷页缓存时 pack 从机械盘冷读约需 5 分钟）
set -u

SUFFIX="${ONECAT_SUFFIX:-}"            # "" -> A, "b" -> B
if [ "$SUFFIX" = "b" ]; then
  UNIT=onecat-qwen4-tp3b.service
  LOG=/home/wade/logs/qwen4-tp3b.log
  GPUS=3,4,5
  PORT=18001
else
  UNIT=onecat-qwen4-tp3.service
  LOG=/home/wade/logs/qwen4-tp3.log
  GPUS=0,1,2
  PORT=18000
fi
MAX_RESIDUAL_MB=${ONECAT_RESTART_MAX_RESIDUAL_MB:-500}
READY_POLLS=${ONECAT_READY_POLLS:-200}
PW_FILE=${ONECAT_SUDO_PW_FILE:-/tmp/.pw}

as_root() {
  if [ "$(id -u)" = "0" ]; then "$@"
  elif [ -f "$PW_FILE" ]; then sudo -S -p '' "$@" < "$PW_FILE"
  else sudo -n "$@"; fi
}

vram_used() {  # prints "used0 used1 used2" in MiB
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPUS" | tr '\n' ' '
}

# ⚠ 进程数必须**只数本实例**：`pgrep -fc "onecat serve"` 会把同机另一个实例也算进来
#   （双实例同机时，停掉 B 之后 procs 仍是 1 ⇒ wait_vram_zero 永远等不到 0 ⇒ restart 在
#   停服后中止、不再 start）。这里用启动参数里的 --port 区分实例。
# ⚠ 也不要写成 `pgrep -fc ... || echo 0`：`pgrep -c` 在**零匹配时同样打印 0 并以 1 退出**，
#   `|| echo 0` 于是再补一个 0 ⇒ procs 变成 "0\n0" ⇒ 判据 `[ "$procs" = "0" ]` 恒假
#   （实测：B 已停、显存已归零，仍因这个双 0 判不出来而超时中止）。
procs_of_this_instance() {
  local n
  n=$(pgrep -fc "onecat serve.*--port $PORT" 2>/dev/null || true)
  printf '%s\n' "${n:-0}"
}

wait_vram_zero() {
  local deadline=$(( $(date +%s) + ${1:-90} ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    local used procs max_used
    used=$(vram_used)
    procs=$(procs_of_this_instance)
    # ⚠ vram_used 的输出带尾随空格 ⇒ tr 后会产生一个**空字段**；`sort -n | tail -1`
    #   可能取到空串，随后 `[ "" -le 500 ]` 直接报"整数表达式错误"并让判据恒假
    #   （实测：B 停服后 GPU5 残 1 MiB，却因空字段判不出"已归零"而超时中止）。
    max_used=$(printf '%s' "$used" | tr ' ' '\n' | awk '$1 ~ /^[0-9]+$/ {print $1}' | sort -n | tail -1)
    max_used=${max_used:-0}
    echo "  vram_used=[$used] this_instance_procs=$procs max=$max_used"
    if [ "$procs" = "0" ] && [ "$max_used" -le "$MAX_RESIDUAL_MB" ]; then
      [ "$max_used" -le 8 ] || echo "  WARN: residual ${max_used} MiB after stop (AC922 coherent VRAM not released)"
      return 0
    fi
    sleep 3
  done
  echo "  ERROR: VRAM did not settle within timeout; residual=[$(vram_used)]"
  return 1
}

stop_service() {
  echo "== stop $UNIT"
  as_root systemctl stop "$UNIT"
  wait_vram_zero 120
}

start_service() {
  echo "== start $UNIT (vram before: $(vram_used))"
  # ⚠ 以 root 创建/截断日志会把属主变成 root，服务（User=wade）随后就写不进去：
  #   "qwen4-tp3-run.sh: line 38: /home/wade/logs/qwen4-tp3.log: Permission denied"
  #   而 exec 的重定向失败会让进程立刻退出（status=1 无限重启）。所以先 touch + chown。
  as_root touch "$LOG" 2>/dev/null || true
  as_root chown wade:wade "$LOG" 2>/dev/null || true
  as_root truncate -s 0 "$LOG" 2>/dev/null || true
  as_root systemctl start "$UNIT"
  local ok=NO
  for _ in $(seq 1 "$READY_POLLS"); do
    local c
    c=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready" 2>/dev/null)
    [ "$c" = "200" ] && { ok=YES; break; }
    grep -qE "CUDA Graph capture failed|MTP round failed|illegal" "$LOG" 2>/dev/null && break
    sleep 3
  done
  echo "  ready=$ok pid=$(pgrep -f "onecat serve.*--port $PORT" | head -1)"
  sed -e 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -E "^\[A4\] Comm|^Error|OOM" | head -3 | cut -c1-160
  # /health==ok 还不够：必须跑一个真实请求确认引擎没被标记 unavailable
  curl -s -m 5 "http://127.0.0.1:$PORT/health" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print("  health", d["status"], "kv_free", d["kv_blocks_free"], "running", d["running_reqs"])'
  [ "$ok" = "YES" ]
}

case "${1:-restart}" in
  stop)    stop_service ;;
  start)   start_service ;;
  check)   echo "[$UNIT] vram_used=[$(vram_used)] procs=$(procs_of_this_instance)"; \
           curl -s -m 5 "http://127.0.0.1:$PORT/health" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("health", d["status"], "kv_free", d["kv_blocks_free"])' ;;
  restart) stop_service && start_service ;;
  *) echo "usage: $0 [start|stop|restart|check]"; exit 2 ;;
esac

