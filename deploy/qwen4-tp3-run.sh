#!/bin/bash
# ============================================================================
# 1CatRT · Qwen4-35B-A3B-NVFP4 · IBM AC922 (POWER9 + 3×V100-SXM2 NVLink2)
# TP3 / DCP=3 · 512k context · int8 KV · MTP 5 · v13
#
# 安装：install -m 0755 deploy/qwen4-tp3-run.sh /usr/local/bin/qwen4-tp3-run.sh
# 说明：本文件与 MANUAL.md §6 一致。改完参数后务必重启并核对进程真实命令行：
#         ps -eo args | grep "onecat serve"
#       （历史上本文件曾因漏续行符导致 5 个参数从未生效，见 MANUAL §6.2）
# ============================================================================
set -u

# ---- 路径（可用同名环境变量覆盖，默认值即本机生产值）----------------------
SRC_DIR="${ONECAT_SRC_DIR:-/home/wade/1catrt/src}"
SM70_LIB_DIR="${ONECAT_SM70_LIB_DIR:-$SRC_DIR/build/cpp}"
MODEL_DIR="${ONECAT_MODEL_DIR:-/disk1/q4/model}"
PACK_DIR="${ONECAT_PACK_DIR:-/disk2/q4/packs/qwen4_35b_tp3x}"
LOG_FILE="${ONECAT_LOG_FILE:-/home/wade/logs/qwen4-tp3.log}"
# 可选鉴权：留空 = 不鉴权（本机当前状态，见 MANUAL §14）。
# 启用：export ONECAT_API_KEY_FILE=/home/wade/1catrt/.catkey
API_KEY_FILE="${ONECAT_API_KEY_FILE:-}"

# ---- 环境变量（本版本生效值）------------------------------------------------
export CUDA_VISIBLE_DEVICES=0,1,2        # 只用 GPU0-2；GPU3-5 属 node8，不动
export ONECAT_SM70_LIB_DIR="$SM70_LIB_DIR"
export LD_LIBRARY_PATH="$SM70_LIB_DIR:${LD_LIBRARY_PATH:-}"
export CUDA_MODULE_LOADING=EAGER
export ONECAT_COMM_LL_W3=1               # W=3 的 1-RTT sentinel-push NVLink all-reduce (+26 MiB)
export ONECAT_DCP_NONPOW2=1              # 允许 DCP=3 这种非 2 的幂切分（DCP=3 的前提）
export ONECAT_OFFLOAD_MOE_LAYERS=vision,embed   # 仅 vision 与 embed_tokens 在 host；40 层 MoE 全常驻
export ONECAT_GDN_PREFIX_SLOTS_MAX=6     # GDN prefix 槽上限（小状态换大权重）

# ---- 运行环境 -------------------------------------------------------------
ulimit -l unlimited || true
ulimit -s unlimited || true
mkdir -p "$(dirname "$LOG_FILE")"
cd "$SRC_DIR/crates" || exit 1

# ---- 可选鉴权 -------------------------------------------------------------
AUTH_ARGS=()
if [ -n "$API_KEY_FILE" ] && [ -s "$API_KEY_FILE" ]; then
  AUTH_ARGS=(--api-key "$(cat "$API_KEY_FILE")")
fi

# ---- 启动 -----------------------------------------------------------------
# 日志写到文件（不依赖 systemd StandardOutput：SELinux enforcing 下 init_t 写
# /home/wade/logs 会被拒，表现为 exit 209/STDOUT）。注意该文件常为 0 字节——进程
# fd1/2 实际指向 journal socket，查日志请用 journalctl -u onecat-qwen4-tp3。
exec /usr/bin/numactl --cpunodebind=0 --membind=0 \
  "$SRC_DIR/crates/target/release/onecat" serve \
  --model "$MODEL_DIR" \
  --pack-dir "$PACK_DIR" \
  --tp 3 --devices 0,1,2 \
  --kv-codec int8 \
  --mtp-steps 5 \
  --max-context 524288 \
  --prefill-chunk 4096 \
  --max-concurrency 4 \
  --gpu-memory-util 0.90 \
  --served-name qwen4 \
  --host 0.0.0.0 \
  --port 18000 \
  ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"} \
  >> "$LOG_FILE" 2>&1
