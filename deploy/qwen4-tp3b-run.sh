#!/bin/bash
# ============================================================================
# 1CatRT · Qwen4-35B-A3B-NVFP4 · AC922 第二个 TP3 实例（GPU3-5 + node8）
# 与 qwen4-tp3-run.sh（GPU0-2 + node0）配置完全一致，只换设备集与 NUMA 节点：
#   CUDA_VISIBLE_DEVICES=3,4,5 -> 引擎内仍是 --devices 0,1,2
#   numactl --cpunodebind=8 --membind=8（socket B 的 CPU 88-175 与其 48.9 GB DRAM）
#   端口 18001，日志 /home/wade/logs/qwen4-tp3b.log
# ============================================================================
set -u

SRC_DIR="${ONECAT_SRC_DIR:-/home/wade/1catrt/src}"
SM70_LIB_DIR="${ONECAT_SM70_LIB_DIR:-$SRC_DIR/build/cpp}"
MODEL_DIR="${ONECAT_MODEL_DIR:-/disk1/q4/model}"
PACK_DIR="${ONECAT_PACK_DIR:-/disk2/q4/packs/qwen4_35b_tp3x}"
LOG_FILE="${ONECAT_LOG_FILE:-/home/wade/logs/qwen4-tp3b.log}"
API_KEY_FILE="${ONECAT_API_KEY_FILE:-}"
PORT="${ONECAT_PORT:-18001}"

export CUDA_VISIBLE_DEVICES=3,4,5        # 只用 GPU3-5（socket B 的 NV2 三角）
export ONECAT_SM70_LIB_DIR="$SM70_LIB_DIR"
export LD_LIBRARY_PATH="$SM70_LIB_DIR:${LD_LIBRARY_PATH:-}"
export CUDA_MODULE_LOADING=EAGER
export ONECAT_COMM_LL_W3=1
export ONECAT_DCP_NONPOW2=1
export ONECAT_OFFLOAD_MOE_LAYERS=vision,embed
export ONECAT_GDN_PREFIX_SLOTS_MAX=6

ulimit -l unlimited || true
ulimit -s unlimited || true
mkdir -p "$(dirname "$LOG_FILE")"
cd "$SRC_DIR/crates" || exit 1

AUTH_ARGS=()
if [ -n "$API_KEY_FILE" ] && [ -s "$API_KEY_FILE" ]; then
  AUTH_ARGS=(--api-key "$(cat "$API_KEY_FILE")")
fi

exec /usr/bin/numactl --cpunodebind=8 --membind=8 \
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
  --served-name qwen4b \
  --host 0.0.0.0 \
  --port "$PORT" \
  ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"} \
  >> "$LOG_FILE" 2>&1
