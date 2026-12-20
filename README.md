# 1CatRT on IBM AC922 — Qwen4-35B-A3B-NVFP4 · TP3（v13）

> **本仓库是 [1CatRT](https://github.com/1CatAI/1CatRT) 的 AC922 分支**：`wplyu/1catRT4IBMAC922`，
> 分支 `ac922-tp3-v13` = 上游 1CatRT 2.0.0（`fde0f25`）+ 一个合并后的 AC922 提交。
> 从零复现读 **[MANUAL.md](MANUAL.md)**；直接用源码：
> `git clone -b ac922-tp3-v13 https://github.com/wplyu/1catRT4IBMAC922.git`
>
> 上游 1CatRT 的原版 README（英文 / 中文）保留为
> [README-UPSTREAM.md](README-UPSTREAM.md) 与 [README.zh-CN.md](README.zh-CN.md)。

**English (short)**: a [1CatRT](https://github.com/1CatAI/1CatRT) fork that serves
`RadixArk/Qwen4-35B-A3B-NVFP4` on an **IBM AC922** (POWER9 + 3×V100-SXM2-16GB NVLink2) as a
**512k-context, int8-KV, MTP-5** endpoint with **TP3 + DCP=3**: **521 tok/s** single-stream decode,
**1,078 tok/s** aggregate (4 streams), **10,813 tok/s** prefill on a 48,210-token prompt,
34,815 KV blocks (557,040 tokens), 40/40 MoE layers resident in VRAM. A second identical TP3
instance on GPU3-5 + NUMA node8 fills all six V100s (two endpoints, 8 concurrent streams,
<1% interference). Start with the runbook [`MANUAL.md`](MANUAL.md).

在 **IBM AC922（POWER9 + 3×V100-SXM2-16GB NVLink2，统一内存）** 上，用
[1CatRT](https://github.com/1CatAI/1CatRT) 把 `RadixArk/Qwen4-35B-A3B-NVFP4` 部署为
**512k 上下文 / int8 KV / MTP 5 步 / LAN 服务**的生产端点：**TP3 + DCP=3（KV 去复制）**，
40/40 层 MoE 常驻显存，只有 `embed_tokens` 与 `vision` 在 host。

## 指标（同口径 `tools/bench.py`，三次独立重启中位）

| 指标 | 本版本 |
|---|---|
| 单流 decode（512k 档，MTP k=5） | **521 tok/s** |
| 聚合 4 流 decode | **1,078 tok/s** |
| prefill（48,210-token prompt） | **10,813 tok/s** |
| KV 池 | **34,815 块 = 557,040 token**（支持 512k） |
| MoE 常驻 VRAM | **40/40 层**（只有 `embed_tokens` 与 `vision` 在 host） |
| greedy 正确性 | 4/6（`docs/greedy_reference.json`，与参考集一致） |

**双实例跑满六卡**（GPU0-2+node0 `:18000` / GPU3-5+node8 `:18001`，配置完全相同）：

| 指标 | 实例 A | 实例 B |
|---|---|---|
| 单流 decode | 518 tok/s | 520 tok/s |
| 聚合 4 流 | 1,065 tok/s | 1,083 tok/s |
| prefill 48k | 10,584 tok/s | 10,708 tok/s |
| 并发时 | −0.8% | −0.05% |

⇒ 整机 **6 卡 / 2 端点 / 8 并发 / 1.11 M token KV**，互不干扰。

> 资源边界：单实例 = GPU **0,1,2** + node0 的 ~130 GB DRAM（上表所有数字都是这个口径）；
> 第二实例用 GPU3-5 + node8（48.9 GB DRAM）。模型 `supports_pipeline_parallel = false`，
> 且 GPU0-2 与 GPU3-5 之间是 SYS（无 NVLink）⇒ TP3 是这块机器可行的大并行度，**没有 TP4/TP6**。

## 快速开始

```bash
# 0) 读说明书（先读这个，尤其 §2 前置 / §6 配置 / §11 容量边界）
less MANUAL.md

# 1) 源码（本分支已经包含全部改动）
git clone -b ac922-tp3-v13 https://github.com/wplyu/1catRT4IBMAC922.git src
cd src                                   # 后文所有相对路径都从仓库根算起

# 2) 构建（Rust 与 SM70 C++ 动态库都要编，因为 csrc/ 也有改动）
(cd crates && cargo build --release -j 32)   # 产物 crates/target/release/onecat（约 3 分 45 秒）
cmake -S csrc/sm70 -B build/cpp -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70   # ppc64le 上需 gcc-toolset-13
cmake --build build/cpp -j 16                # 产物 build/cpp/lib1cat_sm70.so（约 90 秒）

# 3) 权重 → TP3 pack（一次性，约 11 分钟 / 26.5 GB；路径按你的机器改，见 MANUAL §2.3/§5）
#    onecat 就是上一步的 crates/target/release/onecat
crates/target/release/onecat pack --model ~/q4/model --out ~/packs/qwen4_35b_tp3x --tp 3

# 4) 装 systemd 单元与 wrapper（wrapper 里的 pack/日志路径要按你的机器改）
sudo install -m 0755 deploy/qwen4-tp3-run.sh         /usr/local/bin/qwen4-tp3-run.sh
sudo install -m 0644 deploy/onecat-qwen4-tp3.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable onecat-qwen4-tp3

# 5) 起服务（AC922 必须走零显存重启：停服后显存残 ~460 MiB，要轮询归零再起）
sudo sh -c 'echo <your-sudo-pw> > /tmp/.pw' && chmod 600 /tmp/.pw      # 或你惯用的 sudo 方式
ONECAT_SUDO_PW_FILE=/tmp/.pw bash deploy/qwen4-tp3-restart.sh restart

# 6) 验收（三步都必须过，见 MANUAL §8）
python3 tools/verify.py                                     # health status ok + 真实请求
python3 tools/greedy_ref.py /tmp/g.json --compare docs/greedy_reference.json   # 期望 4/6
python3 tools/bench.py                                      # 期望 521 / 1078 / 10813
```

> 前提：3 张 V100 + `numactl` 绑 GPU0-2 所在的 NUMA 节点（`--cpunodebind=0 --membind=0`）、
> CUDA 12.4 驱动、`ONECAT_SM70_LIB_DIR` 指向 `build/cpp`。全部细节与阈值在 `MANUAL.md`。

### 想跑满六卡？（第二个 TP3 实例: GPU3-5 + node8, :18001）

```bash
sudo install -m 0755 deploy/qwen4-tp3b-run.sh         /usr/local/bin/qwen4-tp3b-run.sh
sudo install -m 0644 deploy/onecat-qwen4-tp3b.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo install -m 0755 deploy/warm-pack.sh deploy/dual-check.sh /usr/local/bin/
bash deploy/warm-pack.sh                  # ① 预热 26.5 GB（~5 分钟，机械盘是瓶颈）
sudo systemctl start onecat-qwen4-tp3b    # ② 热缓存下 11 s 就 /ready=200（A 不用重启）
bash deploy/dual-check.sh                 # ③ 体检：两个端点 + 6 卡显存 + node0/node8
```

完整方案（拓扑、启动顺序、验收、负载分配、资源边界、故障回滚）见 `MANUAL.md` §16。

## 仓库结构（AC922 新增部分）

| 路径 | 说明 |
|---|---|
| **`MANUAL.md`** | **部署说明书（主文档）**：前置、构建、配置、安装、验收、基线、调优、边界、故障、安全、双实例 |
| `deploy/qwen4-tp3-run.sh` + `onecat-qwen4-tp3.service` | 生产 wrapper（参数显式化，可选 API key）与 systemd unit |
| `deploy/qwen4-tp3-restart.sh` | **零显存重启协议**（`ONECAT_SUFFIX=b` 管理第二个实例） |
| `deploy/qwen4-tp3b-run.sh` + `onecat-qwen4-tp3b.service` | 第二个实例：GPU3-5 + node8，端口 18001 |
| `deploy/warm-pack.sh` | 顺序预热 pack 到页缓存（机械盘 84-89 MB/s ⇒ 26.5 GB ~5 分钟；预热后启动 11 s） |
| `deploy/dual-check.sh` | 双实例一屏体检（health/KV、6 卡显存、两个 NUMA 节点、systemd） |
| `deploy/env-presets.md` | 档位/回滚用的 env 组合表 |
| `tools/bench.py` | 吞吐测量：single / agg4 / prefill |
| `tools/verify.py` | 三步验收（health 字段 + 真实请求） |
| `tools/greedy_ref.py` | greedy 参考集采集/比对（正确性门） |
| `tools/prof_req.py` / `prof_parse.py` | prefill 归因：发长请求 + 按 rank 汇总子相 |
| `tools/ab_compare.py` / `ab_concurrent.py` | 双实例 A/B 吞吐对比 / 并发干扰测试 |
| `docs/MEASUREMENTS.md` | 全部实测数据与方差（含双实例与页缓存） |
| `docs/TROUBLESHOOTING.md` | 故障与踩坑详解 |
| `docs/greedy_reference.json` | greedy 参考集（6 条 prompt 的 sha） |

引擎侧的改动在同一个提交里，`git diff fde0f25..HEAD --stat` 可看全貌
（DCP=3 KV 去复制、`WORLD_SIZE==3` 的 1-RTT all-reduce、`embed_tokens` 挪 host、
MoE/vision host offload + staging 重叠、`--prefill-chunk 4096`、per-rank 子相 profiler 等）。

## 这套配置为什么是这样（一句话版）

**这台机器的瓶颈是显存，其余都是显存的函数。**

1. **DCP=3 把三卡全复制的 KV 变成三分片** → 省 2/3 KV（≈4 GB）→ 40 层 MoE 全部常驻 VRAM；
2. 腾出的显存先开**低延迟集合通信**（`ONECAT_COMM_LL_W3=1` 的 1-RTT all-reduce），
   再把 `embed_tokens` 挪 host（带 host-replicated 前缀广播修复）；
3. prefill 的每-forward 固定开销（80 次 all-reduce、80 次 HC 混流、小 M GEMM）用
   **`--prefill-chunk 4096`** 一次性摊薄；
4. 归因靠 **per-rank 子相 profiler** —— 同一份数据必须按 rank 分开看，
   否则会把"等最慢 rank 的锁步等待"误判成"通信慢"。

## 相对上游 1CatRT 的引擎改动（TP3 + DCP=3 KV 去复制）

> 上游 2.0.0（`fde0f25`）**本来就有 DCP**：dcp=2 走 `pair_exchange`、dcp>2 走等长
> `all_gather`、`kv_arena` 按**整块**分片（`phys_total_blocks=(usable-1-rank)/dcp+1`，
> 并不要求 `block_size` 被 `dcp_size` 整除）、FP32 LSE combine 数值精确。
> **本分支加的是"让 dcp=3 在 TP3 不均 q head（[6,6,4]）下真正跑起来"的那几层**；
> 引擎侧全部改动 = `git diff fde0f25..HEAD -- crates csrc`（73 文件，`blocks/dcp.rs` +260 行最大头）。
> 以下不含 TP3 非对称切分本体（`tp3_geom`/`tp3_shard`、q heads [6,6,4]、moe_inter
> [192,160,160]、vocab 切分、32 对齐 MoE 分片、pack 侧 kv 组优先重排）。

**1. DCP 内核：放开非 2 的幂 `dcp_size`**

- 上游全链路只用 `dcp_mask=dcp_size-1` + `dcp_shift` 的 2 的幂位运算，`dcp.rs` 的
  alloc 闸门直接拒绝非幂。本分支在 6 处内核加**取模/除法路径**（`dcp_hmma_common.cuh`
  的 `dcp_filter_block`、`dcp_paged_attn`、`dcp_sparse_hmma`、`dcp_token_sparse_mqa`、
  `dcp_lse_combine`、`dsa_indexer_prep`），用 `dcp_shift_code()` 返回 -1 作哨兵区分；
  **pow2 快路一行未动**；`ONECAT_DCP_NONPOW2=1` 门控（生产 wrapper 已开）。
- `plan.rs` 新分支：tp 不是 kv heads 的倍数 ⇒ `dcp = tp`。
- 新增 ctest `test_dcp_block_map`：dcp 2/3/4/5/8 × 全 rank × 39 块对显式取模参考，
  验证 dcp=3 的块所有权 **exactly-once**。

**2. DCP 算法：不均 q head 的补齐与查表头映射**

- 上游 `all_gather` 要求各 rank 发**等长** q head；TP3 本地 6/6/4 不等长 ⇒ 原版跑不了。
- **`hq_pad=6` 补齐**：rank2 补 2 个哑 q head（算出的 O 丢弃），(O, LSE) all-gather
  走定长 padded 槽位，不动通信原语。
- **头映射从算式推改成查表** `q_slot_to_global[18]`（小常量缓冲，与 `d_mapped_slots`
  同法上传）。必须查表：各 rank 的本地 q head 已被 kv 组优先重排（非连续区间），
  算式映射会算错 kv head。kernel 内 `gq=map[slot]; if(gq<0) skip; kvh=gq/(16/2)`
  （16q/2kv，GQA 比 8）。
- DCP 描述符扩展 `q_heads_per_rank_padded` / `q_head_map` / `global_q_heads` /
  `global_kv_heads`（校验传**全局** kv heads 而非 local）；`dcp_lse_combine.cu`
  新增 padded 槽位的 LSE combine。验收门：与 dcp=1 **逐 token 一致**（greedy 参考集）。

**3. 预算 / arena 配套修正**

- `buffers.rs`：`idx_per_block` 也要 `/dcp_div` —— dsa indexer 的 k 缓存同样按块分片，
  不除 = 多预留 3×（≈0.22 GB 白占）。
- `dcp.rs` alloc 闸门：`!is_power_of_two()` → `dcp_size>=2 && tp%dcp_size==0`。

**4. 收益链**

KV 原本 3 卡全复制 **6.19 GB/卡** → DCP=3 后每 rank 只存 1/3 块 ≈**2.06 GB/卡**
⇒ 每卡释放 **~4.1 GB** ⇒ MoE offload 从 26 层降到 2 层（**40/40 全常驻**）
⇒ 该层改动单独实测：单流 decode **+73%**、agg4 **+29%**、prefill **+48–53%**
（同口径 bench 中位）；VRAM/GPU 16.10/16.08/16.08 → 15.96/14.64/14.56 GB。

> 一句话：**分片机制是上游的；"dcp=3 + 不均 q head 补齐 + 预算修正"是本分支的。**
> 全部实测数字与方差见 `docs/MEASUREMENTS.md`；相关故障与判坑见 `docs/TROUBLESHOOTING.md`。

## 已知边界（改参数前必看）

- `--gpu-memory-util` 上限 **0.90**（默认值，再高启动 OOM）；
- `--prefill-chunk` 上限 **4096**（8192 启动期 OOM）；
- **GPU0 余量仅 ~360 MB**，任何新增 VRAM 占用都要塞进这 360 MB；
- 端点默认 **未启用 API key**（监听 0.0.0.0，同网段可调用）；启用方法见 `MANUAL.md` §14；
- 冷启动受 5400rpm 机械盘限制（顺序读 84-89 MB/s ⇒ 26.5 GB ≈ 5 分钟），
  先 `deploy/warm-pack.sh` 预热，之后启动只需 11 s；
- 不均 TP3 分片使 rank0 的 `moe_inter=192`（rank1/2 为 160），这是结构性代价；
- pack 与 `tp_size=3` 及引擎 pack 格式绑定：**改并行度 / 更新权重 / 升级引擎 / pack 损坏**
  都要重打（`onecat pack`，约 11 分钟；建议打到新目录再切 `--pack-dir`，见 `MANUAL.md` §5）。

## 许可与来源

- 仓库整体（含 AC922 新增内容）随 1CatRT 一并按 **Apache-2.0** 发布（见 `LICENSE` / `NOTICE`）；
- AC922 新增的文档与脚本亦可按 **MIT** 使用（见 `LICENSE-AC922`），两者任选其一；
- 模型权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（由 NVIDIA Model Optimizer 量化的
  `Qwen/Qwen4-35B-A3B` 衍生），Apache-2.0，见模型卡。
