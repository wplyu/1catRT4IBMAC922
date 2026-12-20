# 实测数据汇总

> 口径一律同 `tools/bench.py`：单流 prime decode（`Count from 1 to 400`，MTP k=5）/ 聚合 n=4 /
> prefill（`mk(80000,0x3333)` = 48,210 token，`max_tokens=4`）。每个测量臂前重启服务，
> 测前轮询 `/health` 到 `running_reqs==0` 再 +6 s。**方差：single ±1% / agg4 ±4% / prefill ±5%。**

## 1. 本版本（三次独立重启）

| 重启 | 单流 | agg4 | prefill29k | 显存 GPU0/1/2 (MiB) |
|---|---|---|---|---|
| #1 | 519 | 1,078 | 10,813 | 16,024 / 14,640 / 14,588 |
| #2 | 521 | 1,072 | 10,738 | — |
| #3 | 530 | 1,127 | 11,459 | — |
| **中位** | **521** | **1,078** | **10,813** | — |

- greedy 与参考集 **4/6**（差异固定 `prose`、`zh`）
- `kv_blocks_free = 34,815 / 34,815`（= 557,040 token），`status = ok`
- 三次重启均 `ready=YES`（CUDA Graph 捕获无失败）

## 2. prefill 子相（chunk 2048，每 rank 每 chunk，ms）

开 `ONECAT_PREFILL_PROFILE=1` 时测（含同步开销，仅供归因，不作基准）。

| 子相 | r0 | r1 | r2 | 占比 |
|---|---|---|---|---|
| moe_experts（40 次 grouped GEMM） | 45.94 | 40.61 | 40.66 | 21.3% |
| hc_ar（80 次 all-reduce × 8 MB） | 24.56 | 37.72 | 37.74 | 17.5% |
| hcm_up | 20.26 | 20.28 | 20.33 | 9.4% |
| dcp_attn | 19.77 | 19.36 | 19.35 | 9.2% |
| gdn_proj | 17.75 | 12.01 | 12.04 | 8.2% |
| hcm_down | 13.57 | 13.62 | 13.66 | 6.3% |
| hc_comb | 13.04 | 12.81 | 12.93 | 6.1% |
| gdn_scan | 11.91 | 11.05 | 11.12 | 5.5% |
| dcp_oag | 7.22 | 7.88 | 7.75 | 3.7% |
| qsa_proj | 7.26 | 7.23 | 5.39 | 3.4% |
| qsa_idx | 4.71 | 4.52 | 6.44 | 3.0% |
| moe_shared | 5.91 | 5.58 | 5.59 | 2.7% |
| gdn_oproj | 5.76 | 5.05 | 5.06 | 2.7% |
| moe_route | 3.96 | 3.96 | 3.99 | 1.9% |
| hcm_norm | 3.10 | 3.34 | 3.07 | 1.6% |
| dcp_qag | 3.21 | 3.21 | 2.96 | 1.5% |
| qsa_oproj | 1.92 | 1.91 | 1.42 | 0.9% |
| ple | 1.53 | 1.53 | 1.53 | 0.7% |
| dcp_comb | 1.03 | 1.03 | 1.31 | 0.6% |
| **TOTAL** | **215.30** | **214.90** | **214.80** | 100% |

同一份数据按 chunk 1024 看：TOTAL 145.35 → **每 token 142 µs**；chunk 2048：105 µs/token
（+26%）；chunk 4096 实测 93 µs/token（+37%，未开 profiler）。

## 3. decode 归因（512k 档，eager，MTP k=5 → tokens=6）

| 阶段 | ms/forward | 占比 |
|---|---|---|
| mlp（MoE 专家） | 16.0 | 66% |
| attn_full（QSA 稀疏 attention） | 2.8 | 12% |
| ar_hc（all-reduce + HC） | 2.2 | 9% |
| gdn | 1.5 | 6% |
| attn_hc | 1.2 | 5% |
| attn / ple / embed / tail | 0.3 | 1% |
| **合计** | **24.1** | 100% |

其中 **26 层 offload × 21.6 MB ÷ 44.3 GB/s = 12.7 ms = mlp 的 79% / decode step 的 53%**
（常驻层 ≈ 0.18 ms/层，offload 层 ≈ 0.49 ms/层）—— 这就是上面两项改动（DCP=3 去复制、embed 挪 host）的立论基础。

## 4. 资源账

| 项 | 值 |
|---|---|
| VRAM/卡 | 16,024 / 14,640 / 14,588 MiB（GPU0 余量 ~360 MB） |
| KV 池 | 34,815 块；每块 71,254 B（main 55,467 + indexer 10,240 + mtp 5,547） |
| KV 覆盖 | 34,815 × 16 = 557,040 token（512k 需 32,768 块） |
| 常驻权重 arena | rank0 9.69 GB / rank1 8.31 GB / rank2 8.24 GB |
| host offload | `vision` 视觉塔 + `embed_tokens`（1.017 GB/卡，replicated） |
| 峰值 host 零拷贝读（decode） | 仅 embed 每 token 一行（4 KB），MoE 已零 offload |
| 模型结构 | hidden 2048 / 16 q head / 2 kv head / head_dim 256 / 40 层（10 QSA + 30 GDN） / hc_count 4 / hc_lowrank 256 |

## 5. 显存预算公式（改参数前先算）

```
ctx_block_cap = max_context / block_size + 2048    （仅当 dcp_div > 1 时生效）
               = 524288 / 16 + 2048 = 34,816
512k 硬下限   = 524288 / 16 = 32,768
每块         = main(166,400/DCP=3=55,467) + indexer_k(10,240) + mtp(5,547) = 71,254 B
```
`indexer_k` 目前**不随 DCP 切分**（10 层 ≈ 356 MB/卡，其中约 237 MB 是可见浪费），
已列入路线图 L4。

## 6. node0 主机内存（服务空闲，TP3 / 512k）

节点布局：`node0` 130,682 MB（GPU0-2 的 CPU DRAM，默认 membind 节点）、`node8` 48,899 MB
（另一颗 POWER9）、`node250-255` 各 16,128 MB（6 张 V100 的 HBM）。

### 6.1 清理页缓存前

| 项 | 值 |
|---|---|
| node0 总量 / 已用 / 空闲 | 130,682 / **115,343**（88.3%）/ 15,339 MB |
| Active(file) / Inactive(file) | 49,860 / 45,216 MB（≈ **95 GB 页缓存**） |
| Active(anon) / Shmem | 8,956 / 5,811 MB |
| onecat 进程（numastat -p） | node0 **14,714 MB**（Private 14,276 + Heap 438 + Stack 0.1）；node8 757 MB |
| 进程 VmRSS | 15,851,520 kB = 15.1 GiB；RssAnon 2.94 GB / RssFile 6.98 GB / RssShmem 5.93 GB |
| 最大映射 | `ple_ngram_fp8.bin` 3×2,123 MB（mmap）；`/dev/zero` 3×1,822 MB（CUDA host-mapped） |
| 引擎账 | `host_weights_gb=1.91` × 3 = 5.73 GB；`vram_weights_gb=9.69/8.31/8.24`；`offloaded_tensors=352` |

### 6.2 清页缓存测试（`sync; echo 1 > /proc/sys/vm/drop_caches`）

| 指标 | 清之前 | 清之后 |
|---|---|---|
| node0 已用 | 115,343 MB | **21,092 MB**（释放 **94.3 GB**，耗时 5.42 s） |
| node0 空闲 | 15,339 MB | 109,591 MB |
| Active(file) / Inactive(file) | 49,860 / 45,216 | 293 / 1,924 |
| 进程 VmRSS | 15,851,520 kB | 15,851,520 kB（**不变**） |
| PLE mmap 三份 | 3×2,123 MB | 3×2,123 MB（**映射页不受影响**） |
| `/health` | ok / kv_free 34815 | ok / kv_free 34815 |
| 真实请求 | PASS | PASS |
| bench single / agg4 | 525 / 1,091 | 530 / 1,127 |
| GPU 显存 | 16,024 / 14,640 / 14,588 | 15,642 / 14,200 / 14,133 |
| 换随机种子 prefill | — | 9,303（首个，冷页）/ 10,549 / 10,532 tok/s |

### 6.2.1 冷页缓存 vs 热页缓存的吞吐（同一套配置，同一天）

⚠ 先用 `bench.py` 测出来的 prefill **312,241 tok/s 是假数**（同 prompt 的前缀缓存命中，KV 还在），
已作废。改用**全新随机种子**的 48k prompt 重测，得到下面这组干净数据：

| 指标 | 热页缓存（基准，3 次重启中位） | **冷页缓存（实测）** | 变化 |
|---|---|---|---|
| 单流 decode | **521**（当天 525 / 530） | **507**（首次 458 为预热） | −3~4%（噪声 ±1%） |
| 聚合 4 流 | **1,078**（当天 1,091 / 1,127） | **1,064 ~ 1,071** | −3~5%（噪声 ±4%） |
| prefill 48k（新 prompt） | **10,813** | **9,275 ~ 9,872，中位 9,598**；再 4 条 9,519 / 9,571 / 10,736 / 9,936 | **−8 ~ −11%** |

**为什么 decode 基本不掉、prefill 掉约 10%**：prefill 会把 PLE n-gram 表（20.48 GB，`/disk1` 机械盘
52 MB/s）里新用到的页**换进来**；decode 阶段每 token 只碰很少的页。实测进程的 PLE 映射常驻从
6.4 GB → **18.5 GB**，VmRSS 15.1 GiB → 27.1 GiB，且这批新增页有相当部分落在 **node8**
（`numastat -p`：node8 0.76 GB → 9.45 GB），node0 仍稳定在 ~22 GB。

⇒ 运维结论：**清缓存不会损坏服务，但要接受 prefill 约 −10%**（page-in 结束后会缓慢回升，
0.5 h 内 8 条新 prompt 的 prefill 在 9.3–10.7k 之间）。若在意 prefill，
就**别在生产时段清页缓存**；或者接受一次性代价，让 PLE 表重新驻留（20.5 GB，需约 6.5 分钟 HDD 读）。

### 6.3 机械盘冷读速度（决定冷启动代价）

| 盘 | 型号 | 类型 | 冷读速度 |
|---|---|---|---|
| `/disk2`（pack `.1cw` 26.5 GB） | ST500LM012（97% 满） | HDD 5400rpm | **87.5 MB/s** |
| `/disk1`（`ple_ngram_fp8.bin` 20.5 GB） | HITACHI HTS54503 | HDD 5400rpm | **52.0 MB/s** |
| `/dev/nvme0n1` | TOSHIBA-RC500 | NVMe | 未用于 pack |

⇒ 热缓存启动 ~40 s（读 13.8 GB/s），**冷缓存启动 ~5-6 分钟**（26.5 GB ÷ 87.5 MB/s ≈ 303 s）
⇒ `TimeoutStartSec` 已从 300 提到 **600**。

⚠ 顺序读实测：`dd bs=8M` 顺序拖三个分片 = **84–89 MB/s**（rank0 130 s、rank1 87 s、rank2 85 s，
26.5 GB 共 ~5 分钟）。**引擎的并行读取速率未实测**（那次尝试失败于一个无关的日志权限 bug），
所以"冷启动 5-6 分钟"是基于顺序读的下限估算。
**已实测的是**：预热页缓存之后启动只要 **11 s**（第二个实例 B 的 `/ready=200` 时间）。
⇒ 冷启动前先 `deploy/warm-pack.sh` 预热（5 分钟），再启动（11 s）。

## 7. 双实例对比（A：GPU0-2 + node0，:18000 ｜ B：GPU3-5 + node8，:18001）

两实例引擎配置完全一致（TP3/DCP=3、int8 KV、512k、chunk 4096、MTP 5、util 0.90），
只换设备集与 NUMA 节点；prefill 全部用全新随机种子 48k prompt。

### 7.1 单独测（另一实例空闲）

| 指标 | A（GPU0-2 + node0，130.7 GB DRAM） | B（GPU3-5 + node8，48.9 GB DRAM） | B/A |
|---|---|---|---|
| 单流 decode | 518（505 / 518 / 518） | **520**（521 / 520 / 520） | +0.4% |
| agg4 | 1,065 | **1,083** | +1.7% |
| prefill 48k | 10,584（10,559–10,586） | **10,708**（10,660–10,721） | +1.2% |
| kv_free | 34,815 / 34,815 | 34,815 / 34,815 | — |
| VRAM | 15,641 / 14,199 / 14,131 MiB | 15,641 / 14,199 / 14,134 MiB | — |
| greedy vs A 参考集 | 4/6（prose/zh） | 4/6（prose/zh，差异项相同） | — |

### 7.2 同时测（并发干扰）

| 场景 | A | B |
|---|---|---|
| 并发 prefill | 10,503（−0.8% vs 单测） | 10,703（−0.05%） |
| 并发单流 decode | 518 | 521 |

### 7.3 资源占用（两组同时在跑）

| 节点 | MemTotal | MemUsed | 说明 |
|---|---|---|---|
| node0 | 130,682 MB | 47,993 MB | A 的 ~15 GB + 预热的 26.5 GB pack 页缓存 |
| node8 | 48,899 MB | 27,484 MB | B 的 ~15 GB + 共享 PLE 页缓存的一部分 |
| GPU0-2 | 3×16,384 MiB | 15,641 / 14,199 / 14,131 | 实例 A |
| GPU3-5 | 3×16,384 MiB | 15,641 / 14,199 / 14,134 | 实例 B |

`numastat -p`：A（pid 3555785）node0 Private 17,818 MB / node8 9,472 MB；
B（pid 3587926）node0 1,171 MB / node8 8,590 MB（PLE 页缓存是两者共享的同一份页）。

### 7.4 结论

1. **socket B 不慢**：1–2% 的差距落在噪声里；MoE 全常驻 VRAM + host 每 token 只读 embed 一行，
   48.9 GB vs 130.7 GB 的 DRAM 通道差打不出来。
2. **可以同时跑满**：并发时 prefill 掉 <1%，CPU/DRAM/GPU 真隔离（A=CPU 0-87+node0，B=CPU 88-175+node8）。
3. 启动：**预热页缓存后 B 只用了 11 s 就 `/ready=200`**（冷启动受机械盘限制，见 §6.3）。
