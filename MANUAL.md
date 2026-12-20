# 1CatRT · Qwen4-35B-A3B-NVFP4 · AC922 TP3 部署说明书（v13）

> **一句话**：在 IBM AC922 上用 3 张 V100 + node0 的一致性 DRAM，把 `RadixArk/Qwen4-35B-A3B-NVFP4`
> 部署成一个 **512k 上下文、int8 KV、MTP 5 步、可 LAN 服务**的生产端点：
> **单流 decode 521 tok/s ｜ 聚合 4 流 1,078 tok/s ｜ prefill（48,210 token prompt）10,813 tok/s**。
> 同一台机器还可以再起一个 TP3 实例**用满六卡**（§16）。
>
> 本说明书配合本分支的 `deploy/`（systemd + 启动/重启脚本）、`tools/`（测量与验收）与
> `docs/`（实测数据与故障排查）使用，可把一台空白的 AC922 复现到同一状态。

---

## 0. 适用范围与前提

- **硬件**：必须是有 NVLink2 的统一内存 IBM Power 机器（AC922 8335-GTW）。这套数字与"显存/DRAM 预算"
  强绑定，换机器请只参考方法论（§10、§11），不要照抄参数。
- **资源边界**：**单实例的口径是 GPU 0,1,2 + node0 的 ~130 GB DRAM**（§1-§15 的所有数字都在这个口径下）。
  在此基础上，**§16 给出用满六卡的方案**：GPU3-5 + node8 起**第二个完全相同的 TP3 实例**，
  整机 = 2 × (3 卡 TP3 + 512k + 4 并发)。因此仍然没有 TP6、没有 TP4。
- **TP 为什么只能是 3**：模型 `num_key_value_heads = 2`，TP 必须能整除 KV head 数；TP4/TP6 不满足
  （TP3 也不满足，但要靠"KV 三卡全复制 → DCP=3 去复制"绕开，这正是本版本做的事）。
  另一个独立理由是 GPU0-2 与 GPU3-5 之间是 SYS（跨 socket、无 NVLink），跨组 TP 也不成立。
- **不在范围内**：流水线并行（该模型族 `supports_pipeline_parallel = false`）；
  多机；量化/重训练；跨 socket 的单实例（TP6）。

---

## 1. 交付一览（本版本的能力）

| 项 | 值 |
|---|---|
| 端点位 | `http://0.0.0.0:18000`（`--host/--port` 的默认值） |
| 模型 | `RadixArk/Qwen4-35B-A3B-NVFP4`（experts-only NVFP4 W4A4 + FP8 PLE；上游 `Qwen/Qwen4-35B-A3B`，Apache-2.0） |
| 并行 | TP=3 / PP=1 / DCP=3，设备 `0,1,2`；q head 布局 `[6,6,4]` |
| 上下文 | `--max-context 524288`（512k），int8 KV，KV 池 **34,815 块 = 557,040 token** |
| 并发 | `--max-concurrency 4`；MTP `--mtp-steps 5`；`--prefill-chunk 4096` |
| MoE 权重 | **40/40 层全部常驻 VRAM**（只有 `embed_tokens` 与 `vision` 在 host） |
| 吞吐（`tools/bench.py`，三次独立重启中位） | 单流 **521 tok/s** ｜ 聚合 4 流 **1,078 tok/s** ｜ prefill 48,210-token **10,813 tok/s** |
| 显存 | 16,024 / 14,640 / 14,588 MiB（GPU0 余量 ~360 MB，**GPU0 是限制方**） |
| 正确性 | greedy 6 条 prompt 与参考集 **4/6 逐字节一致**（差异固定为 `prose`/`zh` 两条同义改写） |
| 稳定性 | 3/3 次连续干净重启（CUDA Graph 捕获偶发失败需重试） |

---

## 2. 硬件与软件前置

### 2.1 硬件（实测）

| 项 | 值 |
|---|---|
| 主机 | IBM AC922 8335-GTW，2×POWER9（`nproc` = 176 线程），269 GB RAM |
| GPU | 6× Tesla V100-SXM2-16GB；**只用 0,1,2** |
| 拓扑 | GPU0↔1↔2 **NVLink2 三角**，每对 ~50 GB/s/方向 |
| DRAM / 一致性显存 | node0 DRAM 130,682 MB（GPU0-2 的 host 侧）；GPU 显存被映射为 host NUMA 250-255 |
| 关键带宽 | 单卡零拷贝 host 读 **44.3 GB/s**；三卡聚合 132.9 GB/s；POWER9 VSX 读 139.1 GB/s |
| 显存粒度 | 16384 MiB/卡；引擎侧 `--gpu-memory-util` 限 **0.90（默认）** |

### 2.2 软件（实测）

| 项 | 值 |
|---|---|
| OS | AlmaLinux 8.10 ppc64le |
| 驱动 / CUDA | 550.54.15 / CUDA 12.4（`nvidia-smi`） |
| Rust | rustc 1.97.1 / cargo 1.97.1（Red Hat module） |
| C++ 工具链 | **gcc-toolset-13**（`/opt/rh/gcc-toolset-13/root/usr/bin/g++`；系统 gcc 8 编不动 SM70 内核）+ `ninja` |
| Python | 3.11.5（仅用于工具脚本） |
| 引擎 | 1CatRT v2.0.0，源码 `/home/wade/1catrt/src`（git 仓库，基线 commit `fde0f25`） |
| 引擎改动 | 本分支 `ac922-tp3-v13` 相对上游 `fde0f25` 的那个提交（见 §3） |

### 2.3 目录布局

| 路径 | 内容 |
|---|---|
| `/home/wade/1catrt/src` | 1CatRT 源码（workspace 根是 `src/crates`，不是 `src`） |
| `/home/wade/1catrt/src/crates/target/release/onecat` | 编译出的二进制 |
| `/home/wade/1catrt/src/build/cpp` | SM70 CUDA/NVLink C++ 动态库（`ONECAT_SM70_LIB_DIR`） |
| `/disk1/q4/model` | HF 原始权重（`config.json` / `safetensors` / tokenizer） |
| `/disk2/q4/packs/qwen4_35b_tp3x` | **TP3 pack**（本版所用的 `.1cw` 分片） |
| `/disk2/q4/packs/qwen4_35b_tp4` | 仅供 `ple_ngram_fp8.bin` 复用（symlink），**不要用它启动 TP3** |
| `/usr/local/bin/qwen4-tp3-run.sh` | 生产 wrapper（本仓库 `deploy/qwen4-tp3-run.sh` 的安装副本） |
| `/etc/systemd/system/onecat-qwen4-tp3.service` | systemd unit |
| `/home/wade/logs/qwen4-tp3.log` | 日志文件（**常为 0 字节，见 §12**） |
| `/home/wade/1catrt/.catkey` | API key 文件（可选鉴权，见 §14） |

---

## 3. 获取 1CatRT 源码（本分支）

```bash
# 本分支 = 上游 1CatRT 2.0.0（基线 fde0f25）+ 一个合并后的 AC922 提交
git clone -b ac922-tp3-v13 https://github.com/wplyu/1catRT4IBMAC922.git src
cd src && git log --oneline -2        # 顶端就是 AC922 改动，其父为上游 fde0f25
git diff fde0f25..HEAD --stat         # 看改了多少（crates/ + csrc/ + 文档）
```

相对上游的改动一览（**这就是本版本的全部内容**）：

| 改动 | 内容 | 实测效果 |
|---|---|---|
| MoE/vision host offload | 32 对齐的 MoE 分片、MoE/vision host offload + prefill staging、256k/512k KV 支持 | 可跑 512k 的基础 |
| 拷贝与计算重叠 | offload 专家的 staging 拷贝与 attention / GDN / all-reduce 重叠（copy stream + event） | prefill **+23%** |
| GDN prefix 快照槽上限 | `ONECAT_GDN_PREFIX_SLOTS_MAX` → 换出显存 | decode +6~8% |
| profile / 统计工具（env 门控，默认关） | decode 相位 profiler（`ONECAT_PROFILE_DECODE`）、MoE 路由直方图（`ONECAT_MOE_ROUTE_STATS`）、prefill 子相（`ONECAT_PREFILL_PROFILE`） | 归因用 |
| SM70 DCP 内核支持非 2 的幂 `dcp_size` | `ONECAT_DCP_NONPOW2` 门控 | DCP=3 的前提 |
| **DCP=3（KV 去复制）** | 三卡全复制的 KV 变三分片（`hq_pad=6` + kv 组有序 pad/unpad 头查表）+ KV 池 cap | single 口径下省 ≈4 GB 显存 |
| **`WORLD_SIZE==3` 的 LL 1-RTT all-reduce** | sentinel-push NVLink 集合通信（`ONECAT_COMM_LL_W3=1` 启用，默认关） | 低延迟 all-reduce |
| **`embed_tokens` 挪 host** | `embed` offload 记号 + host-replicated 前缀广播修复 | single 口径 +11.5% |
| **`--prefill-chunk 4096`**（配置项） | 摊薄每 forward 的固定开销（80 次 all-reduce、80 次 HC 混流、小 M GEMM） | prefill +37% |

> 这些改动是**一起发布**的（本分支只有一个合并提交），
> 上面的"实测效果"是各自单独打开时的边际收益，别把它们相加。

---

## 4. 构建

```bash
# Rust（约 3 分 45 秒）
cd /home/wade/1catrt/src/crates
cargo build --release -j 32        # 产物 crates/target/release/onecat

# C++（SM70 内核与 NVLink 集合通信；只有 csrc/ 改动才需要，约 90 秒）
# 首次需要先 configure（CMake + Ninja，CUDA 目标架构 70）
cmake -S csrc/sm70 -B build/cpp -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 16      # 产物 build/cpp/lib1cat_sm70.so，运行时由 ONECAT_SM70_LIB_DIR 指向
# 之后改过 csrc/ 只需：cmake --build build/cpp -j 16
```

要点：
- **workspace 根是 `src/crates`**（`cargo build` 在 `src/` 下会报 `could not find Cargo.toml`）。
- 本分支改了 `csrc/`（SM70 非 2 的幂 DCP 内核、LL 1-RTT all-reduce、KV 去复制），所以首次部署 **Rust 与 C++ 都要构建**；
  之后只改 Rust 就只跑 `cargo build`。
- ppc64le 上需要 **gcc-toolset-13**（`cmake -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/g++`，
  或先 `scl enable gcc-toolset-13 bash`），系统 gcc 8 编不动。
- 生产 wrapper 里 `LD_LIBRARY_PATH` 也指向 `build/cpp`，`CUDA_MODULE_LOADING=EAGER` 减少首次加载抖动。

---

## 5. 权重与 pack

```bash
# 从 HF 权重生成 TP3 pack（一次性，约 11 分钟 / 26.5 GB）
onecat pack --model /disk1/q4/model --out /disk2/q4/packs/qwen4_35b_tp3x --tp 3
```

pack 目录内容（实测）：

| 文件 | 说明 |
|---|---|
| `rank0.1cw` 11.60 GB / `rank1.1cw` 7.47 GB / `rank2.1cw` 7.40 GB | 三卡分片；**rank0 明显更大，因为不均 TP3 分片**（`moe_inter=[192,160,160]`、`gdn_k=[6,5,5]`、`gdn_v=[12,10,10]` 的超额部分全在 rank0） |
| `pack_meta.json` | `tp_size 3 / pp_size 1 / dedup_replicated true / shard_embed_tokens false / has_ple true / has_mtp true / total_disk_bytes 26,476,202,752` |
| `ple_ngram_fp8.bin` | 20.48 GB PLE n-gram 表（symlink 到 `qwen4_35b_tp4` 目录里的同一份） |
| `config.json` / `tokenizer.json` / `chat_template.jinja` | 模型配置与模板 |

**什么时候需要重打 pack**（pack 与 `tp_size=3` 及引擎 pack 格式绑定，见 `pack_meta.json`）：

- 改 TP 并行度（本机没有 TP4/TP6，见"已知边界"；真要试也得先重打）；
- 更新模型权重（`--model` 指向新的 HF 目录）；
- 升级引擎且 pack 格式变化；
- pack 损坏（症状通常是启动失败或 greedy 0/6，见 `docs/TROUBLESHOOTING.md`）。

重打约 11 分钟、写 26.5 GB。**建议重打到新目录**（如 `qwen4_35b_tp3x_v2`），
验证通过后再改 wrapper 的 `--pack-dir` 切换；不要直接写正在运行服务所用的目录。

模型关键结构（`config.json` 的 `text_config`）：

```
hidden_size 2048   num_attention_heads 16   num_key_value_heads 2   head_dim 256
num_hidden_layers 40   full_attention_interval 4        ⇒ 10 层 full attention(QSA) + 30 层 GDN
moe_intermediate_size 512   num_experts 256
hc_count 4   hc_lowrank 256                             ⇒ Hyper-Connection 低秩混流
linear_num_key_heads 16   linear_num_value_heads 32
vocab_size 248320   max_position_embeddings 1048576
```

启动时应看到这一行（可用来确认几何与分片）：

```
[3] Parallel : TP=3 PP=1 DCP=3 devices=[0, 1, 2]
q_heads=[6,6,4] kv_local=[2,2,2] kv_full_replicate=true
moe_inter=[192,160,160] shared_inter=[192,160,160] vocab=[82774,82774,82772]
gdn_k=[6,5,5] gdn_v=[12,10,10]
```

---

## 6. 配置（本版本生效值）

### 6.1 环境变量（`deploy/qwen4-tp3-run.sh`）

| 变量 | 值 | 作用 |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0,1,2` | 只用三张卡（GPU3-5 属 node8，不动） |
| `ONECAT_SM70_LIB_DIR` | `/home/wade/1catrt/src/build/cpp` | SM70 C++ 动态库目录 |
| `LD_LIBRARY_PATH` | 同上目录 | 运行时加载 |
| `CUDA_MODULE_LOADING` | `EAGER` | 避免首次请求触发模块惰性加载抖动 |
| `ONECAT_COMM_LL_W3` | `1` | 打开 W=3 的 1-RTT sentinel-push NVLink all-reduce（**+26 MiB VRAM**，必须等显存腾出来才开） |
| `ONECAT_DCP_NONPOW2` | `1` | 允许 DCP=3 这种非 2 的幂切分（DCP=3 的前提） |
| `ONECAT_OFFLOAD_MOE_LAYERS` | `vision,embed` | 只把视觉塔与 `embed_tokens` 放 host；**40 层 MoE 全部常驻**（仅 `vision` 与 `embed` 记号） |
| `ONECAT_GDN_PREFIX_SLOTS_MAX` | `6` | GDN prefix 快照槽上限（V3：用"小状态换大权重"） |

启动进程还要用 `numactl --cpunodebind=0 --membind=0` 把主线程钉在 node0，
并 `ulimit -l unlimited` / `ulimit -s unlimited`。

### 6.2 CLI 参数（生效值）

```bash
onecat serve \
  --model /disk1/q4/model \
  --pack-dir /disk2/q4/packs/qwen4_35b_tp3x \
  --tp 3 --devices 0,1,2 \
  --kv-codec int8 \
  --mtp-steps 5 \
  --max-context 524288 \
  --prefill-chunk 4096 \
  --max-concurrency 4 \
  --gpu-memory-util 0.90 \
  --served-name qwen4 \
  --host 0.0.0.0 --port 18000   # 这两个就是 CLI 默认值
```

| 参数 | 生效值 | 备注 |
|---|---|---|
| `--gpu-memory-util` | **0.90**（默认值） | 0.90 是上限；调到 0.90 以上会启动 OOM |
| `--prefill-chunk` | **4096**（默认值） | 关键参数（1024 → 4096 使 prefill +37%）；8192 启动期 OOM |
| `--mtp-steps` | 5 | 7 无变化，8 被拒 |
| `--max-context` | 524288 | 需要 ≥32,768 个 KV 块 |
| `--max-concurrency` | 4 | 512k 档实测聚合 4 流最优 |
| `--kv-codec` | int8 | int8 每 token KV；每块 71,254 B（DCP=3 下） |
| `--host` / `--port` | 0.0.0.0 / 18000 | 均为默认值 |
| `--api-key` | **未设置**（见 §14） | 设置后除 `/health`、`/ready`、`/metrics` 外都要求 Bearer / x-api-key |
| `--served-name` | `qwen4` | 不设时取 `--model` 目录名（本机为 `model`） |

> ### ⚠ 历史坑（已在 `deploy/qwen4-tp3-run.sh` 修掉，务必保留修复）
> 早先的 wrapper 在 `--max-concurrency 4` 末尾**漏了续行符 `\`**，而脚本末尾是 `exec`，
> 导致后面五行（`--gpu-memory-util 0.88` / `--api-key` / `--served-name` / `--host` / `--port`）
> **从未生效**。后果：实际生效的是默认值（util 0.90、host 0.0.0.0、port 18000、无鉴权、served name `model`）。
> 本说明书 §6.2 与全部性能数字都是按**实际生效配置**记录的；`--gpu-memory-util 0.88` 属于"本意但从未生效"。
> 如果你要改这些参数，先确认它们真的进了进程命令行：
> `ps -eo args | grep "onecat serve"` ← 这是唯一的真相来源。

---

## 7. 安装（systemd）与重启协议

```bash
# 1) 安装三个文件
install -m 0755 deploy/qwen4-tp3-run.sh      /usr/local/bin/qwen4-tp3-run.sh
install -m 0644 deploy/onecat-qwen4-tp3.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable onecat-qwen4-tp3

# 2) 重启（必须用零显存协议，见下）
ONECAT_SUDO_PW_FILE=/tmp/.pw bash deploy/qwen4-tp3-restart.sh restart
```

### 7.1 为什么必须"零显存重启"（AC922 专有，硬规则）

AC922 是 POWER9 + NVLink2 **统一内存**（GPU 显存被映射为 host NUMA 250-255）。
`systemctl restart` 时旧进程若拿不到优雅退出，停服后 GPU0-2 会**残留 ~400-460 MiB 未归还**，
新实例在少了几百 MB 的显存上启动 ⇒ CUDA Graph 捕获 / 首个请求可能 OOM 并把引擎标成 unavailable。

因此本仓库的 unit 已设置：

```ini
KillSignal=SIGTERM
TimeoutStopSec=60
SuccessExitStatus=143
```

而 `deploy/qwen4-tp3-restart.sh` 做的是：**stop → 轮询 `nvidia-smi` 到每卡显存 == 0（容忍 ≤500 MiB 残留并告警）
→ start → 轮询 `/ready` 最多 `ONECAT_READY_POLLS`×3 s（默认 200 = 600 s）
→ 抓 `CUDA Graph capture failed|MTP round failed|illegal` → 打印 `/health`**。
若重启失败（`ready=NO`），直接重跑一次即可；**判定一次改动成立需 ≥3 次连续干净重启**。

### 7.2 冷启动代价：pack 在机械盘上（`TimeoutStartSec=600`）

权重 pack 与 PLE 都在**机械盘**上（`/disk2` 实测 87.5 MB/s，`/disk1` 52.0 MB/s；两块都是 5400rpm 盘，
`/disk2` 已用到 97%）。所以启动耗时完全取决于页缓存热不热：

| 页缓存 | 26.5 GB `.1cw` 读取 | 启动耗时 |
|---|---|---|
| 热（页缓存命中，实测 13.8 GB/s） | ~2 s | **11 s**（实例 B 的 `/ready=200` 实测） |
| 冷（刚清过缓存 / 刚开机） | 顺序读 84–89 MB/s ⇒ ≥300 s（引擎并行读可能更慢，未实测） | **≥5 分钟** |

⇒ unit 的 `TimeoutStartSec` 必须是 **600**（曾为 300，冷启动会直接被 systemd 判失败）；
`qwen4-tp3-restart.sh` 的 `/ready` 轮询同样放宽到 600 s。
冷启动前先跑 `bash deploy/warm-pack.sh`（顺序预热 26.5 GB，实测 5 分钟），再启动（11 s）。

---

## 8. 验收清单（每一步都必须过）

```bash
# ① 重启结果：ready=YES pid=<n>，且健康行 status ok kv_free 34815 running 0
ONECAT_SUDO_PW_FILE=/tmp/.pw bash deploy/qwen4-tp3-restart.sh check

# ② 端点活着（注意：/health 200 ≠ 引擎可用，必须看 status 字段）
curl -s http://127.0.0.1:18000/health | python3 -m json.tool | head -20

# ③ 发一条真实请求（enable_thinking 必须为 false，否则 content 可能为空）
python3 tools/verify.py

# ④ 正确性：greedy 6 条 prompt 与参考集比对，应为 4/6（差异固定 prose/zh）
python3 tools/greedy_ref.py /tmp/g_new.json
python3 - <<'PY'
import json
a=json.load(open("docs/greedy_reference.json")); b=json.load(open("/tmp/g_new.json"))
same=[k for k in a if a[k]["sha"]==b.get(k,{}).get("sha")]
print("match %d/%d diffs=%s" % (len(same), len(a), sorted(set(a)-set(same))))
PY

# ⑤ 性能基线
python3 tools/bench.py            # 期望 ≈ single 521 / agg4 1078 / prefill29k 10813
```

期望的健康值（512k 档、chunk 4096）：

| 字段 | 期望 |
|---|---|
| `status` | `ok` |
| `kv_blocks_free` / `kv_blocks_total` | `34815 / 34815` |
| `running_reqs` | `0`（发请求前） |
| `nvidia-smi` 显存 | `16,024 / 14,640 / 14,588 MiB`（±100 MiB） |

> ⚠ 若 `status` 为 `unavailable`，说明引擎启动阶段出过错（多为 OOM 或权重读失败），别被 HTTP 200 骗了。

---

## 9. 性能基线与测量口径

**测量口径（所有版本一致，禁止中途更换）**：`tools/bench.py`
- 单流：prime 探针 `Count from 1 to 400, comma separated, nothing else.`，`max_tokens=300`；
- 聚合：同探针 4 路并发；
- prefill：`mk(80000 chars, seed=0x3333)` ≈ **48,210 token**，`max_tokens=4`；
- 每次测量前必须**重启服务**（否则前缀缓存命中会出现 300k+ tok/s 的假数），并轮询 `/health`
  至 `running_reqs == 0` 再 +6 s settle；
- 方差（同配置跨重启）：single **±1%**、agg4 **±4%**、prefill **±5%** ⇒ 结论要用**三次独立重启取中位**。

**本版本的实测数字**（三次独立重启的中位）：`single 519/521/530 → 521`，
`agg4 1078/1072/1127 → 1078`，`prefill29k 10,738/11,459/10,813 → 10,813`。

| 指标 | 本版本（chunk 4096） | 参考：同机 chunk 1024（上游默认） |
|---|---|---|
| 单流 decode | **521 tok/s** | 523（与 chunk 无关） |
| 聚合 4 流 | **1,078 tok/s** | 1,096（与 chunk 无关） |
| prefill（48,210 token） | **10,813 tok/s** | 7,884 |

**prefill 子相拆解**（chunk 2048，每 rank 每 chunk，ms；开 `ONECAT_PREFILL_PROFILE=1` 时测）：

| 子相 | r0 | r1/r2 | 占比 |
|---|---|---|---|
| moe_experts | 45.94 | 40.61 / 40.66 | 21.3% |
| hc_ar（80 次 all-reduce × 8 MB） | 24.56 | 37.72 / 37.74 | 17.5% |
| hcm_up + hcm_down + hc_comb + hcm_norm | 20.3 / 13.6 / 13.0 / 3.3 | ≈同 | 23.4% |
| dcp_attn | 19.77 | 19.36 / 19.35 | 9.2% |
| gdn_proj | 17.75 | 12.01 / 12.04 | 8.2% |
| gdn_scan / gdn_oproj | 11.9 / 5.8 | | 8.2% |
| dcp_oag / dcp_qag / dcp_comb | 7.2 / 3.2 / 1.0 | | 5.3% |
| qsa_proj / qsa_idx / qsa_oproj | 7.3 / 4.7 / 1.9 | | 6.4% |
| moe_shared / moe_route | 5.9 / 4.0 | | 4.6% |

> 读法：**必须按 rank 分开看**。rank1/2 的 `hc_ar` 比 rank0 长 13 ms 不是通信慢，是在等 rank0
> （不均 TP3 分片）；`cnt/3` 才是每 rank 每 forward 的真实调用次数。

---

## 10. 更进一步：调优手册（如果要在本版之上继续）

实测数据见 `docs/MEASUREMENTS.md`；这里只给操作顺序。

### 10.1 第一原则：显存是唯一的硬资源
每轮有效改动都是"**先用小状态/去复制换出显存 → 再把显存换成更少的 host 读、更大 chunk、更多常驻层**"。
动手前先把预算算出来：

```
每 KV 块（DCP=3 实测 71,254 B）：
  main KV    166,400 B / 3 = 55,467 B
  indexer k-cache            10,240 B   ← 目前未按 DCP 切分，10 层 ≈ 356 MB/卡
  mtp                         5,547 B
KV 池上限：ctx_block_cap = max_context/block_size + 2048（只在 dcp_div>1 时生效）= 34,815 块
512k 下限：524288 / 16 = 32,768 块
限制方：GPU0（rank0 权重最大）——每次改动先看 GPU0 余量
```

### 10.2 归因工具（env 门控，生产默认关闭）

| 开关 | 作用 | 注意 |
|---|---|---|
| `ONECAT_PREFILL_PROFILE=1` | prefill 相位 + 子相 profiler（Sync 模式） | **测速时必须关掉**（开着 prefill 掉 ~35%） |
| `ONECAT_PROFILE_DECODE=1` | decode 相位 profiler | **必须同时 `--no-cudagraph`**（eager 才能同步） |
| `ONECAT_MOE_ROUTE_STATS=1` | 专家路由频次直方图 | 用来判断"热专家"类杠杆值不值 |
| 子相打点 | `super::prof::mark_sub(stream, "label")` 一行即可（不开 profiling 时零成本） | 累加器必须 per-rank（thread-local），否则会把锁步等待算成 all-reduce 慢 |

日志里 `PROF fwd rK tokens=… total=…ms <label>=<ms>/<cnt>`；`tools/prof_parse.py` 按 rank 汇总成表。
`[AR-PATH]` 行会告诉你大消息 all-reduce 走哪条路（本机 prefill 走 `RS+AG`）。

### 10.3 杠杆菜单（按实测收益）

| 杠杆 | 收益 | 前置/代价 |
|---|---|---|
| `--prefill-chunk` 1024→4096 | prefill **+37%** | 要显存；8192 启动 OOM（`vram_pool.cpp:88`） |
| DCP=3 KV 去复制 | single **+73%** | 需 `ONECAT_DCP_NONPOW2=1` + KV 池 cap；省 2/3 KV ≈ 4 GB |
| staging 拷贝重叠 | prefill **+23%** | 零 VRAM |
| `embed_tokens` 挪 host | single **+11.5%** | 必须带 `host_replicated_bytes` 广播 |
| `ONECAT_COMM_LL_W3=1` | single **+10%** | +26 MiB VRAM，先腾显存 |
| `ONECAT_GDN_PREFIX_SLOTS_MAX=6` | decode **+6~8%** | 换出显存后少 offload 层 |
| 未做：rank0 不均分片（`moe_inter` 16 对齐 176/176/160） | prefill 约 −8% | 需确认 NVFP4 grouped GEMM 对齐 |
| 未做：hc_ar 的 RS+AG 内核效率 | r0 26 GB/s vs NV2 ~50 GB/s | 纯 C++，值得单独 bench |
| 未做：HC 混流按 token 分片（占 prefill 23%） | 省 2/3 GEMM | 每次要 gather 8 MB |
| 未做：indexer k-cache 随 DCP 切分 | 释放 ~237 MB/卡 | kernel 级 |

### 10.4 负结果（已实测，别再试）
- staging **双缓冲** + 提前一层预取：prefill **−8%**（VRAM 写带宽与 GEMM 读争用）→ 已回滚。
- `--gpu-memory-util 0.90` 在 KV 三卡全复制（DCP=1）的配置下 OOM；`--mtp-steps 7` 无变化。
- 热专家常驻：路由分布仅 ~2 倍偏斜（top10 仅 7.9%），上限 +8~13% → 判死。
- `ONECAT_HC_M8=0`：single −15% → 保持开启。
- `--prefill-chunk 8192`：启动 OOM。

---

## 11. 容量与边界（改任何参数前先看这里）

| 约束 | 值 | 说明 |
|---|---|---|
| KV 池 | 34,815 块 = 557,040 token | 512k 档需要 ≥32,768 块；本版有 2,047 块余量 |
| GPU0 余量 | ~360 MB | 任何新增 VRAM 占用都必须塞进这 360 MB |
| `--gpu-memory-util` | 上限 0.90（默认） | 再高启动 OOM |
| `--prefill-chunk` | 上限 4096 | 8192 启动 OOM |
| `--max-concurrency` | 4 | 512k 档实测最优 |
| 显存账 | 16,024 / 14,640 / 14,588 MiB | GPU0 最高 |
| **node0 内存账** | 总量 130,682 MB；服务空闲时已用 115,373 MB，其中 **~95 GB 是可回收页缓存**，匿名仅 ~9 GB | 见 §11.1 |
| 服务自身在 node0 上的内存 | **~14.7 GB**（host 权重 arena 5.73 GB + PLE mmap 6.4 GB + CUDA host-mapped 5.5 GB，部分重叠）+ node8 0.76 GB | 见 §11.1 |

### 11.1 node0 内存构成（实测）与"页缓存能清吗"

| 项 | 值 |
|---|---|
| node0 总量 / 已用 / 空闲 | 130,682 / 115,373（88.3%）/ 15,309 MB |
| 文件页缓存 | Active(file) 49,860 + Inactive(file) 45,216 ≈ **95 GB**（读 26.5 GB `.1cw` + 20.5 GB PLE 留下的） |
| 匿名内存 | Active(anon) 8,959 MB；Shmem 5,811 MB |
| onecat 进程 | numastat -p：node0 **14,714 MB**（Private 14,276 + Heap 438）+ node8 757 MB；VmRSS 15.1 GiB（RssAnon 2.8 / RssFile 6.65 / RssShmem 5.66 GiB） |
| 引擎账 | `host_weights_gb=1.91` × 3 rank = **5.73 GB**；`vram_weights_gb=9.69/8.31/8.24`；`offloaded_tensors=352` |
| 映射 | `ple_ngram_fp8.bin` 3×2,123 MB = 6.4 GB（mmap）；`/dev/zero` 3×1,822 MB = 5.5 GB（CUDA host-mapped） |

**页缓存可以清，而且不影响正在跑的服务**（实测）：

```bash
sudo sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'   # 1 = 只丢干净页缓存；3 还会丢 slab
```

| 指标 | 清之前 | 清之后 |
|---|---|---|
| node0 已用 | 115,343 MB | **21,092 MB**（释放 94.3 GB，耗时 5.42 s） |
| node0 空闲 | 15,339 MB | 109,591 MB |
| 进程 VmRSS / PL​E 映射 | 15,851,520 kB / 3×2,123 MB | **完全不变**（映射页不会被 drop） |
| `/health` | ok，kv_free 34815 | ok，kv_free 34815 |
| 真实请求 / greedy | PASS / 4-6 | PASS / 4-6 |
| bench single / agg4 | 525 / 1,091 | 530 / 1,127（噪声内） |
| **新 prompt 的 prefill 48k** | **10,813**（基准） | **9,275–9,872，中位 9,598**（−8~11%） |
| PLE 映射常驻 | 6.4 GB | 6.4 → **18.5 GB**（新 prompt 触发换页），VmRSS 15.1 → 27.1 GiB |
| GPU 显存 | — | 15,642 / 14,200 / 14,133 MiB（不变） |

> ⚠ 清缓存后若用 `bench.py` 原 prompt 测 prefill，会读到 **312,241 tok/s** —— 那是**前缀缓存命中**的假数
> （prompt 先前测过、KV 还在），与清缓存无关；测 prefill 必须换随机种子。

结论与注意：
1. **运行中的服务不坏，decode 也不掉**（507 vs 521、1,064-1,071 vs 1,078，均在噪声内）——
   它在跑的时候不读 pack（权重已在 VRAM 与 host arena 里），PLE 那 6.4 GB 是**映射页**，
   `drop_caches` 不动它（`echo 1` 会跳过脏页与映射页）。
2. **prefill 会掉约 10%**（10.8k → 9.6k）：新 prompt 要换入 PLE n-gram 表的页，而它在 `/disk1`
   机械盘（52 MB/s）。换页过程中映射常驻会从 6.4 GB 涨到 ~18.5 GB（新增页多落在 **node8**）。
   ⇒ 生产时段别清；要清就挑空闲窗口，清完接受一次性的换页代价。
3. **代价还在下次重启**：pack 在机械盘上，冷启动要 ~5-6 分钟（见 §7.2）⇒ `TimeoutStartSec=600` 必须到位。
4. 长期不需要定期清：页缓存不是"占用"，内核会在有压力时自动回收；
   只有要跑别的大内存作业时手动 `drop_caches` 才有意义。

---

## 12. 故障排查

| 症状 | 原因 | 对策 |
|---|---|---|
| `ready=NO`，日志有 `CUDA Graph capture failed` / `MTP round failed` / `illegal` | 捕获偶发失败或残留显存 | 重跑一次重启；仍失败则查 `nvidia-smi` 是否归零 |
| 清过页缓存后重启"起不来"、启动超时 | pack 在机械盘，冷读 26.5 GB 约 300 s，撞 `TimeoutStartSec` | 已把 `TimeoutStartSec` 提到 600（§7.2）；或先 `cat rank*.1cw >/dev/null` 预热 |
| `node0 已用 115 GB`、担心内存不够 | 其中 ~95 GB 是页缓存，可回收；匿名只 ~9 GB | 见 §11.1；必要时 `echo 1 > /proc/sys/vm/drop_caches`，不影响在跑服务 |
| `/health` 200 但结果是 `status: unavailable` | 启动阶段出错（OOM/权重读失败） | 看 journal 里的 `Error:`/`ONECAT_ERR_*` |
| `Error: 1Cat C ABI error (ONECAT_ERR_OOM): CUDA error 2 ... vram_pool.cpp:88` | 显存不足（如 chunk 8192、util 过高、KV 块太多） | 降 chunk / 降 util / 确认 KV 池 cap 生效 |
| 请求返回 `content` 为空 | 没关思考 | 请求带 `chat_template_kwargs: {"enable_thinking": false}` |
| 输出退化成复读 prompt、MTP 全不接收、tok/s 掉 3 倍、greedy 0/6 | **replicated 张量被 offload 但没广播**（rank>0 的 `.1cw` 省略 replicated 前缀） | 确认 `host_replicated_bytes` 广播在位 |
| 日志文件 0 字节 | 进程 fd1/2 指向 systemd journal socket，不是文件 | `journalctl -u onecat-qwen4-tp3 -n 3000`（见 `docs/TROUBLESHOOTING.md`） |
| bench 出现 300,000+ tok/s | 前缀缓存命中（同一 prompt 已缓存） | 重启服务后重测；每次测量臂前必须重启 |
| 停服后显存不归零（残 ~400-460 MiB） | AC922 一致性显存 | 用 `deploy/qwen4-tp3-restart.sh`（轮询到 0 才 start） |
| `cargo build` 报 `could not find Cargo.toml in .../src` | workspace 根是 `src/crates` | 在 `crates/` 下构建 |
| `/v1/models` 里的 id 是 `model` 而不是 `qwen4` | `--served-name` 没生效（历史 wrapper bug） | 已在 `deploy/qwen4-tp3-run.sh` 修复为 `--served-name qwen4` |

更多细节见 `docs/TROUBLESHOOTING.md`。

---

## 13. 回滚与档位

改 wrapper 的 env 行即可回退（每次改完重启 + 验收）：

| 目标档位 | env 改动 |
|---|---|
| 本版本（推荐） | `ONECAT_OFFLOAD_MOE_LAYERS=vision,embed`、`ONECAT_COMM_LL_W3=1`、`ONECAT_DCP_NONPOW2=1`、chunk 4096 |
| 降档 1（保守 prefill） | chunk 改 1024（其余同） |
| 降档 2（省显存） | 再把 `ONECAT_OFFLOAD_MOE_LAYERS` 改回 `0-2,vision`（`embed_tokens` 回 VRAM） |
| 降档 3（去掉 LL 集合通信） | 再去掉 `ONECAT_COMM_LL_W3` |

> 继续往下退就涉及代码（例如 DCP=1 的 KV 三卡全复制）——上游 `fde0f25` 就是那个状态，不建议自改。

---

## 14. 安全

- **API key（统一值）**：wrapper 用 `ONECAT_API_KEY_FILE` 拼 `--api-key "$(cat …)"`（`deploy/qwen4-tp3-run.sh`
  与 `-tp3b-run.sh` 都预留了这段）。两个实例用**同一个 key**，本机约定把它存在
  `~/.credentials.yaml`（键名建议 `AC922_ONECAT_API_KEY`）；**不要写进仓库、知识库或日志**。
  当前状态（2026-12-20）：
  - `:18001`（实例 B，GPU3-5 + node8）**已启用**，用 systemd drop-in（不动 wrapper、可单行回滚）：
    ```ini
    # /etc/systemd/system/onecat-qwen4-tp3b.service.d/api-key.conf
    [Service]
    Environment=ONECAT_API_KEY_FILE=/home/wade/1catrt/.catkey
    ```
    然后 `systemctl daemon-reload` + 零显存重启（`ONECAT_SUFFIX=b`）。
  - `:18000`（实例 A，GPU0-2 + node0）**未启用**（开它要重启生产实例，按需再开；做法同上，
    drop-in 放 `onecat-qwen4-tp3.service.d/`）。
- 客户端：`/health`、`/ready`、`/metrics` **不需要** key；其余端点带 `Authorization: Bearer <key>`。
  `tools/` 下的脚本都从 `ONECAT_API_KEY_FILE`（默认 `/home/wade/1catrt/.catkey`）读 key 并发送，
  因此**开不开鉴权都能跑**。
- 端点绑定 `0.0.0.0`，如需限制来源请用防火墙只放行本机网段。

---

## 15. 附录

### 15.1 命令速查

```bash
# 构建
cd /home/wade/1catrt/src/crates && cargo build --release -j 32
cd /home/wade/1catrt/src/build/cpp && ninja -j 16

# 重启（零显存协议）与验收
ONECAT_SUDO_PW_FILE=/tmp/.pw bash deploy/qwen4-tp3-restart.sh restart
python3 tools/verify.py
python3 tools/bench.py

# 归因
sudo journalctl -u onecat-qwen4-tp3 -n 3000 | grep "PROF fwd"
python3 tools/prof_parse.py 4096

# 看进程真实参数（改过 wrapper 后必查）
ps -eo args | grep "onecat serve"
```

### 15.2 本仓库文件清单

| 路径 | 说明 |
|---|---|
| `MANUAL.md` | 本说明书 |
| `README.md` | 仓库主页：简介、实测指标、快速开始、仓库结构（本分支） |
| `LICENSE-AC922` | AC922 新增脚本/文档的 MIT 许可（仓库整体继承上游 Apache-2.0） |
| `README-UPSTREAM.md` / `README.zh-CN.md` | 上游 1CatRT 的原版 README（英文 / 中文，仅加分支提示） |
| `deploy/qwen4-tp3-run.sh` | 生产 wrapper（已修掉续行符 bug 并显式化参数） |
| `deploy/onecat-qwen4-tp3.service` | systemd unit |
| `deploy/qwen4-tp3-restart.sh` | 零显存重启协议脚本（`ONECAT_SUFFIX=b` 即管理第二个实例） |
| `deploy/qwen4-tp3b-run.sh` / `deploy/onecat-qwen4-tp3b.service` | 第二个实例（GPU3-5 + node8，:18001），见 §16 |
| `deploy/warm-pack.sh` | 顺序预热 pack 到页缓存（冷启动前用） |
| `deploy/dual-check.sh` | 双实例一屏体检（两实例 health / 6 卡显存 / 两个 NUMA 节点 / systemd） |
| `deploy/env-presets.md` | 档位/回滚用的 env 组合表 |
| `tools/bench.py` | 吞吐测量（single / agg4 / prefill） |
| `tools/verify.py` | 三步验收（health + 真实请求） |
| `tools/greedy_ref.py` | greedy 参考输出采集/比对 |
| `tools/prof_req.py` | 单发长 prefill（配 `ONECAT_PREFILL_PROFILE=1`） |
| `tools/prof_parse.py` | 按 rank 汇总 `PROF fwd` 子相表 |
| `tools/ab_compare.py` / `tools/ab_concurrent.py` | 双实例性能对比 / 并发干扰测试 |
| `docs/TROUBLESHOOTING.md` | 故障排查与踩坑详解 |
| `docs/MEASUREMENTS.md` | 全部实测数据与方差 |
| `docs/greedy_reference.json` | greedy 参考集（6 条 prompt 的 sha） |

---

## 16. 双实例方案：跑满 AC922 六卡

**一句话**：AC922 的物理形状就是「2 × (GPU 三角 + 自己的 POWER9 socket + 自己的 DRAM)」，
所以用满这台机器的正确姿势是**起两组完全相同的 TP3 实例**：一组 GPU0-2 + node0（:18000），
一组 GPU3-5 + node8（:18001）。实测两组性能一致（差 ±2% 内）、并发互不拖慢
⇒ **容量与吞吐同时翻倍**：6 张 V100、2 个 512k 端点、2×34,815 块 KV、聚合 8 条并发。

> **为什么不是 TP6？** 模型 `num_key_value_heads = 2`，TP 必须整除 KV head 数，TP3 已是上限；
> 而且 `nvidia-smi topo -m` 显示 GPU0-2 与 GPU3-5 之间是 **SYS（跨 socket，无 NVLink）**，
> 跨组做张量并行本身也不成立。所以"用满六卡"只能靠两组三卡实例。

### 16.1 硬件映射

```
                        AC922 8335-GTW
   ┌──────────────────────────────┬──────────────────────────────┐
   │  socket A：CPU 0-87          │  socket B：CPU 88-175        │
   │  DRAM node0  130,682 MB      │  DRAM node8   48,899 MB      │
   │  GPU0  15,641 MiB  ←┐        │  GPU3  15,641 MiB  ←┐        │
   │  GPU1  14,199 MiB   │NV2 三角│  GPU4  14,199 MiB   │NV2 三角│
   │  GPU2  14,131 MiB  ←┘        │  GPU5  14,134 MiB  ←┘        │
   │        ↓ 实例 A   :18000     │        ↓ 实例 B   :18001     │
   └──────────────────────────────┴──────────────────────────────┘
        两组之间只有 SYS（跨 socket）——这正是不做 TP6 的原因
```

| | 实例 A | 实例 B |
|---|---|---|
| GPU | 0,1,2（NVLink2 三角） | 3,4,5（NVLink2 三角） |
| CPU / NUMA 绑定 | `numactl --cpunodebind=0 --membind=0` | `numactl --cpunodebind=8 --membind=8` |
| host DRAM 节点 | node0 130,682 MB | node8 **48,899 MB** |
| 端口 / served-name | 18000 / `qwen4` | 18001 / `qwen4b` |
| unit / wrapper / 日志 | `onecat-qwen4-tp3` / `qwen4-tp3-run.sh` / `qwen4-tp3.log` | `onecat-qwen4-tp3b` / `qwen4-tp3b-run.sh` / `qwen4-tp3b.log` |
| 引擎参数 | TP3/DCP=3、int8 KV、512k、chunk 4096、MTP 5、util 0.90、concurrency 4 | **完全相同** |

### 16.2 前置检查（五条，缺一不可）

```bash
nvidia-smi topo -m      # 期望：GPU3/4/5 互相 NV2、对 GPU0-2 是 SYS
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # GPU3-5 必须 0 MiB（零显存协议，§7.1）
numactl --hardware | grep -E "^node (0|8)"     # node8：cpus 88-175、size 48,899 MB
ss -ltn | grep -E ':1800[0-9]'                 # 18001 必须空闲
sudo firewall-cmd --zone=public --list-rich-rules | grep 18001   # 必须能打印出 3 条（见 §16.3 放行端口）
```

### 16.3 安装（只做一次）

```bash
install -m 0755 deploy/qwen4-tp3b-run.sh         /usr/local/bin/qwen4-tp3b-run.sh
install -m 0644 deploy/onecat-qwen4-tp3b.service /etc/systemd/system/
install -m 0755 deploy/warm-pack.sh              /usr/local/bin/warm-pack.sh
install -m 0755 deploy/qwen4-tp3-restart.sh      /usr/local/bin/qwen4-tp3-restart.sh
install -m 0755 deploy/dual-check.sh             /usr/local/bin/dual-check.sh
systemctl daemon-reload
```

`qwen4-tp3b-run.sh` 与 A 的 wrapper 只差 4 处：`CUDA_VISIBLE_DEVICES=3,4,5`、
`numactl --cpunodebind=8 --membind=8`、`--port 18001`、日志文件名。
（`CUDA_VISIBLE_DEVICES` 会把 3,4,5 重编号成 0,1,2 ⇒ CLI 里仍然写 `--devices 0,1,2`。）

**放行端口**（不做这步只有 ac922 自己能连；`:18000` 的 rich rule 早先已配好，`:18001` 必须补）：

```bash
for src in 10.77.0.0/24 192.168.10.0/22 192.168.99.0/24; do
  sudo firewall-cmd --zone=public --permanent \
    --add-rich-rule="rule family=\"ipv4\" source address=\"$src\" port port=\"18001\" protocol=\"tcp\" accept"
done
sudo firewall-cmd --reload
sudo firewall-cmd --zone=public --list-rich-rules | grep 18001   # 期望 3 条
```

> `192.168.10.0/22` 覆盖本机所在的 `192.168.10.x` 网段；按你的机器改。
> 2026-12-20 实测：补之前从局域网访问 `:18001` 直接连不上（`curl` 返回 000），补之后 `/health` 200。

**可选：给 B 单独开 API key**（本机已这么做，A 不开——改 A 要重启生产实例）：

```bash
printf '[Service]\nEnvironment=ONECAT_API_KEY_FILE=/home/wade/1catrt/.catkey\n' \
  | sudo install -m 0644 /dev/stdin /etc/systemd/system/onecat-qwen4-tp3b.service.d/api-key.conf
sudo systemctl daemon-reload
ONECAT_SUFFIX=b ONECAT_SUDO_PW_FILE=/tmp/.pw bash /usr/local/bin/qwen4-tp3-restart.sh restart
```

开启后 B 的 `/v1/*` 需要 `Authorization: Bearer <key>`（`/health` `/ready` `/metrics` 不用）。
详见 §14。

**开机自启策略**：只 `enable` A（现状），**B 保持 disabled 手动起**。
理由：两块盘是 5400rpm 机械盘，两个实例同时冷启动会并发抢 I/O（见 §7.2）。
如果确实要 B 也自启，给它的 unit 加上预热并把超时放宽：

```ini
ExecStartPre=/usr/local/bin/warm-pack.sh
TimeoutStartSec=900
```

### 16.4 启动顺序（必须按这个来）

```bash
bash deploy/warm-pack.sh                   # ① 顺序预热 26.5 GB 进页缓存，实测 ~5 分钟（84-89 MB/s）
systemctl start onecat-qwen4-tp3b          # ② 热缓存下 11 s 就 /ready=200（实测）
ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh check
bash deploy/dual-check.sh                  # ③ 两个实例一起体检
```

- **A 在跑的时候不需要重启 A**：两个实例读的是同一份只读页缓存，B 启动对 A 无感（实测 A 吞吐不变）。
- 不要跳过 ①：冷读 26.5 GB 的下限就是 ~300 s（机械盘顺序 84-89 MB/s），会撞 `TimeoutStartSec`（§7.2）。

### 16.5 验收清单（两个实例都要过）

```bash
for p in 18000 18001; do
  curl -s -m 5 http://127.0.0.1:$p/health | \
    python3 -c "import json,sys; d=json.load(sys.stdin); print('$p', d['status'], d['kv_blocks_free'], '/', d['kv_blocks_total'])"
done
python3 tools/verify.py                                                             # A
ONECAT_BASE_URL=http://127.0.0.1:18001 ONECAT_MODEL=qwen4b python3 tools/verify.py  # B
```

| 检查项 | A | B |
|---|---|---|
| `/health` | `status ok`、`kv_free 34815/34815` | 同 |
| 真实请求（必须 `enable_thinking=false`） | 有内容 | 有内容 |
| `/v1/models` id | `qwen4` | `qwen4b` |
| greedy vs `docs/greedy_reference.json` | 4/6（prose/zh） | 4/6（**同样的 prose/zh**） |
| 显存 | 15,641 / 14,199 / 14,131 MiB | 15,641 / 14,199 / 14,134 MiB |

### 16.6 日常运维（两个实例都走零显存协议）

`deploy/qwen4-tp3-restart.sh` 已按 `ONECAT_SUFFIX` 参数化：

```bash
bash deploy/qwen4-tp3-restart.sh restart                  # 实例 A（默认）
ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh restart  # 实例 B（GPU3-5 / :18001）
ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh stop
ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh check
```

- 重启一个不影响另一个（GPU 集与 NUMA 节点完全分开）。
- **不要并行重启两个**：两个进程会同时重读 pack、抢 CPU/页缓存，串行更稳。
- 双实例体检：`bash deploy/dual-check.sh`（打印两实例 health/KV、6 卡显存、两个 NUMA 节点内存）。

### 16.7 客户端接入与负载分配

两个端点都是 OpenAI 兼容 `/v1`，彼此独立（不共享前缀缓存与会话）：

| 用途 | Base URL | model |
|---|---|---|
| 主力 | `http://<AC922_IP>:18000/v1` | `qwen4` |
| 扩容 / 备用 | `http://<AC922_IP>:18001/v1` | `qwen4b` |

> `<AC922_IP>` 换成你自己那台 AC922 的局域网地址（本文档里的示例机是 `192.168.10.50`）。

> 服务端不校验 model 名字（任意字符串都接受），所以老客户端不改也能切到 B。

分配策略（选一个）：
1. **轮询**：请求交替发 18000/18001 ⇒ 总吞吐 ≈ 2×（实测并发时各实例掉 <1%）。
2. **主备**：A 为主，`/health` 非 `ok` 时切 B（两实例配置一致，切换无质量差异）。
3. **按会话粘住**：同一会话固定打一个实例，避免各自独立的前缀缓存被打散。
4. 并发上限：每实例 `--max-concurrency 4`，合计 **8**；512k 满上下文时每实例只放 1 条
   （`kv_full_ctx_slots=1`）——长上下文场景要把这一点算进容量规划。

### 16.8 性能与容量（实测）

```bash
python3 tools/ab_compare.py      # 顺序测 A、B：single / agg4 / prefill（新随机种子 prompt）
python3 tools/ab_concurrent.py   # A、B 同时压：检验互相拖慢
```

| 指标 | A（GPU0-2 + node0） | B（GPU3-5 + node8） | B/A |
|---|---|---|---|
| 单流 decode | 518 tok/s（505/518/518） | **520**（521/520/520） | +0.4% |
| 聚合 4 流 | 1,065 tok/s | **1,083** | +1.7% |
| prefill 48k | 10,584 tok/s（10,559–10,586） | **10,708**（10,660–10,721） | +1.2% |
| KV 池 | 34,815 块 | 34,815 块 | — |

**并发压测**（A、B 同时各发一条 48k prefill / 各一条单流 decode）：

| 场景 | A | B |
|---|---|---|
| 并发 prefill | 10,503 tok/s（单测 10,584，**−0.8%**） | 10,703 tok/s（单测 10,708，**−0.05%**） |
| 并发单流 decode | 518 tok/s | 521 tok/s |

**结论**
1. **socket B 不比 socket A 慢**（+1-2%，在 ±1%/±4%/±5% 噪声内）：40 层 MoE 全常驻 VRAM，
   host 每 token 只读 `embed_tokens` 一行，48.9 GB vs 130.7 GB 的 DRAM 通道差打不出来。
2. **两组能同时跑满**：并发掉幅 <1%，CPU/DRAM/GPU 真隔离（A=CPU 0-87+node0，B=CPU 88-175+node8），
   唯一共享的是只读页缓存。
3. ⇒ 整机稳态容量 = **2 × (512k 上下文 + 34,815 块 KV + 40/40 层常驻 + 4 并发)**，
   即 6 张 V100 / 2 个端点 / 8 并发 / 1.11 M token KV。

### 16.9 资源边界（跑满六卡时）

| 项 | A | B | 说明 |
|---|---|---|---|
| VRAM | 15,641 / 14,199 / 14,131 MiB | 15,641 / 14,199 / 14,134 MiB | GPU0 / GPU3 余量各 ~360 MB，仍是限制方 |
| DRAM 节点 | node0 130,682 MB（用 ~15 GB + 页缓存 26.5 GB） | node8 **48,899 MB（用 ~15 GB + 共享 PLE 页）** | node8 余量 ~21 GB，**别再往上叠常驻内存** |
| 页缓存 | `.1cw` 与 PLE 是同一批文件 ⇒ 两实例**共享**一份，不翻倍 | | |
| CPU | 88 线程 | 88 线程 | 无争用 |
| 端口 / 自启 | 18000 / enabled | 18001 / disabled | 重启后只有 A 自动回来 |
| 磁盘 | 冷启动都吃 `/disk2`、`/disk1` 的机械盘 I/O | 同上 | 预热后启动 11 s；冷启动 ≥5 分钟 |

### 16.10 故障与回滚

| 症状 | 处置 |
|---|---|
| B 启动即退、`/ready` 一直 000 | 看 `systemctl status onecat-qwen4-tp3b` + journal：常见是**日志属主是 root**（§12）或 **node8 内存不足** |
| B 的 `/ready` 迟迟不来（>600 s） | 页缓存是冷的：停掉后 `bash deploy/warm-pack.sh` 再起（§16.4） |
| node8 内存告急 | `numastat -vm` 看 node8；页缓存会被内核自动回收，但别在 node8 上再放别的常驻内存 |
| 某个实例 `/health` 是 `unavailable` | 只重启该实例（`ONECAT_SUFFIX=b bash deploy/qwen4-tp3-restart.sh restart`），另一个不用动 |
| 显存残留 | 一律走零显存协议脚本，别直接 `systemctl restart`（§7.1） |
| **回滚到"只用 GPU0-2"** | `systemctl stop onecat-qwen4-tp3b && systemctl disable onecat-qwen4-tp3b`——A 完全不受影响 |
| 想整体回到单实例配置 | 停 B 即可；§1-§15 的所有数字都是在**只有 A** 的状态下测的，仍然有效 |
