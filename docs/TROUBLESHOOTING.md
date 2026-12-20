# 故障排查与踩坑详解

> 按"症状 → 原因 → 对策"组织。带 ⚠ 的是**曾经真实把结论带偏**的坑。

## A. 服务起不来 / 起来了但不可用

| 症状 | 原因 | 对策 |
|---|---|---|
| `ready=NO`，日志出现 `CUDA Graph capture failed` / `MTP round failed` / `illegal` | CUDA Graph 捕获偶发失败（本机有 flakiness）或显存被残留占用 | 直接重跑一次重启；判定改动成立要 **≥3 次连续干净重启** |
| `/health` 返回 200 但 `status: unavailable` | 引擎启动阶段出错（OOM、权重读失败、配置矛盾）——HTTP 仍 200 | 看 `journalctl -u onecat-qwen4-tp3` 里的 `Error:` / `ONECAT_ERR_*`；**永远不要只看 curl 200** |
| `Error: 1Cat C ABI error (ONECAT_ERR_OOM): CUDA error 2 (cudaErrorMemoryAllocation) at .../vram_pool.cpp:88` | 显存不足：`--prefill-chunk 8192`、`--gpu-memory-util > 0.90`、KV 池过大 | 降 chunk / 降 util / 确认 `ctx_block_cap` 生效（`dcp_div>1` 才会生效） |
| 停服后 `nvidia-smi` 残留 ~400-460 MiB | AC922 POWER9 一致性显存（GPU 显存映射为 host NUMA 250-255）不会立刻归还 | 用 `deploy/qwen4-tp3-restart.sh`（stop → 轮询到 0 → start）；unit 必须 `KillSignal=SIGTERM` |
| `systemd` 起服务报 exit 209 / STDOUT | SELinux enforcing 下 init_t 不能写 `/home/wade/logs` | wrapper 自己把 stdout 重定向到文件（本仓库已这么做） |
| ⚠ 服务启动即退、日志里 `qwen4-tp3-run.sh: line 38: /home/wade/logs/xxx.log: Permission denied`，`status=1` 无限重启 | **日志文件被 root 创建过**（`sudo truncate -s 0 …` 会把属主变成 root），而 unit 是 `User=wade`；exec 的重定向失败 → 进程立刻退出 | `sudo chown wade:wade /home/wade/logs/qwen4-tp3b.log && sudo systemctl reset-failed … && sudo systemctl start …`；restart 脚本已加 `touch + chown` 兜底 |
| ⚠ `ONECAT_SUFFIX=b` 的 restart **stop 之后直接中止**（不再 start），日志反复打印 `vram_used=[0 0 1]` 最后 `ERROR: VRAM did not settle` | 两个 bug 叠加：① 判据用 `pgrep -fc "onecat serve"`，那是**全局**计数 ⇒ 同机另一个实例在跑时永远等不到 `procs==0`；② `vram_used` 的输出带尾随空格 ⇒ `tr ' ' '\n' | sort -n | tail -1` 会取到**空字段**，`[ "" -le 500 ]` 报"整数表达式错误"、判据恒假 | restart 脚本已改成按 `--port` 只数本实例（`procs_of_this_instance`），并用 `awk '$1 ~ /^[0-9]+$/'` 过滤空字段；改完用 `ONECAT_SUFFIX=b … restart` 实测通过 |
| 实例 B 停了、A 还在跑，重启 B 时"看起来要等很久" | 零显存协议会轮询 GPU3-5 的占用（B 自己的卡），与 A 无关 | 确认 `vram_used=[…]` 打印的是 **GPU3-5**（B）而不是 GPU0-2；`nvidia-smi` 看卡号 |

## B. 输出质量 / 数值事故

| 症状 | 原因 | 对策 |
|---|---|---|
| ⚠ **greedy 0/6（或 1/6）、single tok/s 掉 ~34%、输出退化成复读 prompt、MTP 提案全不接收** | **被 offload 的 replicated 张量没广播**：`rank > 0` 的 `.1cw` 省略了 replicated 前缀（`ONECW_FLAG_REPLICATED_OMITTED`），这些张量只在 rank0 的文件里 ⇒ 其他 rank 从 host arena 读到未初始化内存。**看起来极像"host 读太慢"** | 确认 `OffloadPlan.host_replicated_bytes` 广播在位（VRAM replicated 前缀广播之后**再**广播 host arena 的前缀）。另注意 `OffloadPlan` 有**两个**初始化点（无 offload 的早退路径 + 正常路径） |
| 请求 `content` 为空（只有 reasoning） | 没关思考 | 请求必须带 `chat_template_kwargs: {"enable_thinking": false}` |
| `/v1/models` 里的 id 是 `model` 而不是 `qwen4` | `--served-name` 没生效（历史 wrapper 续行符 bug） | 用本仓库 `deploy/qwen4-tp3-run.sh`（已显式化 `--served-name qwen4`） |
| ⚠ 改了 wrapper 参数却"看不出变化" | wrapper 用了 `exec`，某行漏了续行符 ⇒ 后面的参数从未生效 | `ps -eo args | grep "onecat serve"` 核对真实命令行 |

## C. 测量被污染

| 症状 | 原因 | 对策 |
|---|---|---|
| ⚠ bench 出现 **300,000+ tok/s** | 前缀缓存命中（同一 prompt 已缓存），prefill 被跳过 | 每个测量臂**之前重启**服务；`tools/bench.py` 每项取两次里较冷的一次 |
| 刚启动第一次请求很慢 | warmup / 首次模块加载 | 测前轮询 `/health` 到 `running_reqs==0` 再 +6 s settle（脚本已内置） |
| 开了 profiler 测出来的数偏低（prefill ~7 千而不是 ~1 万） | `ONECAT_PREFILL_PROFILE=1` 每个 mark 会同步流 | **测速时关闭 profiler**；profiler 只用于归因 |
| ⚠ 从 profiler 看出"某 rank all-reduce 特别慢" | 共享累加器把"等最慢 rank 的锁步等待"记进了别的 rank 的 all-reduce 时间 | 累加器/时间戳必须 per-rank（thread-local）；r1/r2 的 `hc_ar` 比 r0 长 13 ms 是在等 r0（不均 TP3 分片） |

## D. 归因工具问题

| 症状 | 原因 | 对策 |
|---|---|---|
| 找不到 `PROF` 日志 | profiler 没开，或日志查错地方 | 开 `ONECAT_PREFILL_PROFILE=1` 并重启；日志在 **journal**（`journalctl -u onecat-qwen4-tp3`） |
| decode 没有 profiler 输出 | `Prof::start` 原本把 `num_tokens < 32` 挡掉 | `ONECAT_PROFILE_DECODE=1` **且** `--no-cudagraph`（eager 才能同步） |
| `PROF` 的 `cnt` 与层数对不上 | `cnt` 是**三 rank 之和** | `cnt / 3` = 每 rank 每 forward 的调用次数（例：`moe_experts=…/120` ⇒ 40 层） |
| 想看大消息 all-reduce 走哪条路 | — | 日志里 `[AR-PATH] first all_reduce bytes=… W=3 path=LL-1RTT|ONESHOT|RS+AG`；阈值 `kOneShotMaxElems=131072`、`kLlArMaxBytes=2 MiB` |

## E. 构建与脚本环境

| 症状 | 原因 | 对策 |
|---|---|---|
| `could not find Cargo.toml in /home/wade/1catrt/src` | workspace 根是 `src/crates` | 在 `crates/` 下构建 |
| 只改 Rust 却跑了 ninja | 只有 `csrc/` 改动才需要重编 SM70 库 | 视改动范围选构建 |
| `ssh` 传 heredoc 报错 / `EOF` 被搅坏 | 通过 ssh 的 heredoc 会被改写 | 本地写文件再 `ssh … "tr -d '\r' > /tmp/x.sh"`，长任务用 `setsid nohup … < /dev/null &` |
| PowerShell 写的 `.py` 报 `SyntaxError` | `Out-File -Encoding utf8` 会加 BOM/编码不对 | 用编辑器直接写 UTF-8；运行时 `$env:PYTHONUTF8='1'` |
| 直接 `import bench` 会重新跑一遍 | 模块顶层有代码 | 别 import；复制 helper |

## F. 正确性门（怎么判断"这次改动没把模型搞坏"）

1. `python3 tools/verify.py` → `health status=ok` **且** `content` 非空；
2. `python3 tools/greedy_ref.py /tmp/g.json --compare docs/greedy_reference.json`
   → 期望 **4/6**，差异固定 `prose` / `zh`；**这条是最灵敏的数值门**（曾靠它抓到过真实事故）；
3. 3 次重启都能 `ready=YES`；
4. `kv_blocks_free = 34,815`、`nvidia-smi` 显存在预期范围。

## G. 端口与并发

| 症状 | 原因 | 对策 |
|---|---|---|
| 请求返回 HTTP 429 | `--max-concurrency` 超限 | 本配置是 4；客户端排队或降低并发 |
| HTTP 504 | `--request-timeout` 默认 600 s（见 `--help`） | 长 prefill 时注意 |
| LAN 侧访问不了 | 端点默认绑 `0.0.0.0:18000`，但如果防火墙拦了 | 检查 `ss -ltnp | grep 18000` 与防火墙策略 |
| ⚠ 别的机器/本机访问不到某个端口（`curl` 返回 **000**），但 ac922 自己 `curl 127.0.0.1:<port>` 正常 | 服务确实 `LISTEN 0.0.0.0`，**但 firewalld 没放行这个端口**（`:18000` 的 rich rule 早先配了，`:18001` 当初漏配 ⇒ 只有 ac922 自己能连） | `sudo firewall-cmd --zone=public --list-rich-rules | grep <port>`；缺就按 `MANUAL.md` §16.3 补三条 rich rule（每个源网段一条）+ `sudo firewall-cmd --reload` |
| 端点返回 **401**，但服务是好的 | 该实例**已启用 API key**（wrapper 通过 `ONECAT_API_KEY_FILE` 拼 `--api-key`） | `/health` `/ready` `/metrics` 不需要 key；其余端点带 `Authorization: Bearer <key>`；`tools/` 下脚本会自动从同一文件读 key。确认哪个实例开了：`systemctl show onecat-qwen4-tp3.service -p Environment` |

## H. 主机内存（node0）与页缓存

| 症状 | 原因 | 对策 |
|---|---|---|
| `numastat` 显示 node0 已用 115 GB / 130 GB，以为内存不够 | 其中 **~95 GB 是文件页缓存**（读 26.5 GB `.1cw` + 20.5 GB PLE 留下的），匿名只 ~9 GB | 页缓存是可回收内存，不是占用；需要时 `sudo sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'` |
| 清页缓存会不会把在跑的服务搞坏 | 不会：服务运行时不读 pack；PLE 的 6.4 GB 是**映射页**，`drop_caches` 跳过映射页与脏页 | 实测 node0 115.3 GB → 21.1 GB（5.42 s，释放 94.3 GB），进程 RSS / health / greedy / bench 全部不变（详见 `MEASUREMENTS.md` §6） |
| ⚠ 清完缓存后重启，启动卡住 / 超时 | pack 与 PLE 都在**机械盘**（`/disk2` 87.5 MB/s、`/disk1` 52.0 MB/s），冷读 26.5 GB ≈ 300 s，超过旧的 `TimeoutStartSec=300` | 已把 `TimeoutStartSec` 提到 **600**，restart 脚本轮询 `/ready` 也放宽到 600 s（`ONECAT_READY_POLLS`）；急着重启就先跑 `deploy/warm-pack.sh` 预热 |
| ⚠ 冷启动慢 / 超时（`TimeoutStartSec` 撞墙） | pack 在 5400rpm 机械盘：顺序读实测 **84–89 MB/s** ⇒ 26.5 GB 至少 300 s（引擎并行读取速率未实测，可能更慢） | 启动前先 `bash deploy/warm-pack.sh`（顺序拖一遍 26.5 GB，约 5 分钟），再启动——**预热后实测 `/ready=200` 只需 11 s** |
| 清缓存后 prefill 掉约 10%（10.8k → 9.6k），decode 基本不掉 | 新 prompt 要换入 PLE n-gram 表（20.5 GB，`/disk1` 机械盘 52 MB/s）的页；decode 每 token 只碰很少页。换页时 PLE 映射常驻 6.4 → 18.5 GB，新增页多落 node8 | 接受一次代价；在意 prefill 就别在生产时段清缓存。实测冷/热对照见 `MEASUREMENTS.md` §6.2.1 |
| 服务在 node0 上到底占多少 | **~14.7 GB**（host 权重 arena 3×1.91 GB + PLE mmap 6.4 GB + CUDA host-mapped 5.5 GB，有重叠） | 见 `MEASUREMENTS.md` §6 |
| ⚠ 用 `bench.py` 没重启就测，出现 300,000+ tok/s | 前缀缓存命中（同 prompt 的 KV 还在） | 换随机种子或重启后再测；这是测量污染，不是性能暴涨 |
