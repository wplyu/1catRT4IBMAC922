# 档位与回滚（env 组合表）

改 `/usr/local/bin/qwen4-tp3-run.sh` 里的 env 行即可切档；**每次改完都要**
`deploy/qwen4-tp3-restart.sh restart` → `tools/verify.py` → `tools/bench.py`。

| 档位 | 关键 env | CLI | 预期（single / agg4 / prefill48k） | 备注 |
|---|---|---|---|---|
| **本版本（推荐 / 当前生产）** | `ONECAT_OFFLOAD_MOE_LAYERS=vision,embed`<br>`ONECAT_COMM_LL_W3=1`<br>`ONECAT_DCP_NONPOW2=1`<br>`ONECAT_GDN_PREFIX_SLOTS_MAX=6` | `--prefill-chunk 4096`<br>`--max-context 524288`<br>`--max-concurrency 4`<br>`--mtp-steps 5`<br>`--kv-codec int8`<br>`--gpu-memory-util 0.90` | 521 / 1,078 / 10,813 | GPU0 余量 ~360 MB |
| 降档 1（保守 prefill） | 同上 | `--prefill-chunk 1024` | 523 / 1,096 / 7,884 | 只把 chunk 降回去 |
| 降档 2（省显存） | `ONECAT_OFFLOAD_MOE_LAYERS=0-2,vision`（去掉 `embed`） | chunk 1024 | 469 / 1,031 / 7,537 | `embed_tokens` 回到 VRAM |
| 降档 3（去掉 LL 集合通信） | 再去掉 `ONECAT_COMM_LL_W3` | chunk 1024 | 428 / 875 / 7,197 | 慢一点的 all-reduce |

> 再往下就是代码层面的回退（例如 DCP=1 的 KV 三卡全复制）：`git checkout fde0f25` 即上游原样。

## 降档的最短路径

1. 编辑 wrapper 的 4 行 env + `--prefill-chunk`；
2. `ONECAT_SUDO_PW_FILE=/tmp/.pw bash deploy/qwen4-tp3-restart.sh restart`（**必须零显存重启**）；
3. `python3 tools/verify.py`（`status=ok` + 真实请求）；
4. `greedy_ref.py --compare docs/greedy_reference.json` → 4/6；
5. `bench.py` 对照上表。

## 临时开 profiler（测完必须删掉）

```bash
# prefill 相位 + 子相
echo 'export ONECAT_PREFILL_PROFILE=1' >> /usr/local/bin/qwen4-tp3-run.sh   # 或用 sed 加行
bash deploy/qwen4-tp3-restart.sh restart
python3 tools/prof_req.py            # 发一条 48k prefill
python3 tools/prof_parse.py 4096     # 按 rank 汇总
# 测完删除：
sed -i '/ONECAT_PREFILL_PROFILE/d' /usr/local/bin/qwen4-tp3-run.sh
```

> ⚠ `ONECAT_PREFILL_PROFILE` 每打点同步流，开着时 prefill 会掉约 35%；**任何基准测试都必须关掉**。
> decode 归因要 `ONECAT_PROFILE_DECODE=1` **且** CLI 加 `--no-cudagraph`。

## 可选：启用 API key

```bash
export ONECAT_API_KEY_FILE=/home/wade/1catrt/.catkey   # 加到 wrapper 的 env 区
```
启用后，除 `/health`、`/ready`、`/metrics` 外都要求 `Authorization: Bearer <key>`；
`tools/` 下所有脚本都从同一文件读 key，开不开鉴权都能跑。客户端若不发 key 会收到 401。
