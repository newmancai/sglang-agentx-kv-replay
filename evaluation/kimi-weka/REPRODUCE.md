# 从公开 Weka 到真机逐轮表

复验历史结果只需要 Python 3.11 或 3.12。在仓库根目录运行第一条命令可重算并逐字节核对三张 CSV。第二条在完成预测核验时停止，不读取真机记录。

```sh
python -I -B evaluation/kimi-weka/verify.py
python -I -B evaluation/kimi-weka/verify.py --predict-only
```

## 原始数据与选样

[固定版本的 traces.jsonl](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl) 的 SHA-256 为 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`。如有这份原始文件，以下命令会重新转换所有树，逐请求校验原始树 ID、块序列、输入长度和输出计数，最后验证两份文件与仓库内的解压内容完全一致。无需下载即可走下一步。

```sh
python -B evaluation/kimi-weka/prepare.py local/weka-full --raw traces.jsonl
```

[匿名轨迹](inputs/agentx-weka-v7.json.gz)有 393 棵树、9,602 条会话链和 68,266 轮，共 6,891,228,864 个输入 token。[长度表](inputs/recorded.lengths.json.gz)按请求键记录 58,728,807 个输出 token，包括 28 条原始记录为零的输出。本次 121 轮选样均为正数。匿名块 ID 只在各自的树内有效，每块确定性地展开为 64 个 token。后继轮按记录的块重建，模型这次实际生成的 token 内容不拼回去。原始文本无法恢复。

| 组 | 零起始行号与请求 | 使用的时钟 |
| --- | --- | --- |
| complete | 38、306、142 三棵完整树，共 52 轮 | 各树根同时起步，保留树内相对到达下限与依赖 |
| W3MP | 198、156、352 按到达下限与请求键排序的前 16 轮 | 保留树内时钟和全部前驱 |
| W4MP | 117、341、364 同样截取前 17 轮 | 保留树内时钟和全部前驱 |
| serial | 从 237/m7、74/m8、194/m9 各取连续 4 轮 | 串行，上轮完成 10 ms 后释放下一轮 |
| near | 与 serial 的输入和输出长度相同 | 三个树根依次错开 30 ms，各树内完成后等 10 ms |
| over | 从 198/m9、156/m37、352/m16 各取连续 4 轮 | 同 near |

Weka 的跨树时钟不可恢复。前三组保留的是树内原始相对时序。后面三组从会话中段重新起步，专门改变竞争。相同请求键可跨组重复，联合主键是组名与请求键。

## 生成输入与预测

以下命令仍在仓库根目录运行，每次使用新的输出目录。第一步解压全量文件并按上表选样。第二步只读取构造好的提示、逐请求预算、固定的设备时间表和仿真器代码。

```sh
python -B evaluation/kimi-weka/prepare.py local/weka-plan
python -B evaluation/kimi-weka/predict.py local/weka-plan local/weka-forecast
```

预测中的 `request_budgets` 来自 Weka 原始 `out`。服务端用同一个值设定 `max_new_tokens` 并忽略 EOS。该设置同时影响停止事件和调度可见的预算。自然停止任务不应传入这张表。预测不读取本次服务的生成、入场、命中或时长。CPU 和客户端在各自的时间线上独立推进。工具等待已包含在到达下限中，有限依赖规则见[格式说明](../../FORMAT.md)。

[时间表](profile.json)沿用此前独立合成输入的测量。预填充以 4,096 token 为块，单请求 decode 用五个上下文长度的步时，双请求近似为对应平均上下文单请求步时的 1.10 倍。没有用本轮命中或时延重新拟合。[预测摘要](expected/seal.json)固定输入、预测文件、时间表和关键源文件，用于检查一致性，不提供外部时间戳认证。

## 可选的独占真机复跑

本次使用两台各 8 张 H200，TP16、EP16，共享一个分布式实例。SGLang 1.0.1，本地镜像 ID 为 `sha256:a456f7387b48a99baaaab9f543df2c5872de6b5e96945bfc9e3940b89841bde2`。镜像、网络参数和 Kimi-K3.1-Pro 权重需另行准备。以下给出同配置启动参数，在两台节点分别设置模型路径、通信地址、节点编号 0 或 1，使用可信模型与隔离网络。保留 rank 0 的服务日志。

```sh
python3 -m sglang.launch_server \
  --model-path "$MODEL" --served-model-name kimi-k31-pro --trust-remote-code \
  --nnodes 2 --node-rank "$RANK" --dist-init-addr "$DIST_ADDR" --dist-timeout 1500 \
  --tp-size 16 --ep-size 16 --moe-runner-backend marlin --mem-fraction-static 0.91 \
  --context-length 196608 --max-total-tokens 262144 --max-running-requests 2 \
  --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 2 \
  --max-mamba-cache-size 24 --mamba-ssm-dtype float32 --hybrid-cache-checkpoints-level 2 \
  --page-size 64 --radix-eviction-policy lru --schedule-policy fcfs \
  --kv-cache-dtype fp8_e4m3 --enable-metrics --watchdog-timeout 1200 \
  --host 127.0.0.1 --port 32972 >"server-$RANK.log" 2>&1
```

[回放客户端](serve_check.py)会清空实例缓存。仅对专用、空闲的本机服务执行。以下命令从 rank 0 所在机器的仓库根目录运行。两台设备的时钟无须与 CPU 仿真器同步。每组开始前刷新缓存，模型保持预热。

```sh
python3 -B -u evaluation/kimi-weka/serve_check.py \
  --port 32972 --model kimi-k31-pro --dedicated --warm \
  --inputs local/weka-plan --seal local/weka-forecast/seal.json \
  --dest local/weka-replay --log server-0.log \
  --panels W3MP W4MP complete near serial over
python3 -I -B evaluation/kimi-weka/verify.py \
  --measurements local/weka-replay --out local/weka-results
```

服务端的 `/server_info` 必须与 [CONFIG](serve_check.py) 中检查的各项一致。KV 池容量为 262,144 token，独立 KDA 池为 24 个状态槽，启用 overlap，关闭 HiCache、HiSparse、Unified Memory、PD 分离和投机解码。预测按已知池上限执行，KV 以 token 为单位，状态单独计槽。此配置不能用于推导实际显存字节数或共池行为。

因连续组批与真实运行时抖动，重新推理可能得到不同的事件顺序和命中数。复核历史结果时使用已发布的测量记录。重新测量时把新结果写入另一目录。
