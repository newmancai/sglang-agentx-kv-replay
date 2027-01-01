# 第一次检查 · 本地 CPU 冷启动 LRU 对账

[运行脚本](../benchmark/cold_lru.py)使用两份合成样例和现有 HTTP 回放客户端。每份样例重新建立预测引擎、回环服务和空缓存。只监听本机临时端口，结束即关闭。整个过程无需 GPU、模型或外部服务。

## 从仓库根目录运行

使用 Python 3.11 或 3.12 的独立环境。第一条安装当前工作树和 HTTP 依赖。运行时使用新目录，已有目录不会被覆盖。

```sh
python -m pip install ".[server]"
python benchmark/cold_lru.py run local/cold-01
python benchmark/cold_lru.py audit local/cold-01
```

也可以分三步运行。前两步仅需安装 CPU 包，第三步才需要 aiohttp。最后的 `audit` 仅读取已有记录，重新生成并逐字节核对 CSV，不启动服务。

```sh
python benchmark/cold_lru.py prepare local/cold-02
python benchmark/cold_lru.py predict local/cold-02
python benchmark/cold_lru.py verify local/cold-02
python benchmark/cold_lru.py audit local/cold-02
```

## 输入和封存

1. `prepare` 在预测进程外调用 `convert` 和 `history`。Weka 只在离线建图时使用原始时间区间，导出相对到达下限、依赖和工具间隔。显式历史将已录制回复放入后继输入，首轮看不到本轮回复。两轮间隔为 2,000,000 ns。
2. `predict` 检查逐轮字段白名单，分别用独立 CLI 进程执行 `simulate`，只传转换后的输入和[公开样例配置](../examples/5090-hybrid.json)。双运行位、FCFS、LRU、1,625,899,008 字节池、种子 32027。停止采样器在入场后抽样，只保留已入场请求。两份预测、输入、配置与来源清单的 SHA-256 写入 `seal.json`。可以另存终端打印的摘要。摘要用于检查改动，本地文件不提供第三方时间认证。
3. `verify` 先检查封存，再按原始样例独立展开输入，与转换结果和 HTTP 收到的 token ID 的小端 uint32 摘要比对。每个回环服务使用独立的固定 4 token 合成停止数，只用于测试 HTTP 协议，不执行生成。下一轮仍用录制历史，不把这 4 个 token 拼回提示词。
4. 预测和回放分别用自身的发送、完成事件推进。对账按请求键配对，独立复算每一侧最早允许的发送时间。校验完整性、时间顺序和前缀范围。输入错误、提前发送或封存失配会终止流程。命中、停止长度与入场顺序差异保留在表内。若运行中断，保留失败目录并换新目录复跑。

## 看逐轮表

`loopback/weka.csv` 与 `loopback/recorded.csv` 按回环入场顺序排列。原始记录为同目录的 `*.ref.json`，预测为上一级的 `*.pred.json`。每次运行的汇总写入 `loopback/summary.json`。

| 列 | 含义 |
|---|---|
| `root, edges, floor_ns, gap_ns` | 根与前驱、到达下限和工具间隔。Weka 的录制下限已含空闲时间，显式历史依赖边直接附加工具间隔 |
| `inputs, input_sha256, wire_sha256` | 输入长度、还原 ID 和服务收到的 ID 摘要 |
| `pred_*, ref_*` | 各侧从自己的零点计时。gate 为最早放行，sent 为客户端发起，admit 为模拟入场或本机回环处理入口，end 为模拟结束或客户端收到响应，单位 ns。order 从 1 开始 |
| `out, full, cached` | 停止数、连续前缀和可恢复命中。回环只保留已完成输入末尾的 64-token 对齐检查点，忽略生成 KV，以 LRU 管理记录。delta_cached 为预测减回环 |
| `abs_pp, request_abs_pp` | 汇总分别计算命中总数差的绝对值、逐轮差的绝对值之和，均除以总输入再乘 100 |

## 复验基线与局限

| 样例 | 轮数 | 输入 token | 预测与回环命中 token | 两侧命中率 |
|---|---:|---:|---:|---:|
| [匿名 Weka](../examples/weka.jsonl) | 5 | 640 | 192 | 30.0000% |
| [显式历史](../examples/recorded.json) | 2 | 132 | 64 | 48.4848% |

Weka 的子任务 `0/g0_0` 连续前缀为 64，可恢复命中为 0。首轮 128 个 token 的末端检查点无法恢复中间的分叉。显式历史第二轮为 64 个旧输入、2 个录制回复和 2 个新输入，共 68 个 token。

两组逐轮命中差均为零，入场顺序仍可不同。两个根同时放行，HTTP 到达次序受本机调度影响。预测中 `1/m0` 抽到 768 个输出 token，其后继 `1/m1` 晚于 `0/m1`，短回环中这一对顺序相反。复验比较输入、依赖、预测摘要和命中，墙钟时间可变。

这里复用了 `replay` 命令的 `server_replay` 客户端。回环服务没有 SGLang 调度、真实计算、自然 EOS 或容量压力。共享路径按独立记录计费，两例均无淘汰。来源标记为 `cpu_loopback`，正式 `score` 拒绝该来源。第一次真机检查仍需用匹配配置的独立冷实例复跑，服务内部入场要另采事件，不能用回环处理时间代替。
