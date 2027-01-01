# 3.2 轨迹、闭环与上游接口

## 输入从哪里来

原始来源是 [SemiAnalysisAI AgentX Weka 256k](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k)，协议 Apache-2.0。版本和修改范围见 [NOTICE](NOTICE)。仓库提供[全量匿名转换与独立长度表](evaluation/kimi-weka/inputs)和从原始 JSONL 重建的方法。原始对话内容不可恢复。

开发样本使用 W1、W2 和 HX。正式样本在源码包的 `evaluation/inputs`，W3、W4、W5 各四个面板，每个面板包含三棵完整树。保存原始到达间隔和每轮依赖。W5 同一份请求图重复用于三档容量。评测侧的参考计数在 `evaluation/references`。先生成全部预测再打开参考，切勿把这些参考文件当作特征源。安装 wheel 不会安装参考计数。

## 从原始 Weka 转换

使用 [固定版本 traces.jsonl](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl)。每行一棵完整的树，`block_size=64`、`hash_id_scope=local`，普通请求类型为 `s` 或 `n`。显式 `subagent` 的内部请求与主请求使用同一时间原点，`t` 和 `api_time` 的单位为秒，分组的 `duration_ms` 为毫秒。

```sh
agentx-sim convert traces.jsonl --panel weka-062126-256k -o agentx-weka-v7.json
python benchmark/verify_weka.py agentx-weka-v7.json --check-inputs
agentx-sim convert traces.jsonl --trees 62 269 72 --priorities 1 2 0 --panel W5S1 -o W5S1.json
agentx-sim simulate W5S1.json --policies lru -o W5S1-lru.json
```

- 不给 `--trees` 时逐树转换全文件。给出从 0 开始的行号后，按参数顺序输出完整树。树间没有可用的全局时钟，根时间均归零。全量文件用于分发和选样，直接联跑会让所有根同时起步。建议先用小面板控制并发。
- 优先级是实验输入。默认全为 0，比较 Priority 时用 `--priorities` 逐树指定。不同树的同号块相互隔离。相同树内保留最长已知前缀。压缩存储父节点与执行依赖分开处理。
- 可读 `.jsonl.gz`，可写 `.json.gz`。使用上游加载器时请给解压后的 JSON。源摘要覆盖解压后的完整 JSONL，包括未选择的行，仅供核验。工具拒绝覆盖文件，遇到损坏的选中记录时报告行号并清理本次未完成的输出。
- 分链参考 [AgentX](https://github.com/semianalysisai/agentx-harness/tree/5133f98b0d1ee9bdf383fcc040fa22e01fc5f9d7/src/aiperf/dataset/loader)。同模型且已经结束的最长匹配链优先，发生上下文压缩时再检查旧链尾是否仍有后继。起始请求仅在其块与余下请求全部不相交时作为独立前导调用处理。原始 `out`、回复、命中和 TTFT 不参与分链或预测。
- `tool_gap_ns` 是同链本轮开始减去上轮录制结束的非负间隔，包含工具等待和其他空闲时间，无法单独分离纯工具延迟。离线建图使用录制区间判断重叠，不向预测器导出逐请求 `api_time`。同链等待上轮结束，跨链分别记录派生、父轮结束、已完成的其他链和汇合条件。到达下限含已录制的等待，不能再无条件叠加一遍。

固定版本实测覆盖 393 棵树、9,602 条链、68,266 个请求。校验脚本先对照[既有 AgentX 逐树计数](evaluation/tables/weka-v7.csv)，再按请求键核对 W1–W5 和 HX 共 24 个面板、3,839 轮的还原块序列、会话、时钟及依赖。全量文件的优先级按默认 0 比较。这是轨迹回归，不计入命中率成绩。

[Kimi 固定长度实验](evaluation/kimi-weka/README.md)单独读取录制的 `out`，把它作为 CPU 和 SGLang 双方事先约定的生成长度。自然停止预测路径不读这张长度表，两种实验分开计分。

`--check-inputs` 只在核验阶段展开新转换的匿名块，按历史实验恢复 W3–W5 各面板的优先级，并与已归档的 5090 客户端提交长度和 token 摘要比对。2,157 个请求在不同策略和容量下共 12,844 条提交记录，全部一致。无需启动服务或使用 GPU。

## 导出与记录历史

```sh
agentx-sim export HX2 -o agentic.json
agentx-sim history examples/recorded.json -o example-history.json
agentx-sim simulate example-history.json --seeds 1 -o example-prediction.json
```

顶层是 `metadata` 和 `conversations`。每个会话是按顺序排列的轮次数组。下面的字段供不同路径使用。

| 字段 | 含义 |
| --- | --- |
| `messages`、`prompt_tokens` | 非空消息增量和该轮总输入长度，前者是匿名说明，不能把说明文本重新分词来做逐 token 对账 |
| `id`、`tree`、`root` | 唯一请求键、匿名树标识、树根请求键 |
| `session_id`、`seq`、`priority` | 所属会话、从零开始的轮次、原生优先级 |
| `arrival_ns`、`tool_gap_ns` | 相对到达下限、工具间隔，单位为纳秒 |
| `edges` | 每项依次为前驱键、sent 或 end、滞后纳秒和依赖类型，等待全部事件满足 |
| `parent`、`shared_blocks`、`new_blocks` | 存储时引用的前缀、保留的 64-token 块数、剩余块 ID。存储父节点不一定是执行前驱 |
| `input_ids` | 显式历史模式的完整输入 ID，代替匿名块。按单个 token 比较，仍按服务的跟踪网格发布 GDN 状态 |

同一会话下一轮等待上一轮结束，所有策略独立更新时间。Weka 时间下限已经包含工具等待。子链汇合和显式历史模式的额外等待见 [Calendar](src/sglang_simulator_agentx/clock.py)。显式历史输入使用 `delta_token_ids` 和历史 `assistant_token_ids`。只有进入后继轮时才拼接已记录回复。当前轮没有输出数或未来轮长度特征。这里给定外部请求图和历史提示，不能用来推断从未观察过的未来用户行为。

## 用 SGLang 核对

```sh
python benchmark/upstream.py agentic.json
python benchmark/upstream.py evaluation/inputs/*.json.gz
```

第二条命令在支持通配符展开的 shell 中执行。这两条检查需要单独安装与实验版本兼容的 SGLang。原生 [AgenticTraceDataset](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/datasets/agentic_trace.py) 读取消息和首轮长度。实测加载器摘要为 `709b544a10c509d1401cc0fa2290e22f3a097c5344a38baabf9bbc1baddfa51e`。W3 至 W5 共 101 条链、2,157 次请求，12 个面板的请求数、消息、首轮长度和文件内容摘要均通过检查。详见 [加载结果](evaluation/tables/upstream.csv)。

做缓存对账时，使用本包的 CPU 输入和专用回放器。两端用同一树和块 ID 生成同一组匿名 token，或直接使用相同的显式 ID。原生默认加载器不会替你解释这些依赖和块。参考回放要求独占、空池、相符的模型和缓存配置，限制本机回环地址。下列命令示例只用于已经独立启动的测试实例。长度文件单独保存为请求键到正整数停止数的 JSON 对象。

```sh
agentx-sim replay agentic.json --url http://127.0.0.1:30000 --policy lru --capacity 4041818112 --lengths stops.json -o lru-reference.json
```

`--policy` 和 `--capacity` 声明实例状态，不会修改服务。正式压测由同语义专用驱动完成，受显存和进程守护限制。停止数量只在参考服务按录制轨迹回放时指定，仿真器独立抽样。

## 在 CPU 上切换注意力布局和调度

```sh
agentx-sim simulate examples/burst.json --profile examples/5090-hybrid.json --policies lru --schedule-policy fcfs --seeds 8 -o hybrid-fcfs.json
agentx-sim simulate examples/burst.json --profile examples/5090-hybrid.json --policies lru --schedule-policy lpm --seeds 8 -o hybrid-lpm.json
agentx-sim simulate examples/burst.json --profile examples/5090-full.json --policies lru --schedule-policy fcfs --seeds 8 -o full-fcfs.json
agentx-sim simulate examples/burst.json --profile examples/5090-full.json --policies lru --schedule-policy lpm --seeds 8 -o full-lpm.json
```

例子包含 24 条合成请求。用 Qwen3.5-0.8B 与 Qwen3-0.6B 在 5090 标定的预填充、解码曲线和池布局，两个模型都使用相同的示例停止分布。两种调度的聚合命中率在混合模型上均为 58.5969%，全注意力均为 61.9411%，但入场顺序和完工时间不同。四个 `completion_ns` 折合 10.186、9.977、13.424、13.009 秒。这些是验证程序的 CPU 输出，未将其计入原生基准。

仅对每请求输入最多 30,720、生成最多 2,048、两个运行位的短上下文使用这两份示例。这里的停止样本是合成数列，实际比较时要按当前数据集的训练区间重新生成 `profile.lengths` 和 `profile.short_roots`。原生迁移基准使用的是公开训练段的分布。Weka 的长上下文使用软件包默认配置。

## 和 SGLang Simulator 交换时间表

[上游仿真器](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_simulator.mdx) 可以继续负责原生队列和缓存。需要检查两个执行器在相同耗时下的差异时，用 [转换工具](benchmark/hisim.py) 导出 [ReplayTimePredictor](https://github.com/sgl-project/sglang/blob/main/tools/sglang-simulator/src/sglang_simulator/time_predictor/replay.py) 能读取的形状表。

```sh
python benchmark/hisim.py examples/batches.jsonl -o replay-table.json
```

每行包含阶段和一批请求，每请求给出新增长度和已有前缀长度。表值为本项目对单次 forward 的模型估计，单位秒。单独配置上游 `predictor.name` 为 `replay`，`database_path` 指向表。表不包括网络、队列等待和工具时间。只支持纯预填充或纯解码且最多两条。上游表键不带阶段，所有成员仅新增一个 token 的预填充可能和解码冲突，转换器会拒绝这类预填充。

实验环境的原生预测器对示例中的 15 个形状精确查表，成员逆序也一致。另一个未登记的形状在零回退开关下返回了 0 秒。使用时必须检查 `replay_miss_steps`，忽略漏项会系统性低估耗时。另用 [SGLangBenchmarkRunner 六请求对照](bridge/README.md) 跑通原生 CPU 引擎，21 次 forward 查表全中，抵扣 2,560 / 5,376 token，最大完成时间差 1 微秒。另外两组合成多轮负载有 132 条请求，比较了 2,691 个批次的实际形状和 3,699 条组件回收。实验针对该版统一混合池在测试进程内调整了后端元数据。默认离散事件核心不引入上游运行时，尚未在 HiSim 内验证全套 Weka 闭环或注册新的上游预测器。

## 0.6.0 的状态语义

每个匿名块标识 64 个输入 token。内部树边还保留精确结束深度。相同提示词通常只能探测到倒数第二个 token，因而会形成只含一个 token 的尾边。这个切点不自动带来 GDN 检查点。`full` 统计连续 KV，`cached` 为最深可恢复的联合状态。GPU 的 `cached_tokens` 则是实际抵扣值。

对本次温度为零且输入完全相同的请求，用相同的匿名延续表示生成的 KV。它们不会与普通输入块相等。重新入场的请求能从已发布的前缀继续预填，发布边界允许跨入已生成的部分。未建模随机解码、非确定性采样差异和匿名块内部两个不同输入恰巧共享几个 token 的情形。

0.6.1 对 TLRU 用真实父节点深度判断删掉叶子后能否保住所需的前缀。按匿名块数换算整条边长会误计不对齐的尾部。可用 `python -m pytest test/test_cache.py -k tlru` 独立复查。

## 0.7.1 的重叠执行

以 `--overlap` 启用。多运行位时，队列只看到上次发起时刻以前已到的请求，入场取扫描时刻，完成按 forward 结束时刻通知客户端。下一批可以在上一批的结果提交前占用 KV。已经结束的请求仍可能短暂持锁，不能把发起、计算结束、缓存发布和释放四个动作合成一个时间点。

设备标定使用 `profile.initial_phase=2`，表示预热后的等待扫描计数起点。未预热的合成 CPU 核验使用 0。该参数用来确定每 32 次等待检查触碰前缀的相位，并不改变淘汰阈值。配置文件也可以设置 `profile.overlap=true`。使用逐步模式复核时，两次实验须用相同计时表、相位、种子、调度方式、物理容量和输入。时钟仍基于经验表，未模拟主机所有开销。

## 0.8.0 的基础验收

两次预填充之间回撤时，保留已发布路径的 TLRU 历史最高深度。更新时不会把未提交的私有输出也算进去。短于 64 token 的新片段保留私有 KV，不额外申请 GDN 检查点。显式 ID 分支逐 token 切分，Weka 保持稀疏块表示。显式历史和匿名块使用不同名字空间。不能从匿名块推回真实文本。

`history` 的同链边延迟直接使用 `tool_gap_ns`。Weka 则使用数据中的到达下限和显式依赖边，原先已含工具时间的下限不会再无条件加一次等待。对照[最小公开图](examples/weka.json)和[录制样本](examples/recorded.json)。命令行 `replay` 预先从实际序列构造请求和摘要，响应完成后保存 `digest`。编码为顺序排列的小端 uint32，摘要用 SHA-256。旧 CPU 快速通路不展开长序列，完整 `--check-inputs` 在评分阶段重新展开一次。核对的是提交到原生服务的 token 序列与服务返回的长度，服务内部没有对设备张量另取摘要。

`evaluation/references` 是评分专用文件，逐行只留请求键、长度、命中量和实际客户端输入摘要。`evaluation/boundaries` 是条件重建所需的紧凑边界，`evaluation/events` 是重建后的独立比对目标。它们都不参与 CPU 盲预测。

## 0.8.1 的连续等待触碰

低频观测器把同一等待头连续被拒的多条记录压缩为一个 `defer`。如果下一次是预填充推进、还有运行位且没有显式决策，重建器再次匹配这个等待头。刚刚回收的叶子可能改变可触碰的状态深度。遇到显式动作优先使用该动作，不重复触碰，也不会在每个解码步执行查询。仅适用本次固定的 SGLang 工作流。此项不改变真实客户端或独立的盲预测。
