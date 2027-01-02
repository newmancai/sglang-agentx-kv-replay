# AgentX Weka 多轮回放与 SGLang KV 缓存仿真

[Open in ModelScope · 匿名轨迹与源码包](https://modelscope.cn/datasets/pastyou/sglang-agentx-kv-replay) · [魔搭 AI 公开赛 2027 课题 3.2](https://msdo-aiht2027-desk.ms.show/3.2.html) · [Apache-2.0](LICENSE) · 0.8.2.dev0

用 AgentX Weka 多轮轨迹检验 CPU 仿真能否预测 SGLang 真机的 KV 缓存命中率。主线复用 **SGLang HiSim 的调度器与缓存树**，项目负责构造相同工作量、采集真机对照和定位首个误差来源。独立 CPU 引擎保留为回归基线，现有 `agentx-sim` 命令仍使用它。

[技术路线与下一轮实验](docs/roadmap.md) · [全量匿名轨迹和录制长度](evaluation/kimi-weka/inputs) · [闭环回放器](src/sglang_simulator_agentx/replay.py) · [独立 CPU 引擎](src/sglang_simulator_agentx/engine.py)

## 2027-01-02 · Weka 并发对照

[九组实验与复核方法](evaluation/hisim-dsv41/sweep/README.md) · [分轮汇总](evaluation/hisim-dsv41/sweep/summary.csv) · [2,331 条配对记录](evaluation/hisim-dsv41/sweep/requests.csv)

固定 Weka 录制输出长度，在 400 万 token 容量附近改变并发度和放行间隔。4 并发单次试验中，真机 KV 命中率为 **37.11%**，HiSim 为 **25.47%**，低估 **11.64 个百分点**。第 66 条请求首次出现分歧。

## 2027-01-02 · DeepSeek-V4.1-Flash 临界容量回放

[三组 Weka 结果和复算方法](evaluation/hisim-dsv41/README.md) · [664 条逐请求配对](evaluation/hisim-dsv41/requests.csv)

固定录制输出长度，前两组 408 条逐条吻合。将长短输入交错、客户端峰值并发提高到 8，192 次回访的发送间隔按整页输入量计算均在 388 万到 409 万 token 之间。256 条请求的真机命中率为 **63.1253%**，HiSim 为 **60.1864%**，低估 **2.9389 个百分点**。第四轮低估 7.0163 个百分点。

## 2027-01-02 · GLM-5.3-Flash 三方对照

[九组结果与误差来源](evaluation/hisim-glm53/README.md) · [逐请求结果](evaluation/hisim-glm53/requests.csv) · [原生回放与离线核验](evaluation/hisim-glm53/REPRODUCE.md)

复用四卡 H200 的 156 条记录，在单容量 LRU 下比较两条 CPU 路径。两者使用相同的八组预测长度时，HiSim 的九组平均绝对误差为 **3.572 个百分点**，独立引擎为 **3.821 个百分点**。短、长输出并发两组贡献 HiSim 绝对误差之和的 87.6%。

按旧客户端预设的逐条上限回放，HiSim 的 156 条命中量全部吻合。该上限与 Weka 原始 `out` 在这批请求中逐条不同。下一轮将给两侧相同的 Weka 录制长度，并重新采集真机结果。当前尚无这项 GLM 对照或官方隐藏集分数。

在仓库根目录用 Python 3.11 或 3.12 标准库核验已归档的 171 轮原生回放，无需 GPU。

```sh
python -I -B evaluation/hisim-glm53/verify.py
```

## 其他实验

复算 [Kimi-K3.1-Pro 在 H200 上的固定长度实验](evaluation/kimi-weka/README.md)只需 Python 3.11 或 3.12 标准库。在仓库根目录运行以下命令，先重建 121 轮预测，再核对真机记录和逐轮表。

```sh
python -I -B evaluation/kimi-weka/verify.py
```

[轨迹格式](FORMAT.md) · [12 个评测子集](evaluation/inputs) · [原生调度和缓存调用链](native/CALL_CHAIN.md) · [CPU/GPU 事件对照](native/p04/events.csv) · [本地评测进度](docs/competition.md)

## 复现范围

[AgentX Weka](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k) 的全量转换包含 393 棵请求树、9,602 条会话链、68,266 次请求。其中历史评测 W3–W5 覆盖 36 棵请求树、101 条会话链、2,157 次请求。匿名块与合成消息保留结构，无法还原原文。来源与处理方式见 [NOTICE](NOTICE)。

| 入口 | 已验证范围 | 限制 |
|---|---|---|
| [H200 上的 Kimi-K3.1-Pro](evaluation/kimi-weka/README.md) | 原始 Weka 长度，保留树内时序的 85 轮命中逐条相同。加上受控压力组共 118/121 轮相同 | 固定长度、单容量 LRU。六组平均绝对误差 4.033 pp，近容量并发组高估 24.200 pp |
| [H200 上的 GLM-5.3-Flash](evaluation/h200-glm53/README.md) | TP4 真机，460 条逐请求对账。最终九组的平均绝对误差 3.821 个百分点 | 单容量 LRU，短输出并发高估 22.924 个百分点 |
| [原生 CPU 仿真](native/p0/README.md) | Qwen 与 GLM，两个上游提交，Python 树、分页、四策略压力用例和 overlap 时钟 | 合成输入验证实现差异，未评测线上时延 |
| [Rust TreeCore 对账](native/p04/README.md) | Qwen3.5-0.8B，CPU 与 5090 两轮配对，控制组每轮 180 个事件语义一致 | 同版、串行、LRU。另有生成 token 改变下一轮前缀的反例 |
| [未知输出闭环](native/p04/closed.py) | Weka 单树 22 个请求，工具等待、子代理依赖、回撤与采样停止 | 原生路径尚无四策略多容量的独立留出成绩 |
| [独立 CPU 包](docs/cache-audit.md) | `agentx-sim` 保留历史回归，`resolve` 从本地配置解析 Qwen GDN 与 GLM KDA | 默认 CLI 使用独立模型。原生实验从源码目录运行 |

## GLM-5.3-Flash 的 H200 实验结果

[最终 156 条明细](evaluation/h200-glm53/final.csv) · [全部 460 条对账](evaluation/h200-glm53/paired.csv) · [分组评分](evaluation/h200-glm53/scores.csv) · [实验报告](evaluation/h200-glm53/REPORT.md) · [复现指南](evaluation/h200-glm53/REPRODUCE.md)

在 4 张 H200 上以 SGLang 1.0.1、TP4 和单容量 LRU 运行 GLM-5.3-Flash，KV 池与 KDA 状态池分开配置。最终九组覆盖 8 棵 Weka 树、156 次回放、8,264,768 个输入 token。预测端仅获得统一输出上限。封存的旧版基线、上限取半和均匀分层抽样分别得到 24.011、6.661、3.821 个百分点的平均绝对误差。最大绝对误差为 22.924 个百分点，出现在短输出并发组。开发版重新解析配置后，八个种子的命中数与封存抽样结果逐请求相同。计时、缓存语义和输出先验均有变化。

上述历史结果来自独立 CPU 仿真器和真实 SGLang 服务的配对。[新增的原生 HiSim 回放](evaluation/hisim-glm53/README.md)沿用同批真机记录。Qwen 的 Rust TreeCore 跨设备事件验证单独归档。四策略、多容量的原生评测仍待完成。

## 无 GPU 复查

克隆此分支后在仓库根目录运行以下命令，只需 Python 3.11 或 3.12 标准库。脚本读取封存数据，不会连接推理服务。第二条应报告两次 180 事件配对，并复现请求 5 的预期分歧。

```sh
python -I -B native/p0/verify.py
python -I -B native/p04/verify.py
python -I -B native/p04/test_replay.py -v
python -I -B evaluation/h200-glm53/verify.py
```

如需复核 H200 的 681 条历史预测与全部 241 行评分，安装 Git 后运行 `python -I -B evaluation/h200-glm53/history.py`。源码包内附复算所需的 0.8.1 源码，支持离线执行。

完整回归使用可选的测试和服务端依赖，在仓库根目录执行以下命令。无需连接外部推理服务。

```sh
python -m pip install ".[test,server]"
python -m pytest -q
```

## 原生执行路径

```mermaid
flowchart TD
    A["Weka 请求图或录制历史"] --> B["依赖日历与工具间隔"]
    B -->|请求到期| C["同版本 SGLang Scheduler"]
    C --> D["UnifiedRadixCache 与分页分配器"]
    D --> E["Python 或 Rust TreeCore"]
    E --> F["可恢复前缀与批次"]
    F --> G["CPU 模拟前向与虚拟时钟"]
    G --> H["采样停止与原生结果提交"]
    H -->|完成后释放依赖| B
    H --> I["请求与事件对账"]
    J["独立真机运行记录"] --> I
```

原生实验直接执行目标提交的调度和缓存逻辑。Rust 扩展从上游构建。Weka 预测器只使用已放行的请求和开发集先验，真机记录只在对账时读取。控制用例另行指定停止预算。[原生设计](native/README.md) · [调用链](native/CALL_CHAIN.md) · [闭环协议](native/EXECUTION.md) · [Linux 与 Rust 复跑](native/p04/REPRODUCE.md) · [逐事件表](native/p04/events.csv)

## 独立 CPU 包与魔搭 3.2 验收进度

**0.8.1 的本地 W5 还未达标。** 同一批 527 个请求、四策略、三档容量的平均绝对误差为 2.581 个百分点，最差为 5.796。题面要求分别不超过 2 和 5。0.8.1 修订了基于真实执行边界的诊断，未改变未知输出长度下的盲测预测。

[验收清单与剩余问题](docs/competition.md) · [原生与预测逐格对照](RESULTS.md) · [分组误差](docs/W5-panels.csv)

## 安装与运行

使用 Python 3.11 或 3.12，在干净的虚拟环境中进入源码根目录。安装后可用独立版 CLI 在 CPU 上回放。每次运行请选择新的输出文件名。

```sh
python -m pip install .
agentx-sim export HX2 -o hx2.json
agentx-sim simulate hx2.json --seeds 8 --capacities 4041818112 4608417792 6151913472 -o hx2-pred.json
agentx-sim history examples/recorded.json -o history.json
agentx-sim simulate history.json -o history-pred.json
agentx-sim convert examples/weka.jsonl -o panel.json
agentx-sim simulate panel.json -o panel-pred.json
```

输入、命名、匿名块、录制历史、回放参数及 HiSim 兼容范围见[格式](FORMAT.md)。W1、W2、HX 是内置示例。另有 12 个独立验证面板，位于源码包的 `evaluation/inputs`，不随 wheel 安装。`agentx-sim convert` 直接转换原始 Weka JSONL，`benchmark/weka.py` 兼容已提取的依赖图。[本机 HTTP 冷启动测试](docs/cold-lru.md)覆盖匿名 Weka 和显式录制历史。常规预测自行采样停止数。Kimi 固定长度实验另行声明每轮生成预算。

## 独立复算

在解压后的源码根目录按顺序运行，确保输出目录 `local` 尚不存在。第一步只用公开输入，第二步验证预测文件摘要，才会读取参考计数，按请求重建 token ID 并检查原生客户端提交的 SHA-256。第三步独立检查原生动作重建，不用来打分。0.8.1 只修订真实边界驱动的重建，盲测核心、输入文件、参考目标和已登记的 0.8.0 逐行预测均保留。

```sh
python benchmark/evaluate.py predict local
python benchmark/evaluate.py verify local
python benchmark/verify_boundaries.py
```

默认复核 W3、W4、W5，也可分别附加 `--wave W5`。`verify_boundaries.py --prefixes` 在每次入场截断后续动作再查，耗时会明显增加。结果写入 `local/W5-score.json`。每个容量每种策略用相同请求的总缓存 token 除以总输入，随后求各格绝对误差的等权平均。门槛按原始精度判断，均值不超过 2 个百分点且最差不超过 5，满足后均值不超过 1 可对照优秀水平。W3 和 W4 是已知的单容量回归，W5 才有三档。开发版结果单列，均非官方评测。

## 原生 SGLang 与录制回复

HTTP 回放选装 `python -m pip install ".[server]"`。使用本机独立冷启动的服务，服务侧自行固定缓存策略与字节预算。仅回放客户端读取按请求键保存的原始停止数。第二轮及以后的输入采用文件中的上一轮录制回复，不采用新生成的内容。发送的 ID 和计数在独立评分步骤核对。每个参考文件需要单独的冷启动。下面第一条以一个策略为例，第二条要求四份参考齐全。

```sh
agentx-sim replay history.json --lengths examples/stops.json --url http://127.0.0.1:30000 --policy lru --capacity 4041818112 -o lru.json
agentx-sim score --pred history-pred.json --ref lru.json slru.json tlru.json priority.json --check-inputs history.json -o comparison.json
agentx-sim reconstruct HX2 --boundaries examples/HX2-lru.boundaries.jsonl --policy lru -o events.json
```

`--check-inputs` 在预测之后验证每个请求的长度与实际发送 token 摘要。省略时只验证轨迹指纹、容量、策略、请求键和长度。若有多档容量，给 `score` 显式指定相同的 `--capacities` 列表。上游加载器可读匿名消息增量，重分词这些提示文字不保证 token 一致。检查时使用 `python benchmark/upstream.py panel.json history.json`，需额外安装 SGLang。

## 开发边界

[运行核心](src/sglang_simulator_agentx/engine.py)和[缓存树](src/sglang_simulator_agentx/cache.py)由估时研究和后续应用共用。默认双运行位，4,096 token 分块，共享池，优先级 FCFS。使用 `--policies lru` 可先做阶段核对。默认 1 个种子，报告为 8 个配对种子。可显式选择 `--independent` 或 `--stepwise` 验证跨策略共享和解码跳步。`--overlap` 和 `--project-decode` 仅供试验。更换模型须重新标定物理布局与时间表。

`forecast` 与 `simulate` 可替换 `stop_sampler(profile, turns, seed)` 和 `time_predictor`。前者返回只在入场后抽样的函数，后者实现 `prefill_ns(profile, past, extra)` 与 `decode_ns(profile, contexts)`。替换耗时估计后逐步执行。接口只用于可信的因果估计器。程序没有自动调度生产请求的逻辑。

```sh
python -m pip install ".[test,server]"
python -m pytest -q
python benchmark/hisim.py examples/batches.jsonl -o replay-table.json
```

0.8.0 的 [原始封存](evaluation/seal.json) 标识了修订前的重建器和核验脚本。根目录的 `SHA256SUMS` 校验本次公开快照中的代码、文档与数据。历史修订见[边界差异](evaluation/retry/retry.patch)。

详见 [结果](RESULTS.md)、[原生 CPU 对照](bridge/README.md)、[项目许可](LICENSE)和[来源声明](NOTICE)。
