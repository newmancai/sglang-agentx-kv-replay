# 单实例执行链与闭环协议

[架构决策与验收](README.md) · [上游源码索引](CALL_CHAIN.md)

## 4. 一轮请求实际走过哪里

以下针对单实例、单调度域、设备端统一树、普通生成。Qwen3.5 对应 Full KV + GDN，GLM-5.3-Flash 对应 Full KV + KDA。两者的状态在上游共用 Mamba 组件抽象，层形状、槽位和检查点策略需各自解析。PP、跨副本 DP、PD 分离、HiCache 远端存储、投机、beam、约束生成先记录为未验证。现有多实例研究继续保留，不扩大本轮范围。

### 4.1 从客户端到工作进程

1. **真实服务**由 launch_server 启动。chat 入口经 OpenAIServingChat 做模板与请求转换，原始 `/generate` 可直接接收 token ID。另一条路径由 Engine.async_generate 构造生成请求。两者会合到 TokenizerManager.generate_request，经校验、分词或接收 ID、IPC 发送，最终等待响应。用于 CPU/GPU 对账时固定相同的序列化后输入和请求配置。
2. **旧 HiSim**通过集中式 hook 替换了池和模型调用，还把 overlap 循环转到普通循环。[维护说明](https://github.com/alibaba/tair-kvcache/blob/41184a1ea95634b78fdc26a429c2577cf313a458/hisim/README.md#L9-L11)已指向 SGLang Simulator。旧实现仅用于理解沿革。
3. **维护中的 Simulator**在导入 Engine 前安装运行时 hook，调度和解码子进程也安装各自的 hook。SGLangSimulationEngine 处理 CPU 配置后调用原生 Engine。直接调用 Python Engine 仍可能启动多个进程。BLOCKING 会等待墙钟，适合与真实客户端交互。OFFLINE 用逻辑时钟，作为本方案的复现路径。两种口径分开。
4. **启动和建树**。SRT 解析模型、执行参数、目标并行形状、KV 存储和容量，构造请求池、页分配器、状态池和 UnifiedRadixCache。Simulator 可折叠物理 TP，在模型布局中保留目标并行度，并以 meta 张量替代大块 payload。索引、元数据和部分分配仍占真实内存。CPU 分页 extend/decode 有专用实现，不能免测。
5. **后端选择**。TreeCore 工厂按实际运行条件选 Python UnifiedTreeCore 或 RustUnifiedTreeCore。Rust 分支经过 adapter、PyO3、Rust 的 unified_tree_core 及 Full/Mamba 组件，返回动作和释放结果，再由 SRT 应用到池。直接利用上游已选的扩展，无需自行开发 Rust 树。跨后端比较作为差分实验单列。

**两版的建池顺序值得单独核对。** G 经 Scheduler.init_target_memory_pool → [TpModelWorker.alloc_memory_pool](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/managers/tp_worker.py#L419) → ModelRunner.alloc_memory_pool → KVCacheConfigurator.configure。M 经 Scheduler.init_memory_pools → allocate_target_memory_pool → allocate_runner_memory_pool → configure → [ModelRunner.bind_memory_pool](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/python/sglang/srt/model_executor/model_runner.py#L1167)。已有池时有跳过分支。应在调度器取到最终池对象后比较容量，不能只在旧调用点记账。

Qwen 路径按文本配置的真实类型识别 GDN。GLM 的 KDA 路径还会检查顶层 glm5_next 及非草稿模型条件。启用 ReplaySSM 时，GDN 的临时环形缓冲按请求计，KDA 可能按每个状态槽计，host-only 又会改变口径。以上都应复用每版 hybrid_arch 和配置器，不能只按参数量、TP 数或全局 KV 字节数等比换算。详细位置见[模型配置与测试索引](CALL_CHAIN.md)。

### 4.2 从接收到执行和释放

1. **收包与队列**。正常循环或 overlap 循环调用 ingest_requests。SchedulerRequestReceiver 接收并解包，OFFLINE 经过 ReqDispatcher 放行。process_input_requests 分派到 handle_generate_request，原生逻辑归一化 max_new_tokens 后入队。区分计划到达、实际接收、首次入场。
2. **准入与连续组批**。get_next_batch_to_run 处理续块和运行批次。get_new_batch_prefill 扫描候选，SchedulePlanner 排队，匹配前缀和状态，PrefillAdder 计算预算并决定是否提交。候选失败时有回滚。候选匹配不一定产生最终命中，不能为了采样再调用一次可能改变 LRU 的 match_prefix。
3. **恢复与预算**。记录 Full 连续可用深度、存在可恢复状态的深度、实际复用量。页对齐、末 token、检查点、写时复制、锁及槽余量均由 SRT 决定。批次准备调用 alloc_for_extend 和预填充跟踪。运行批次检查解码内存，必要时 retract_decode → RequestRetirer.retract → 重新排队，否则 prepare_for_decode → alloc_for_decode。回撤不解除下一轮依赖。
4. **执行与计时**。Scheduler.run_batch → TpModelWorker.forward_batch_generation → ModelRunner.forward/sample。真机跑模型。Simulator 使用真实批次的请求形状与预填充行数调用 predict_step，以 ForwardTiming 表示完成期限。process_timed_result 临时把它接到 copy_done，原生同步时才补足剩余时间。不要在发射、回调和返回三个位置重复加时。
5. **提交与逐出**。process_batch_result_prefill/decode 区分中间块、首 token、已完成行及无效在途结果。Req.update_finish_state 检查停止条件。中间 checkpoint、完成时可选的 checkpoint、超额槽位释放及解锁都由原生处理。内存不足也可在分配时触发逐出。Full 路径使用所选策略，状态组件有自身 LRU、路径上限、保护和级联规则。四种策略不能同时套在两套池上。
6. **输出与下一轮**。输出经过 streamer、按需解码、TokenizerManager.handle_loop、最终响应。存在先发送后释放分支。分别记录原生提交、资源释放、客户端可见完成。只有指定的 sent 或 end 事件能解锁对应子请求。
7. **overlap 的特殊顺序**。一次循环可先接收、选批、发射下一批，再提交上一批。should_process_last_batch_early 也可要求先提交。以原生顺序为准，按发射时快照绑定结果，不能拿处理结果时的可变 Req 还原上一批。

完整入口、命名和两版行号见[调用链索引](CALL_CHAIN.md)。
## 5. 需要自己补的两处行为

### 5.1 只给 ReqDispatcher 增加按依赖放行的能力

**现成入口的限制。** AgenticTraceDataset.load 一行对应一段对话。chat 客户端逐轮等待并回填真实回答。HTTP 仿真入口按输入行数填 total_request，默认注入路径还限定在 `/generate`，时间字段为 created_time_ms。直接 Engine 的 [OFFLINE runner](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/benchmark/simulator/bench_runner.py#L87-L158) 按条创建全部任务，以秒传 created_time。不能假设同一文件在三条路径中代表相同请求数和相同时间线。

原生 [ReqDispatcher.add](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/tools/sglang-simulator/src/sglang_simulator/simulation/sglang/scheduler.py#L151-L224) 在 OFFLINE 先等齐 total_request 再建堆。若客户端打算等父请求返回后才发子请求，双方可能互等。如果只报根的数量，收到其余请求后立即放行的分支又可能绕过计划到达。收集阶段还有 50 ms 等待、同刻事件用墙钟破同分、queue_start 为零走默认值等细节。不能仅在客户端加回调。

**首选方案。** 保留原来的静态回放作对照。闭环模式只在首个调度域的 Simulator 分发器持有轻量依赖表，复用 Calendar 的计数和堆。StateManager 仍是唯一时间来源。前端仍用 Engine.async_generate 校验和投递输入。两者之间只需在有新一组输入到期时交接请求键，无需每步 RPC。

| 事件 | 触发及动作 | 必须成立 |
|---|---|---|
| 装载 | 先校验所有键、依赖和可达性。仅导入边、时间和根索引，实际 token 留在输入端 | 缺父、成环、重复键及单位错误在发车前失败。未知输出不进输入表 |
| 到期 | 分发器在原生收包点读取当前虚拟时间，按到达与稳定键取完同刻可发送请求，产生 sent，递推只等 sent 的子链 | 记录逻辑发送、原生接收两个值。忙于前一批时不可倒拨时钟 |
| 投递 | 前端收到到期键才展开 ID，经原生入口发回。分发器仅等本组已承诺的 ID，按稳定序交给 SRT。其间不推进逻辑时间 | 复用已有请求通道。若需反向通知，用实例内单向通知，不另起服务。收发须可并行处理响应和错误，丢包超时终止该格 |
| 完成 | 从原生终态和输出路径取得一次完成事件，按可见性定义发 end，再更新 Calendar | 非末尾流片段、分块、回撤、重放和冗余在途结果都不算 end。失败单独标识，禁止静默继续评分 |
| 空闲 | 仅在无可运行、未提交、待传输、等待投递或本地待处理事件时，跳到下个合法期限 | 有待处理结果时走原生同步。工作未完却无可到达事件时，报未满足依赖，不轮询猜时间 |

这是需要做原型验证的投递协议。第一步用短固定输入验证原生入口和时序，第二步才接按需投递。禁止用假的短 input_ids 通过校验后再替换长输入。若同一时刻到达量超过预算，先分段传输并保持该时刻的完整竞争集合，内存仍不足则显式拒绝，禁止拆成多个时间窗口独立计分。

**时间约定。** 内部日历使用整数纳秒，接到 Simulator 时统一换算，记录时钟原点与舍入。根按相对到达发送。其余请求取根发送时间加相对下限与所有前驱事件加各自滞后的最大值。遵循[既有 Weka 约定](../FORMAT.md)，工具等待可能已包含在下限中，保留 same 与 join 的特殊规则，录制历史按其显式 lag 处理。存储前缀的 parent 不决定执行依赖。

OFFLINE 首版以模拟器观察到的终态提交近似客户端 end，显式标成零返回延迟。只要对比显示传输、解码或流式结束造成时序差异，就在同一日历中加入单独的可见完成时间，原生释放时间保持不变。真机端以客户端最终响应计 end。对账保留这两个观测点间的差值，禁止把它塞进 forward 成本。

| 输入模式 | 交付内容 | 边界 |
|---|---|---|
| agentic-trace 兼容 | 上游可读的增量消息、轮数和公开长度设置，另测 chat 入口 | 匿名说明重分词不能用作 Weka 的 token 对账 |
| Weka 有限请求图 | 同一树命名空间和 64-token 块展开为 ID，按依赖逐轮释放 | 给定未来请求图只用于驱动，未来文本、长度、后继 ID 不作为预测特征 |
| 录制历史 | 在前驱完成后由输入端拼接历史回复与当前 delta 再投递 | 不能读取本轮真实答复。上一轮模拟生成的缓存内容与录制回复可能不同，单列其前缀差异 |
| 实际生成反馈 | 真实 chat 返回文本进入下一轮模板 | CPU 模拟采样不能生成语义等价答复。此类场景另靠真实客户端验证 |

### 5.2 把私有停止决策放在模拟采样处

原生静态 runner 会设 `ignore_eos=True` 和 `max_new_tokens=req.output_length`。Simulator 的部分长度策略还会在接收或创建请求时改写上限。SRT 会读取上限计算准入、剩余解码预算和即将结束的行。这样做适合固定工作负载。将真实停止数或预测停止数塞回这个字段，会改变原生看到的压力。

| 值 | 可见范围 | 用途 |
|---|---|---|
| 用户公开上限、min_new_tokens、ignore_eos、有效停止集合与上下文上限 | 原生 SRT 和预测器 | 完整保留请求语义，允许原生归一化 |
| 基于可见历史预测的停止位置或逐步停止概率 | 仅模拟采样器 | 按已形成的批次产生普通或停止 token |
| 真实停止位置、真实发送时刻、真实批次 | 评分端，或单独命名的事后诊断 | 预测文件封存后才打开，禁止回填盲测 |

1. 首版只支持普通单路径生成，长度模式用上游 `request`，防止自动重写预算。若真机每条请求的上限本身也是保密标签，单列“预算未知”协议。只能使用预先声明的统一公开约束，或在独立实验中模拟请求配置分布，不能宣称与保密预算逐条相同。
2. 利用 TpModelWorker 已传给 sample 的 ForwardBatch、rids 和 CPU 序列长度。在发射点冻结行的请求键、尝试代次、逻辑输出位置和有效性。只对完整预填充或有效解码行采样。普通不截窗路径可核查 `本行序列长度 − 本次原始输入长度 + 1` 是否等于应生成的位置。分块、混合批、回撤重算和 overlap 必须逐项验证这个映射。对不上则停止支持该模式。
3. 采样结果按请求键、逻辑位置和种子可重现。重试代次用来过滤过期结果，不能使同一位置重复抽样。四种策略共用请求随机数，批内行号不参与种子。普通占位 ID 必须合法且避开停止集合。同提示、同模型及相同确定性采样条件下的续写应可复用。禁止全局常数伪造共享，也不能把所有相同提示一律按 rid 隔离。
4. 在允许提前停止且满足最小长度时，发出上游真正识别的停止 ID，让 Req.update_finish_state 决定结果。`ignore_eos=True` 时不能靠 EOS 强行提前结束。固定长度对照、允许自然停止的闭环、预算未知的研究要分表。没有有效停止 ID 或使用字符串、语法约束时先拒绝未经验证的组合。
5. 从原生接受的输出和终态计算计数。记录模型消耗、含停止符的提交数、对外可见数和停止原因，按真机相同口径评分。原生 Simulator 默认将 output_length 设为上限，calc_metrics 又累计该字段。因此新增的盲测不能直接把默认汇总当作实际输出吞吐。

**最小无泄漏测试。** 相同输入和公开预算 512，给模拟采样器分别设置测试用停止位置 32 和 512。第一处允许差异是第 32 个样本的 token。此前 SRT 所见请求、队列顺序、解码预算、批次、锁和池状态必须相同。在仅交换未来真实标签的测试中，所有预测应完全相同。再测首 token 停止、末位停止、忽略 EOS、回撤后重算、已结束行仍有在途结果。

### 5.3 成本与统计沿用现有接口

- 用上游 InferTimePredictor 的批次接口。优先用现有 replay、linear 或 ML 配置表达校准结果。形状来自已排好的新增长度、历史深度、预填充行数和执行模式。排队和重算由真实批次序列自然产生，禁止再额外加一个命中损失时延。
- 现有 replay 主键是排序后的长度对。单 token 的预填充可能与 decode 共享主键。对账时同时核对逐行身份、模式、prefill_count 与形状，拒绝有歧义的表或缺项回退。未知场景需报告缺项数和估算比例。若必须补充键，改在预测器数据转换处。
- OFFLINE 可复现实验将 `scheduler.ignore_cpu_overhead` 设为真，隔离宿主机负载。目标设备的 CPU 开销若要建模，需按实测阶段单独校准且只计一次。BLOCKING 和实际客户端另表报告。
- 命中按响应侧的 cached_tokens 与相同输入 ID 计算。首次入场记账、原始 Full 命中和联合恢复深度留作归因。回撤后的重复入场不重复增加分母。额外记录输入 token 与模型实际执行的 prefill token，识别隐藏的重算。
