# 混合注意力缓存审计与跨配置回归

2026-12-29 · 开发版 0.8.2.dev0 · 基线 30b9cef · 单实例、最多两个运行位

## 结论

发行版在 Qwen 的统一池上做过事件对账，迁移时沿用了固定的检查点网格、每块发布、单池折算和双跟踪缓冲。对 GLM-5.3-Flash，这四个假设都需要改。分支现已区分 Full KV 前缀和真正能恢复的状态，解析 GDN 与 KDA 的形状、页、检查点、跟踪槽和池上限。已知执行顺序下，Qwen 原有的 80 份记录没有引入新差异。未知输出下的 W5 仍未通过本地门槛，GLM 短并发仍高估 22.924 个百分点。

剩余误差有两条具体线索。短并发中，前几个请求的结束顺序让下一轮在不同时间进入缓存。长并发中，即使事后提供真实输出，仍有一次 50,944 token 的复用没有还原。当前缺少 GLM 原生逐次锁与驱逐记录，不能把后者判成 KDA 错误淘汰。

## 源码范围

下表行号按 Qwen 归档对应源码 / GLM 镜像源码排列，目录基准为 `python/sglang/srt`。原始源码留在独立核查目录，见 [33 个关键文件的 SHA-256](cache-sources.csv)。覆盖这两条实际使用的设备端 UnifiedRadixCache 路径。无权据此推广到所有后端和全部模型。

- Qwen3.5-0.8B，5090，TP1。归档登记的 9 个关键文件与本次取回版本逐字节相符。未取得可独立确认的完整提交号，其余文件的来源按文件哈希记录。
- GLM-5.3-Flash，H200，TP4。镜像 `lmsysorg/sglang:v1.0.1`，提交 `48602b700b00aab999a28a1925c8012bec4c604a`，镜像标识 `sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850`。
- [srt.py](../src/sglang_simulator_agentx/srt.py) 直接保留 SRT 的五个纯函数、四个目标策略类和一个基类，来源见 [NOTICE](../NOTICE)。[verify_srt.py](../benchmark/verify_srt.py) 在两个源树上各检查 10 个定义，忽略文档字符串。1.0.1 的槽数函数缺少 lazy 禁用 overlap 时的保护，开发版保留较新版本的拒绝条件。核验器只解析 AST，不执行所给源码。
- [server_config.py](../src/sglang_simulator_agentx/server_config.py) 只在启动时读取本地 JSON。[cache.py](../src/sglang_simulator_agentx/cache.py) 保留稀疏树与整数账本，[engine.py](../src/sglang_simulator_agentx/engine.py) 负责任务和时间推进。无需加载 torch、SGLang、模型代码或权重，也不在服务侧轮询、绑核、分配 GPU。没有新增路由器、后台线程或常驻采集器。

## 逐函数对照

“复用”代表调用保留的原生函数体。“映射”代表在当前支持域内用 CPU 数据结构表达同一规则。“近似”代表仍有已知差异，不能拿原生函数体的核对结果替代端到端验证。

### 形状、预算与请求准备

| SRT 文件与函数，Q / G 起始行 | 仿真入口 | 结论 |
|---|---|---|
| `configs/glm5_next.py` 的 `is_kda_layer` 243/243、`linear_layer_ids` 250/250、`mamba2_cache_params` 258/258 | `_layers`、`_sizes` | 映射。按层类型或 KDA 层索引拆分，核验冲突。GLM 的循环状态是 KDA，不能沿用 Qwen 的 GDN 参数。 |
| `configs/mamba_utils.py` 的 `mamba2_state_dtype` 65/47、`mamba_cache_per_req` 135/117、`Mamba2StateShape` 203/185、`KimiLinearStateShape` 354/316 | `_width`、`_sizes` | 映射。卷积与时序状态分别按 dtype、TP 和层数计价。非整除的线性头分片主动拒绝，未模拟额外组填充。服务进程的环境覆盖须在快照中提供。 |
| `mem_cache/kv/plan.py` 的 `sink_bytes` 240/240、`plan_kv_storage` 740/740，`kv/sizing.py` 的 `size_plan` 281/281 | `resolve`、`Cache.__init__` | 统一池优先采用实际池字节，只在支持的显式尺寸下重建。独立池按 KV token 与状态槽分别约束。DSA 索引、运行时工作区和 CUDA 分配器开销不用于估算整卡显存。 |
| `arg_groups/overrides.py` 的 `mamba_cache_chunk_size` 2591/2393，`runtime_context.py` 的 `mamba_checkpoint_grid` 2145/2079、`mamba_track_grid` 2153/2087 | `resolve`、`CacheLayout` | 映射。校验 FLA 默认 64 或配置块长与页大小的整除关系，取较大值，再与跟踪间隔取最小公倍数。仅支持逻辑页与树页相同的路径。 |
| `mem_cache/allocation_sizing.py` 的 `get_mamba_tracking_slots` 14/14，`arg_groups/overrides.py` 的 `mamba_path_state_cap_of` 283/282 | `resolve`、`Cache.__init__` | 复用。每个在途请求一个工作状态，另加 1 或 2 个跟踪位。显式路径上限优先，默认 level 2 为 1，level 3 为无限。 |
| `managers/req.py` 的 `init_next_round_input` 1190/1147，`mem_cache/prefill_match.py` 的 `PrefillScan.match` 51/旧版分散实现 | `Cache.admit`、`Cache.match` | 近似。实际入场保留最后一个输入 token，等待探测可看完整输入。拒绝时不登记活动请求。未模拟张量工作副本、异步恢复和完整的临时引用生命周期。 |
| `managers/schedule_policies/planner.py` 的 `_touch_waiting_prefixes` 356/336、`_sort_lpm_with_priority` 286/268、`_match_head_window` 460/450 | `Engine.schedule`、`rank_lpm` | 近似。支持 FCFS 与 LPM，等待刷新只用于本项目四策略中的 LRU，按 32 次扫描和前 128 个请求建模。真实扫描相位、队列更新、批内去重仍有差异。 |
| `managers/scheduler_components/prefill_admission.py` 的 `_prefill_charge` 1179/1430、`_get_running_request_total_token_offset` 346/401、`_select_prefill_admission` 1197/1475、`_commit_prefill_admission` 1341/1615、`add_chunked_req` 692/944 | `Engine.schedule`、`Cache.admit`、`reserve_chunk` | 已区分完整请求预留与本轮分配，按逻辑页向上取整，解析路径预留一页，组批块长独立于成本表的 4096 基准。动态 new-token ratio、真实每请求限额、分配器最终形状检查仍为近似。 |

### Radix 树、状态发布、回收

下表的 Core 为 `mem_cache/unified_cache/unified_tree_core.py`，Cache 为 `mem_cache/unified_radix_cache.py`，Full 和 Mamba 为 `mem_cache/unified_cache/components/{full,mamba}.py`。

| SRT 文件与函数，Q / G 起始行 | 仿真入口 | 结论 |
|---|---|---|
| `mem_cache/radix_cache.py` 的 `RadixKey.page_aligned` 217/204、`match` 248/235、`child_key` 294/281 | `_unit`、`_blocks`、`_follow` | 映射。显式历史比较 token，Weka 只比较已知块。256-token 页需要四个 64-token 块都相等，半页不能算命中。无法恢复匿名块内部的未知共同 token。 |
| Cache `match_prefix` 855/855、`touch_prefix` 925/912，Core `match_prefix` 1024/1022、`_match_prefix_helper` 1043/1041、`_split_node` 1674/1672 | `match`、`_split` | 映射。先截整页，再查边、必要时分裂。新中间节点没有自动获得循环状态，不可用 Full 命中直接跳过重算。 |
| Core `_match_post_processor` 1191/1189，Mamba `create_match_validator` 184/184、`refresh_lru` 159/159、`finalize_match_result_in_tree_core` 200/200 | `match`、`_touch` | 映射。Full 路径刷新到最深共同可恢复位置。状态 LRU 只刷新实际消费的一个状态，不能把所有祖先都当作新近使用。 |
| Mamba `branching_checkpoint_depth` 68/68，Q 的 `mem_cache/prefill_checkpoint.py` 与 G 的 `managers/schedule_batch.py` 中 `prefill_checkpoint_boundary` 27/485、`branch_checkpoint` 36/496 | `extend_end`、`checkpoint_depth` | 复用。Full 命中按绝对网格向下，对预填充分段按当前前缀的相对网格求末尾。分叉必须在当前恢复点之后，且一般要给末尾保留完整一格。 |
| Q 的 `PrefillCuts.preferred_cut` 124 与 G 的 `PrefillAdder._mamba_branch_cut` 1446，Q 的 `_select_checkpoint` 64 与 G 的 `_mamba_radix_cache_v2_req_prepare_for_extend` 1257 | `extend_end`、`checkpoint_depth` | 映射。区分调度切块与实际快照位置，处理前缀、剩余空间、分叉和尾段。双向提示、分布式上下文与窗口退役未实现。 |
| Mamba `checkpoint_takes_state_slot` 887/882、`_defers_checkpoint` 995/990、`prepare_for_caching_req` 1047/1042、`_select_finished_checkpoint` 961/956 | `defers_checkpoint`、`reserve_chunk`、`checkpoint`、`finish` | 映射。level 2 的一般中间块保持私有，已知分叉及请求结束才发布。level 3 可发布每个预填充块。只有一个生成 token 时也要处理最后一次预填充。未覆盖流式会话交接、PD、SWA 例外。 |
| Cache `checkpoint` 1889/1856、`_checkpoint_into_tree` 1917/1884，Core `_insert_walk_step` 1470/1468、`_finish_insert_walk_node` 1577/1575、`_inc_hit_count_and_check` 1292/1290，`ReqKvInfo.record_insert` 328/284 | `admit`、`publish`、`_add` | 近似。复用树边、提高优先级、新状态补到旧边。SRT 根据 inserted_len 在插入时更新命中计数，仿真把部分更新提前到入场，重叠回撤时的 SLRU 计数仍需逐节点核验。 |
| Mamba `commit_insert_component_data` 394/394、`_evict_excess_path_states` 443/443 | `publish`、`_evict_excess_path_states` | 映射。新建或补回状态后才执行软上限，从浅到深，保留尾部、锁、分叉与叶子。Q 还保护无状态分叉上方最近的状态，G 无该规则。按源码特性区分，不能仅按模型名称选择。 |
| Core `inc_lock_ref` 844/842、`dec_lock_ref` 897/895，Full 加锁/解锁 276/325，Mamba 加锁 793/788、解锁 821/816 | `_locked`、`admit`、`_release_path` | 映射。活动 KV 约束是前缀路径并集，活动状态约束是末端节点集合。临界时才走完整路径。未实现跨流引用或主机副本锁。 |
| `mem_cache/evict_policy.py` 的 `LRUStrategy` 17、`PriorityStrategy` 42、`TLRUStrategy` 50、`SLRUStrategy` 121，二者相同 | `_strategies`、`rank` | 复用。轻量视图提供 SRT 的字段与按 token 计算的边长。TLRU 的 -1/0 映射为原 API 的 0/1，次序不变。6144/1024 来自本次实验参数，不能视为 SRT 默认值。 |
| Cache `evict_for_alloc` 1025/1012、`_evict_device_walk` 1502/1489，Full `_evict_device_start` 192/192、`_evict_device_next_node` 202/202，Mamba 同名下一节点函数 588/583、`_evict_internal_state` 643/638 | `over_capacity`、`victim`、`reclaim`、`evict` | 映射。Full 从可驱逐叶子按策略选，状态回收可以在内部节点只移除状态。分池时 KV 不足不靠删除内部 KDA 腾空间。SRT 用堆，CPU 版只在真实压力出现时选最小值。 |
| Core `evict_device_leaf` 2106/2103、`_cascade_evict` 2465/2457、`_update_evictable_leaf_sets` 1806/1804 | `evict`、`leaves` | 近似。叶上 Full 与附随状态一同回收，父节点变成候选。没有复刻所有组件的级联、写回或 Session 引用分区。 |
| `mem_cache/allocation.py` 的 `alloc_tracking_slots` 326/320，Q 的 `decode_tracking._reserve_boundary_slots` 160，G 的 `ScheduleBatch.mamba_lazy_prealloc_at_boundary` 1644、`_mamba_check_track_boundary` 2142、`mamba_lazy_post_decode_at_boundary` 2177 | `decode_budget`、`Engine._decode`、`track_decode` | 映射。按页内剩余 token 控制跳步。lazy 在边界为同一批次申请第二个位置，不够则先回收未锁状态，再跳过分配失败的写入，保留最后有效状态。压缩了跨批次的异步持槽时长。 |
| `managers/schedule_batch.py` 的 `decode_retraction_order` 265/332、`retract_decode` 305/372，Cache `backup_kv_cache` 2487/2454、`restore_kv_cache` 2616/2583 | `Engine.retract`、`Cache.retract`、`admit(replay=…)` | 近似。按已输出短、同等进度下提示长的顺序选择，保留已发布前缀，释放私有尾部。没有模拟主机回撤备份和异步恢复，主动拒绝 priority 回撤。 |
| `managers/scheduler_components/batch_result_processor.py` 的 `process_batch_result_prefill` 520/426、`_release_finished_req` 1885/1764，Cache `on_release` 1877/1844 | `_launch_extend`、`_pipeline_result`、`finish` | 近似。启动和结果提交分开，最后一个生成 token 尚无 KV。真实 CUDA 执行、客户端开销和下一轮释放的相互作用仍由时间模型近似。 |

## 自动解析的范围

输入为本地 Hugging Face 模型配置和已解析的 SRT 参数，服务快照可为平铺对象，或放入 `config`、`server_args`。模型可以带 `text_config`。本地[示例](../examples/cache)只保留形状和实验设置，Qwen 采用归档 TLRU 参数，GLM 采用录制时服务信息的配置行。解析器不读取 GPU 日志、生成长度、回复或评测标签。用户提供的耗时表、长度先验须来自独立校准。

| 项目 | Qwen | GLM |
|---|---|---|
| 注意力与 TP | 6 层 Full，18 层 GDN，TP1 | 11 层稀疏注意力，34 层 KDA，TP4 |
| KV 计价 | 每 token 12,288 B | 每 token 11,264 B 的 MLA 有效载荷，独立 KV 限额按 token 判定 |
| 单 rank 每个循环状态 | 19,537,920 B | 36,904,960 B |
| 页 / 检查点 / 解码跟踪 | 1 / 64 / 256 | 256 / 256 / 256 |
| 预填充块与状态 | 4,096，level 3，每块可发布 | 4,096，level 2，分叉和结束 |
| 在途工作位 | 1 个工作位及 2 个跟踪位 | 1 个工作位及 1 个跟踪位，边界另借 1 个 |
| 容量 | 4,041,818,112 / 4,608,417,792 / 6,151,913,472 B | 163,840 个 KV token 与 128 个循环状态位 |

- 两台机器在此配置下，每个 rank 的每层循环状态都包含 16 个 128×128 的 FP32 矩阵和 3×16×128×3 个 BF16 卷积元素。相同的单层大小来自不同的头数与 TP，不能把整模型状态字节写死。GLM 的索引元数据不能折成可供 KDA 消费的字节。
- Qwen 的三档为 `262144 × 12288 + (N + 1) × 19537920`，N 取 41、70、149。额外一位是共享 sink。统一池的 N 参与定容，不能当作运行时状态硬上限。存在 `unified_memory_pool_bytes` 时以实测为准，否则要求显式 token 和状态尺寸，忽略虚拟 token 上限。分池优先读取 `max_total_num_tokens`。显式覆盖 `--capacities` 的单位仍为仿真账本字节，分池模式不会随之改变状态槽数。
- 路径上限生效时，1.0.1 使用已核验的旧规则。其他未知修订需要显式提供 `protect_stateless_fork`。服务未给某些设置时，按已核验的 extra-buffer 自动选择、默认 256 跟踪间隔、FP32 时序与 BF16 卷积处理。未建模的量化、主机缓存、PD、投机、no_buffer、优先级回撤、超过两个运行位等显式配置会报错。
- 对齐范围限于两种受测结构。没有重跑 SRT 全部启动钩子。外部环境 dtype 覆盖、实际内存池、特殊后端改写后的页大小需要来自生效快照。不要把原始启动字符串、同名模型或版本号当作完整运行配置。单独执行 `resolve` 可以查布局，缺少设备时间表与先验时 `simulate` 会拒绝运行，避免默用 Qwen 曲线给 GLM 打分。

## 配对复验

全部使用已封存的 GPU 结果在本地 CPU 重放。每格取 8 条未知输出轨迹的均值，命中率按总命中 token 除以总输入 token，格间等权。逐请求绝对误差另列，避免正负抵消。详见 [29 格原始对照](cache-regression.csv)。Qwen 的 baseline 为 0.8.1，GLM 为先前已封存的整页、level 2、均匀抽样补丁。二者的对照版本不同。所有新增比较属于历史复验，不能重新宣称独立盲测或官方隐藏集成绩。

### Qwen

| 数据 | 原均值 / 最差，pp | 解析后均值 / 最差，pp | 解析后策略方向 | 核验输入序列 |
|---|---:|---:|---:|---:|
| W3 紧 | 1.627 / 2.634 | 1.723 / 2.754 | 4/6 | 3152 |
| W4 紧 | 3.722 / 4.809 | 3.878 / 4.847 | 6/6 | 3368 |
| W5 三档 | 2.581 / 5.796 | 2.617 / 5.649 | 8/18 | 6324 |

| W5 绝对误差，pp | LRU | SLRU | TLRU | priority | 策略方向 |
|---|---:|---:|---:|---:|---:|
| 紧 | 0.246 | 4.187 | 1.015 | 1.431 | 1/6 |
| 中 | 2.096 | 2.134 | 1.807 | 1.531 | 6/6 |
| 宽 | 3.049 | 4.496 | 3.769 | 5.649 | 1/6 |

W5 的 527 个不同请求按四策略、三档容量重复核验。中档策略顺序全部正确，紧档原生最优 SLRU、宽档原生最优 priority，仿真都选了 LRU。宽档三种非 priority 策略预测值在 82.139% 至 82.174% 之间，原生 priority 为 87.027%。当前不能据此自动选型。比赛的本地核查门槛为均值不超过 2 pp 且任一格不超过 5 pp，优秀均值不超过 1 pp，W5 未达标。

- 默认兼容路径的 12 份预测与历史哈希一致。保持新解析的容量、状态槽和调度设置，只关闭仿真里的 overlap，12 份也全部回到原哈希。开启 overlap 后，均值略差，最坏格略好，三组的成对正确数均不变。这次变化可以归因于模拟的启动、提交与扫描时序，无法据此判断服务端关闭 overlap 会更好。
- 固定真实执行边界后，W3、W4 各 16 份录制的已记录事件零差异，包括 6 次回撤。W5 的 48 份精简录制只核对了 6324 次入场，零差异。此路径保留原 Qwen `Ledger` 与事件协议，不能当作 GLM 全事件覆盖。
- 一个失败的对照验证了已知输入相同的重要性。把匿名回复强行按请求隔离后，W3MN 的 LRU 回放出现 25 次池状态差异，输入中存在 `21/m25` 与 `21/m26`、`21/m39` 与 `21/m40` 两对完全相同的提示。两套驱动均为温度 0，最终保留相同已知前缀下匿名续写可去重的假设，同时比较半页中所有已知块。随机采样、不同适配器或跨请求隔离键需要新的身份信息。

### GLM

| 组 | 真机命中率 % | 解析后 % | 绝对误差 pp |
|---|---:|---:|---:|
| forks 串行 | 79.934 | 78.952 | 0.982 |
| mixed 串行 | 79.682 | 79.909 | 0.227 |
| mixed 并发 | 79.682 | 79.909 | 0.227 |
| churn 串行 | 76.296 | 76.160 | 0.136 |
| churn 并发 | 76.296 | 76.160 | 0.136 |
| 短输出串行 | 6.070 | 6.070 | 0.000 |
| 短输出并发 | 0.000 | 22.924 | 22.924 |
| 长输出串行 | 0.000 | 2.276 | 2.276 |
| 长输出并发 | 5.054 | 12.533 | 7.479 |

9 组沿用 LRU、8 棵 Weka 树、156 次请求执行和 8,264,768 个输入 token。组间存在重复请求。采用独立探针标定的时间曲线，以及 1 到公开上限 96 或 512 的均匀分层抽样，未给预测器实际每请求上限、输出或发送时刻。先写完预测文件，再核验封存哈希、请求顺序、输入 ID 摘要和 GPU 结果。没有 GLM 其他三种策略的实机配对证据。

同一批数据的发行版整套旧配置平均误差为 24.011 pp，之前已封存的补丁为 3.821 pp。两者同时更换了多项设定，不能把降低的 20.190 pp 全算在某个缓存改动上。本次统一实现相对补丁的 1248 个请求与抽样组合没有一处命中数改变，平均仍为 3.821 pp，逐请求绝对偏差为 4.990 pp，组完成耗时平均绝对百分比误差为 5.307%。采样记录中的最小空闲状态位为 115/128。秒级采样无法排除短暂峰值，至少未观察到持续状态压力。真实紧状态池仍待补实机验证。

1. **短并发的首个错误命中在 352/m2。** 按真机发送时刻排序，117/m1 在 2.833 秒发出，352/m2 在 4.693 秒发出。8 条预测中 7 条顺序相反且 Full 和可恢复前缀都为 61,184，余下 1 条顺序正确且两者都为 0。真机命中为 0，预测均值为 53,536。单这一条就贡献 5.311 pp。既有独立事后诊断把真实输出代回后 18 条命中全部对齐。不要把该诊断混入未知输出评分。
2. **长并发还存在额外缺口。** 156/m5 实际命中 50,944，预测均值 6,336。上一轮 51,008 个输入加 192 个输出，最后已进 KV 的位置为 51,199，距 51,200 只差一个 token。已有事后诊断同时固定真实输出与发送时刻仍然漏掉这次复用。需要逐次核对 156/m4、117/m5、156/m5 的实际入场、批次、前缀锁、发布和驱逐。仅凭缓存用量无法判断哪一步先丢失。
3. **保留失败实验。** 开发时若把 lazy 的单 token 结束当成没有末段预填充，5 个预测值会变动，表面均值降到 3.760 pp。该行为漏掉最后一次可捐赠状态，已修正并加入回归，不采用该分数。

## 复现

在源码仓库根目录使用 Python 3.11 以上。请使用尚不存在的输出路径。默认 `simulate` 保持封存口径，加载解析结果后使用服务策略，显式传入 `--policies` 可扫四策略。GLM 配置检查与 Qwen 的计时文件分开。

```bash
python -m pip install .
agentx-sim resolve examples/cache/qwen-server.json --model-config examples/cache/qwen.json --profile src/sglang_simulator_agentx/data/profile.json -o qwen.json
agentx-sim simulate W2MP --profile qwen.json --policies lru slru tlru priority -o qwen-run.json
agentx-sim resolve examples/cache/glm-server.json --model-config examples/cache/glm.json -o glm-layout.json
python -m pytest -q test
python benchmark/verify_srt.py /path/to/qwen/python/sglang/srt /path/to/glm/python/sglang/srt
python benchmark/evaluate.py predict local/frozen
python benchmark/evaluate.py verify local/frozen
python benchmark/verify_boundaries.py
python benchmark/verify_configs.py local/auto
python benchmark/verify_configs.py local/no-overlap --disable-overlap
```

本地验证使用单进程，屏蔽 GPU，BLAS 和 OpenMP 线程上限设为 1，未改变 CPU 亲和性。158 项测试通过，另将 `test_cross_config_paths` 扩到每模型 128 个随机种子，256 组中四策略共享跳步与独立逐步路径的请求键、Full、状态命中、入场、结束、输出一致。该测试验证仿真内部一致性，不替代 GPU 对照。干净 Python 3.12 虚拟环境成功离线安装开发轮包，两个配置都可解析，安装后 Qwen W2MP 的 TLRU 单种子回放包含 91 个请求。核心未引入第三方运行依赖。

GLM GPU 配对的[脱敏实验包](../evaluation/h200-glm53/README.md)保留了[逐请求记录](../evaluation/h200-glm53/paired.csv)、计时标定、封存预测与评测脚本。运行 `python -I -B evaluation/h200-glm53/verify.py` 可核对[逐组汇总](cache-regression.csv)、[模型配置](../examples/cache/glm.json)和[服务配置](../examples/cache/glm-server.json)。[复现指南](../evaluation/h200-glm53/REPRODUCE.md)还提供历史补丁的隔离重算步骤。

下一轮最小实机验证应选择独立实例，只对首次分歧前后的短窗口记录调度步号、请求键、Full 与可恢复深度、批次成员、状态槽余量、锁与驱逐原因。对同一序列分别施加 KV 压力和状态压力。达到事件对齐后，再用新树验证未知输出下的命中与策略排序。现阶段不据此调整生产调度。
