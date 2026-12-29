# 原生 SGLang CPU 仿真 · P0.1 到 P0.3

2026-12-29 · [设计与验收范围](../README.md) · [逐格结果](matrix.csv) · [版本、配置、测试与哈希](checks.json) · [可复验事件](cases.json.gz) · [复跑入口](reproduce.sh)

**可以把指定版本的 SRT 作为调度与缓存的执行核心。** 同一组输入在第 641 个 token 分叉时，旧版裁掉了第 640 个 token 的状态，新版保留。切换上游版本，仿真器就执行了新规则。实验证明了两个固定提交的 Python 树路径。版本升级仍要验证配置、接口和后端。

**时钟有一处可以复现的判断缺口。** 正常流量中没有复现错误跳时。构造“仍有未提交结果、当前无运行行、没选到批”的状态才触发。补丁只改 Simulator。不能用这个问题解释已有真机偏差。

## 1. 本轮执行了什么

| 项目 | G | M |
|---|---|---|
| SGLang 提交 | [48602b7](https://github.com/sgl-project/sglang/tree/48602b700b00aab999a28a1925c8012bec4c604a) | [d220950](https://github.com/sgl-project/sglang/tree/d220950a76532e7a116dd59f5fc1c1e6023dbfb1) |
| 选中运行源文件的 Git blob 核验 | 7,614 | 8,200 |
| 原生路径、分页和本轮分叉试件 | 16 通过 | 17 通过 |
| 上游 CPU 容量、回收和准入测试 | 41 通过 | 43 通过 |
| Simulator 原有离线时钟测试 | 16 通过 | 16 通过 |
| 新增时钟分支测试 | 原版 2 过 2 败，修后 4 过 | 原版 2 过 2 败，修后 4 过 |

采用同一提交的 [BenchmarkRunner](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/benchmark/simulator/bench_runner.py) 和 [Simulator](https://github.com/sgl-project/sglang/tree/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/tools/sglang-simulator)，实际执行 Engine、Scheduler、前缀匹配、组批、分配与释放。仅使用元数据、合成 token、dummy 载入和查表前向。没有生成模型文本、加载大模型权重或运行 GPU 计算任务。本地旧仿真器只提供固定夹具及回归参考，不参与决策。

[run.py](run.py) 复用已有输入生成器和预测器配置。[observe.py](observe.py) 仅在实验进程记录选批、发射、提交及目标事件，不重复调用 match_prefix，不写树状态。[verify.py](verify.py) 区分参考应当稳定的用例和预期随版本改变的用例。补丁都落在临时 Simulator 副本，SRT 和共享安装未改。两套源码各有自己的适配上下文。

### P0.1 · 同源基线

| 生效项 | Qwen3.5-0.8B | GLM-5.3-Flash |
|---|---|---|
| 混合状态 | Full + GDN | Full 侧 DSA KV + KDA |
| 页、总 token、上下文 | 1、262144、262144 | 256、163840、98304 |
| 池与分配器 | 联合字节池，ChainAllocator，RequestTable | 分池，PagedTokenToKVPoolAllocator，HybridReqToTokenPool |
| 检查点级别与状态预算参数 | 常规 3、分叉 2，参数 41 | 2，128 |
| 默认 overlap 下状态策略 | extra_buffer | extra_buffer_lazy |
| 逻辑 TP → 模拟进程 TP | 1 → 1 | 4 → 1，显式 BF16 KV |

两版实测都是 UnifiedRadixCache 和 UnifiedTreeCore。固定 Python 后端，未加载 Rust 树。Qwen 联合池为 4,041,818,112 字节，初始 joint_available 为 327,334，状态区最大槽数为 206。参数 41 参与定容，不能据此断言只会占 41 个状态。GLM 的 TP 折叠不模拟四卡通信。

启动过程中发现以下差异。

- 两版原始 CPU 适配都把 Qwen 目标 attention backend 写成 torch_native，原生 page-major 校验拒绝启动。[G](layout-g.patch) 和 [M](layout-m.patch) 的改动只在显式指定 unified memory 和 attention backend 时保留布局元数据。原生校验仍生效，前向仍由 Simulator 替代。Qwen 这条配置需要这项适配。
- M 配合机器上旧的 sgl_kernel Python 包装层缺少 mamba_chunk_scan_combined_cpu。复跑入口优先加载对应提交的包装层。历史 G 六请求格使用已有 check_runner，仍与复跑入口的参考输出逐项相同。模型注册期间其他模型仍有可选算子导入警告，未据此宣称全模型兼容。
- [GLM 配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) 之外还需要处理器与分词器元数据。此环境的 auto 将 KV 解析为 FP8，日志为 0.92 GB，显式 BF16 后为 1.78 GB。正式格均固定 BF16 以贴近已有部署记录。这是手工确认的配置，没有实现自动发现任意部署。

两版六请求都复用 2,560 / 5,376 个输入 token（47.6190%），逐条为 0、0、512、1,024、512、512。Qwen 执行 21 步，最后一条新增 192 再新增 64。GLM 执行 20 步，最后一条直接新增 256。相同命中率下，查表虚拟完成时间分别为 3.022626069 和 3.017627156 秒。成本预测必须使用执行后的真实批次形状。

| Qwen 压力夹具 | 每版请求 | 命中 token | 每版前向 | 每版 Full 与状态释放事件之和 |
|---|---:|---:|---:|---:|
| 等长 LRU | 16 | 208896 | 350 | 492 |
| 等长 SLRU | 16 | 262144 | 337 | 499 |
| 等长 TLRU | 16 | 208896 | 350 | 491 |
| 等长 priority | 16 | 307200 | 322 | 453 |
| 混长 LRU | 17 | 315392 | 329 | 433 |
| 混长 SLRU | 17 | 303104 | 332 | 439 |
| 混长 TLRU | 17 | 274432 | 339 | 453 |
| 混长 priority | 17 | 303104 | 332 | 439 |

两版共 16 格。每版 132 请求、2,691 次前向、3,699 个组件释放事件。逐格核对请求 ID、输入/输出、到达、最终命中、纳秒级结束时间、批形状、成本和释放序列。节点 ID 只允许全程一个固定偏移量，释放种类、单位、顺序要完全一致。旧参考见[压力夹具](../../bridge/README.md)。同一组各策略的请求键和内容相同，历史发送时刻按各自计划冻结。可用于回归，不用于策略排名或比赛盲测。

### P0.2 · 检查上游规则是否真的改变结果

1. [直接组件试件](test_fork.py) 复用上游的 _build_unified_chain，路径状态上限为 1。中间分叉没有状态。G 只留下节点 4，M 留下 1 和 4。对应[新规则](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L525-L575)和[上游测试](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/test/registered/unit/mem_cache/test_mamba_path_state_cap.py#L280-L305)。版本标签只用于测试断言。
2. 原生 Engine 走五个请求，输入长度 1024、1024、512、1536、1024。前四条命中均为 0、0、0、1024。控制组在 640 处对齐分叉，末请求两版都命中 640。多共享一个 token 才形成 641 处无状态分叉。
3. **第一处观测分歧是虚拟时间 3.005001 秒的路径裁剪**。裁剪前路径、分支数、状态和锁相同，1024 深度的锁在两版均保留。裁剪后 G 删除 640 状态，M 保护它。探测请求的 Full 前缀结构仍在，G 恢复 0，M 恢复 640。总前向从 8 降到 7。该试件刻意采用路径上限 1，不能外推为所有请求都受益。
4. GLM 页长 256。384 的重复提示命中 256，640 的重复提示命中 512。511 长度的请求分配到页尾后，第一次 decode 用完旧页，下一次才开新页。8 次发射时已占页数为 2、2、3、3、3、3、4、5。两版核对槽位偏移与页关系。真实 GPU 的分配内核、物理地址及释放集合尚未做差分。
5. 上游测试覆盖状态槽独立短缺、回收不足时延后准入、锁保护、共享字节核算、尾页和延迟释放。部分测试使用上游假组件。不能替代实际 GPU 枯竭、回撤和失败准入的端到端验证。

### P0.3 · overlap 的时钟边界

[原生事件循环](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/python/sglang/srt/managers/scheduler.py#L2583-L2646) 可以先发下一批再提交上一批，也能提前提交。两个版本的待处理结果保存在 [inflight_steps](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/python/sglang/srt/managers/scheduler.py#L7700-L7707)。[Simulator 的空闲判断](https://github.com/sgl-project/sglang/blob/d220950a76532e7a116dd59f5fc1c1e6023dbfb1/tools/sglang-simulator/src/sglang_simulator/simulation/sglang/scheduler.py#L743-L801) 仍查旧 result_queue，另一个等待分支直接推进时钟。

每步 5 ms，五条请求分别在 0、10、20、30、40 秒到达，固定输出 1、2、3、1、1。两版实测数据如下。

| 用例 | 仍有上一批待提交时发射的次数 | 到达队列后至结束，毫秒 |
|---|---:|---|
| Qwen 原时钟，overlap 开 | 3 | 5、10、15、5、5 |
| Qwen 关闭 overlap，默认改为 no_buffer | 0 | 相同 |
| Qwen 关闭 overlap，显式保留 extra_buffer | 0 | 相同 |
| Qwen 加时钟保护，overlap 开 | 3 | 相同 |
| Qwen 提前提交预填充 | 1 | 相同，5 次提前提交均被实际观察到 |
| GLM 加时钟保护，overlap 开 | 3 | 相同 |

- 第一条在 0.005 秒完成。后四条经过现有空闲分发逻辑，入队比计划到达晚 1 微秒。应当把这个差值列入派发延迟，不能再算一次 forward。
- 默认 Qwen 时钟用例每版观察到 8 次在途选批，未选到新批的同时仍有运行行。压力用例每版另有 2,691 次在途选批，选批自身的时钟增量均为零。所有带探针的发射按顺序匹配相同请求键的提交，模拟 ready_at 和实际提交时间一致。未插桩的六请求基线只核对请求和形状。
- [受控分支测试](test_clock.py) 复用原生 Scheduler 方法与 InflightSteps，注入一个待提交占位和空选批。未来有请求时误跳到 10.000001 秒，已有等待行时误加 0.005 秒。此处是人工构造状态，未证实常规服务一定能到达该组合。[补丁](clock.patch) 在两条空闲推进分支之前检查原生待提交数，只在旧接口回退到 result_queue。选到新批仍正常记账，结果同步负责推进到 ready_at。原有两组时钟测试仍通过。
- 未覆盖 PP 多微批、PD 传输、投机、语法屏障和实际异步硬件事件。为本轮条件保留保护补丁，不把它当作已合入上游的修复。

## 2. 资源隔离与实际成本

串行、低优先级、线程库单线程、禁止 SGLang 自动 NUMA 与 CPU 绑定。各格独立 OFFLINE 进程，纯 CPU 仿真仍有调度器、分词相关子进程和启动成本。以下均为一次运行的墙钟时间，包含冷启动与关闭。不是每请求延迟。

| M 用例 | 常规 CPU 进程 | 限制设备和配额后 | 限额下 CPU 时间 |
|---|---:|---:|---:|
| Qwen 混长 LRU | 48.72 s | 134.50 s | 143.50 CPU s |
| GLM 五请求时钟 | 33.98 s | 49.56 s | 62.87 CPU s |

Qwen 隔离组还使用时钟保护与独立的进程环境，单次对照不能把全部成本差异归给配额。两组隔离复测的请求、步骤、运行信息之后的事件均与各自参考一致。

1. **CUDA 掩码不等同于设备隔离。** 早期只设 CUDA_VISIBLE_DEVICES 为空。采样中的 22 个缺失值来自已退出的子进程，981 个活进程样本掩码均为空。另在两版提前提交和分页四格跟踪到各 112 次成功打开 NVIDIA 设备文件，设置 PYTORCH_NVML_BASED_CUDA_CHECK 仍有此现象。文件打开次数不表示执行了 GPU 计算。主机的 GPU7 管理查询曾返回错误，不能用单次进程列表证明前序全程没有上下文。未重置或操作任何 GPU。
2. **隔离对照通过。** 另用 systemd 的临时 PrivateDevices 进程执行 M 的两次复测、G/M 两次固定缓冲对照。启动时无 NVIDIA 设备节点，cgroup 核验 cpu.max 为 150000/100000、内存上限 12 GiB、任务数上限 256、OOM kill 为 0。CPU 配额覆盖整个进程组，没有专门预留 CPU 核。
3. **短暂亲和性改变有独立来源。** 完整进程组 133 次采样中，2 次发现 Python 启动阶段的亲和性短暂改变。单独跟踪空 Python 为 0 次 sched_setaffinity，仅 import torch 就触发 130 次，含 128 个单核掩码，结束时恢复原集合。这能独立复现同类现象，不能据此逐次归因。原生调度器运行时探针读到 128 个可用逻辑 CPU。共享生产机应优先使用运维分配的 CPU 工作池或专用离线机，避免自行绑核。
4. **成本口径。** 早期 32 格未跟踪系统调用的墙钟为 32.66–50.18 秒。GNU time 的 maxrss_kib 是单进程峰值口径，不是整组内存。另对含改名后 Scheduler 的完整进程组采样，已观测 PSS 合计最高约 7.21 GiB。只有部分格有全组采样，空白表示未测。建议让原生 CPU 进程按整条轨迹或候选配置复核，不为单个请求重启，也不在生产调度热路径上调用。

## 3. 复验

**本地，无 GPU 依赖。** 在本目录运行 `python -I -B verify.py`。仅用标准库读取压缩事件和相邻的 [native.json](../../bridge/native.json)、[pressure.json.gz](../../bridge/pressure.json.gz)。归档保留 40 格，含对照与重复，合计 402 次请求执行、5,942 次前向、0 次查表缺项。重复请求不是独立样本。checks.json 给出每格原始文件哈希、测试结果和排除的尝试。分叉试跑 2/3 版每格缺 2–3 个中间形状，扩充输入形状表后全部重跑，未把零成本回退计入结论。

**Linux 重跑。** 需要两个干净的上游 checkout、SGLang 与 Simulator 兼容的已有 Linux Python 环境、GNU patch、timeout，以及两份本地模型元数据。使用 Python 3.11.18、torch 2.15.0+cu134、transformers 5.19.0、pytest 9.2.0。模型 config.json 的 SHA-256 见 checks.json。GLM 同时准备 processor_config.json、generation_config.json、tokenizer_config.json 和 tokenizer.json。无需提供权重。无需覆盖上游安装。测试工具有一处端口选择假设 CUDA 掩码非空，脚本为测试工具在私有副本加入空值处理。

在独立 CPU 机直接运行以下命令，五个参数依次为两个 checkout、两个模型目录、一个尚不存在的结果目录。`PYTHON` 可指向虚拟环境 Python 的绝对路径。本仓库将原始 checks.json 中的 `bridge/` 三份输入置于 [fixtures](fixtures)，将 `native/bridge/` 的生成器与核验参考放在 [bridge](../../bridge)。原始文件摘要不变。

```bash
bash reproduce.sh "$SGLANG_G" "$SGLANG_M" "$QWEN_DIR" "$GLM_DIR" "$OUT"
```

共享 GPU 节点可以使用已获分配的无 GPU 容器或具备相应权限的临时隔离作业。下例所有参数使用绝对路径。在没有 NVIDIA 设备的环境中脚本额外复跑 M 的两个隔离对照。已验证本轮分步命令、补丁精确应用、脚本语法和归档复验，未再用合并脚本从零完整跑第二遍。

```bash
systemd-run --wait --pipe --collect --quiet \
  -p PrivateDevices=yes -p NoNewPrivileges=yes -p Nice=17 \
  -p CPUQuota=150% -p MemoryMax=12G -p TasksMax=256 \
  --setenv=PYTHON="$PYTHON" /bin/bash "$PWD/reproduce.sh" \
  "$SGLANG_G" "$SGLANG_M" "$QWEN_DIR" "$GLM_DIR" "$OUT"
```

离线核验器另做了八次内存内破坏性对照。修改命中量、待提交时跳时、查表缺项、页边界、释放顺序、提交时刻、树后端或提前提交标记均被拒绝。原始归档保持不变。

## 4. 结论的边界

- 本轮使用公开的固定合成输出预算验证执行路径。没有把真实 Weka 回复长度注入预测器，也没有执行未知停止盲测。结果不能证明对新流量的命中率误差、策略排序、P99 或吞吐，更不能代表魔搭隐藏集成绩。
- 能跟随的是实际执行到的 SRT 代码。目标版本、真实后端、池布局、状态预算、分支和输入事件必须一致。提交升级需要独立进程、运行时配置对比、默认行为与预期变化各一套测试。旧进程不会自动热升级。当前两版的布局适配不会被无条件应用到未来提交。
- 进入真实部署前，优先在有匹配扩展的环境复验 Rust 树、对齐真机 GPU 页分配与状态释放，然后接入 P0.4 的请求依赖和私有停止。成本预测与策略研究继续独立于执行核心。本次不扩展路由和调度器。
