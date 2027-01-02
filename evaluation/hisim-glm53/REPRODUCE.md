# 复验 GLM-5.3-Flash 的 HiSim 对照

[实验结果](README.md) · [旧真机协议](../h200-glm53/PROTOCOL.md) · [计划生成](plans.py) · [核验脚本](verify.py)

## 离线复算

从仓库根目录使用 Python 3.11 或 3.12 标准库。第一条复验独立引擎的历史预测，第二条检查 HiSim 归档与两套引擎的配对结果。无需权重、GPU、联网或安装 SGLang。

```sh
python -I -B evaluation/h200-glm53/verify.py
python -I -B evaluation/hisim-glm53/verify.py
```

第二条重建输入计划、核对哈希、检查放行依赖、实际输出长度及缓存配置。脚本从 [runs.json.gz](runs.json.gz) 中读取 27 个进程的事件，核验 171 次冷缓存回放，重算 [summary.csv](summary.csv) 和 [requests.csv](requests.csv) 的所有字段。它还会在本地重跑独立引擎的已知上限对照。离线复算读取已封存的 HiSim 事件，重新执行上游引擎需要另备 Linux 环境。

每个进程的记录含原始事件文本、归档时的清空次数和最后一轮原生命中率。事件键由场景、抽样编号和计划内下标组成。命中量取自原生请求完成时的 `cached_tokens`。每个进程末轮另外核对过原生 `final_device_hit_len` 和 `prefix_cache_reused_ratio`。归档保留配置摘要，不含模型、容器日志或原始对话。

| 结果列 | 定义 |
|---|---|
| gpu / his / own | 真机、标定时钟的 HiSim、独立 CPU 引擎。逐请求表为 token 数，场景表为百分比 |
| debug | HiSim 默认 linear，每步 10 ms |
| mid / fixed | 场景上限取半、旧客户端逐请求合成上限 |
| abs / l1 / exact | 场景命中率绝对差、逐请求绝对差之和除以总输入量、逐条命中量一致数。前两项单位为百分点 |

## 生成三种计划

以下命令只读取匿名轨迹、公开长度预算和独立探针。目标文件需不存在。三种计划保持同一批输入和受控放行规则。

```sh
python -I -B evaluation/hisim-glm53/plans.py sampled sampled.json
python -I -B evaluation/hisim-glm53/plans.py fixed fixed.json
python -I -B evaluation/hisim-glm53/plans.py weka weka.json
```

- `sampled` 对每个请求使用 32027–32034 八个种子的均匀分层抽样。长组上限 512，其余 96。编号 0–7 取八次样本，编号 8 表示上限取半。两套引擎共享抽样长度。先对每条请求的命中量取八次平均，再计算场景比率。
- `fixed` 编号 0 来自[旧客户端](../h200-glm53/client.py)的合成上限，按 16、48、32、96、24、64 循环，长组按 192、384、256、512、128、320 循环。本批真机全部达到上限。评分端核对这一条件。
- `weka` 编号 0 读取 [Weka 录制长度](../kimi-weka/inputs/recorded.lengths.json.gz)。它只替换输出预算，未恢复跨树绝对时间。旧短组和长组在此模式下具有相同输入与预算，不能作为两组独立证据。此计划没有匹配的 GLM 真机计分。这里选取的请求均为正长度且满足上下文限制。脚本在零长度或超长时报告请求键并停止。

## 重新运行原生引擎

保留实验时的 [driver.py](driver.py) 和 [blocks.py](blocks.py) 以便字节核对。需要 Linux、可用的 CPU 版 [SGLang Simulator 48602b70](https://github.com/sgl-project/sglang/tree/48602b700b00aab999a28a1925c8012bec4c604a/tools/sglang-simulator)、对应 Rust TreeCore 和自备的 GLM-5.3-Flash 模型配置。驱动在启动前比对[六个上游文件](upstream.json)。模型配置文件的 SHA-256 为 `bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`。运行时使用 dummy 权重，不执行真实的 KDA 数值计算。

在无 GPU、断网的独立容器中将上游源码挂到 `/sgl-workspace/sglang`，安装其运行时依赖。将驱动、blocks.py 和选定的单个计划放到 `/work`，计划命名为 `plan.json`。模型配置放在 `/work/model/config.json`，结果写入可写的 `/work/results`。以下例子使用 sampled 计划。

```sh
cd /work
mkdir -p results
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void SGLANG_USE_CPU_ENGINE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AISIM_DATA_OFFLINE=1
export SGLANG_AUTO_NUMA_BIND=0 SGLANG_SET_CPU_AFFINITY=0
export SGLANG_RUST_BUILD_MODE=never SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="/sgl-workspace/sglang/tools/sglang-simulator/src:/sgl-workspace/sglang:/work:$PYTHONPATH"
python -B driver.py cal-short-parallel cal short-parallel 012345678
python -B driver.py debug-short-parallel debug short-parallel 012345678
```

遍历 [plans.py](plans.py) 中九个场景，每个场景在 sampled 计划下各运行 cal 和 debug 九次，再换 fixed 计划运行一次，例如 `python -B driver.py cap-short-parallel cal short-parallel 0`。共 9 × (9 + 9 + 1) = 171 轮。每次调用使用新的结果目录名。驱动在 ReqDispatcher 外层控制放行，记录原生请求完成事件，沿用调度器、分页、缓存匹配与逐出逻辑。串行按轮交错，前序完成后等 10 ms。并发首请求间隔 30 ms，同一会话前轮完成后等 10 ms。

服务配置为 TP4、BF16 KV、163,840 个 KV 位置、256 页长、128 个状态槽、extra_buffer_lazy、level 2、跟踪间隔 256、分块 4,096、并发上限 2、上下文 98,304、FCFS、LRU、overlap，无 HiCache。实际运行检查 RustUnifiedTreeCore。cal 使用[独立探针](../h200-glm53/calibration.jsonl)的三档解码中位数 5.455857 ms 作为每步基准，按 65,536 输入耗时扣除 16 个分块基准开销得到每个扩展 token 0.039044 ms。忽略 CPU 开销。独立引擎使用同源分段曲线，时钟模型不同。
