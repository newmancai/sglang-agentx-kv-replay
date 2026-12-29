# 复现 H200 对账

在仓库根目录执行。建议使用 CPython 3.12，保留断言。默认流程只读仓库，单进程串行复核，不需要 CUDA、模型权重、SGLang 安装或在线服务。没有 CPU 绑核操作。

## 1. 当前开发版与封存记录

```sh
python -I -B evaluation/h200-glm53/verify.py
python -I -B evaluation/h200-glm53/test_pairing.py -v
```

第一条命令先用公开输入、服务配置、统一预算和独立时间标定生成预测。预测文件关闭后，才核查发布摘要、四阶段封存记录、历史请求与得分。校验范围如下。

- 460 条请求行、101 行事前预测得分。检查完整结束标记、唯一请求键、前序依赖、实际输入摘要、长度和缓存计数。
- 开发版重算最终 9 组，156 次回放，8,264,768 个输入 token。用 [final.csv](final.csv) 和[跨配置回归表](../../docs/cache-regression.csv)交叉核对。
- 对照 8 个种子每次预测的输出数和命中数，共 1,248 个组合。重算平均误差 3.821 pp，最大 22.924 pp，逐请求绝对偏差 4.990 pp，整组耗时 MAPE 5.307%。

第二条命令运行配对测试，包括重建所有 460 个客户端请求体并校验输入摘要与限额，拒绝重复、缺失、封存错误、依赖时刻错误等异常。测试不向服务发请求。

也可将预测和验证放在两个独立进程。输出路径必须尚不存在，父目录需已存在。第二条命令对预测结果和封存结果逐项比较，适用于复核本版本。

```sh
python -I -B evaluation/h200-glm53/verify.py --predict h200-prediction.json
python -I -B evaluation/h200-glm53/verify.py --score h200-prediction.json
```

## 2. 重建 0.8.1 与历史补丁

本项需要 Git 在临时目录中应用补丁。复算所需的 [0.8.1 源码快照](frozen/base-0.8.1.zip) 随本项目分发，包含基线提交 `30b9cef` 的 `src/`、`test/test_cache.py`、许可与来源说明。脚本先根据本目录的 `SHA256SUMS` 核对快照。下载完整源码包并解压后即可离线复算，无需访问原仓库。

```sh
python -I -B evaluation/h200-glm53/history.py
```

脚本为每次实验解压同一份基线，在独立临时目录逐一运行原版、`checkpoint-grid`、`hybrid-level2`、`hybrid-pages`。三个补丁都针对原始基线，不能互相叠加。脚本不切换分支、不修改仓库文件、不上传数据。请保留补丁及封存资料的原始行尾。

| 实现 | 事前封存种子轨迹数 |
|---|---:|
| 0.8.1 | 320 |
| 检查点网格 | 184 |
| 第二级发布 | 56 |
| 整页和锁 | 121 |

共 681 条。比较每份输入计划、各次抽样的事件和计数，不要求重跑时 CPU 墙钟开销相同。最后用整页版本复算 460 条对账与全部 241 行评分，包括单独标注的事后诊断。最终九组的均匀抽样耗时 MAPE 为 5.305%，开发版为 5.307%。

历史清单保留原始预测、标定、补丁及当时脚本的摘要。发布版将只适用于原集群的脚本替换为本地入口。核验器跳过原脚本摘要，逐一检查封存的预测、标定和补丁。发布版脚本由本目录的 [SHA256SUMS](SHA256SUMS) 校验。参考 JSONL 为白名单字段导出，保留了原试次引用的预测摘要。

## 3. 数据与版本边界

- [输入](../inputs)为已公开的匿名 Weka 投影。每个输入块含 64 个 token，实际 GLM 部署的页长是 256。输入构造和依赖重建在 [forecast.py](forecast.py)，时钟和场景口径见[协议](PROTOCOL.md)。
- [compare.py](compare.py) 检查请求与结束记录。[review.py](review.py) 重算分组和逐请求指标。[postmortem.py](postmortem.py) 的 `replay` 只在诊断阶段使用真实生成数。
- 参考记录中的 `sent`、`end`、`due`、`sampled_ns`、`span_ns` 均为相对纳秒。服务端报告的排队及各阶段延迟单位为秒。传输的 ID 摘要按小端 uint32 序列计算，服务端仅返回输入长度及命中计数。
- 真机请求使用合成 ID，保留 EOS。逐条输出限制只由采集客户端使用。重复轮次和合成组独立归档。不能拼接失败试次，也不能将实际输出或发送时刻交给盲测预测器。

## 4. 可选的 H200 重新采集

**仅适用于自己独占、允许清缓存的实验实例。** 客户端每组会清空一次服务缓存，标定每条清空一次。它只连接本机回环端口，需要显式传入 `--exclusive` 和端口。离线核验与测试不会启动或调用它来访问服务器。

原实验使用 SGLang 1.0.1、GLM-5.3-Flash、四卡 TP4、FP8 权重、BF16 KV、文本模式、FCFS、LRU、overlap 和两个运行槽。参考部署关闭自动绑核和 NUMA 绑定，限制 OpenMP 及 BLAS 线程，使用本地模型并关闭远程下载。完整配置见 [glm-server.json](../../examples/cache/glm-server.json)，模型字段见 [glm.json](../../examples/cache/glm.json)。异构环境需先核对 KDA、分页和状态容量。

以下为独占环境中的示例，使用自选回环端口与本地模型目录。客户端与服务位于同一网络命名空间。请先核查四卡均已分配给此实例。

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SGLANG_AUTO_NUMA_BIND=0 SGLANG_SET_CPU_AFFINITY=0 HF_HUB_OFFLINE=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
python -m sglang.launch_server --model-path "${MODEL_DIR:?}" --served-model-name glm-5.3-flash \
  --host 127.0.0.1 --port "${PORT:?}" --tp-size 4 --context-length 98304 \
  --max-running-requests 2 --max-total-tokens 163840 --mem-fraction-static 0.82 \
  --max-mamba-cache-size 128 --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 2 \
  --disable-multimodal --kv-cache-dtype bfloat16 --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang --enable-cache-report --enable-metrics
```

在另一终端指定同一端口并等待服务就绪。客户端先校验配置，然后按冻结的输入和依赖发起请求。下面各命令单独写入新的文件。

```bash
mkdir h200-new
for stage in calibration A B repeat C D-short D-long; do
  python -I -B evaluation/h200-glm53/client.py "$stage" "h200-new/$stage.jsonl" \
    --port "${PORT:?}" --exclusive || exit 1
done
```

新采集文件属于独立复测，不得覆盖 [reference](reference) 或替换已封存分数。下列命令对新的六批试次使用原先冻结的预测，检查配置、各试次完整性、输入摘要和时序，把 460 条逐请求记录与 101 行事前方法得分写入全新目录 `h200-new/rescored`。新标定仅供单独比较，不会混入原预测。

```sh
python -I -B evaluation/h200-glm53/verify.py --rescore h200-new
```

本次发布重算了已有证据并离线验证客户端。未在新环境重跑四卡实验。
