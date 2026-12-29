# 与原生 SGLang Simulator 核对执行顺序

这个检查隔离了两件事。把同一份成本表交给两个执行器，先比较缓存命中和时钟，再从一次原生执行的边界还原内部状态。它不计入 Weka 留出精度，没有评估真实硬件速度。

## 六个短请求的基础检查

安装本项目后，在源码包根目录把 `benchmark` 加到模块搜索路径。此步骤只需 CPU 和标准库。

```sh
PYTHONPATH=benchmark python bridge/verify.py
```

[核验器](verify.py) 先推演请求，再打开[合成参考](native.json)。表有 284 种合法形状，原生实际 21 次 forward 全部精确查表，0 次缺项。6 个请求共 5,376 个输入 token，输出固定每条 5 个。逐条抵扣为 0、0、512、1,024、512、512，合计 47.6190%。原生虚拟时间 3.022626069 秒。前两条结束时间完全一致，其余四条晚 1 微秒，等于各自从给定到达到原生入队的间隔。每次 forward 的查表耗时相同。

末条请求重复第三条的 768-token 输入。Full KV 命中 767，联合恢复到 512。在 704 发布中间状态，先预填充 192 个，再补 64 个。用 18 条排队、入场与排空动作及一次初始相位重建 6 次入场、7 段预填充、9 个启动快照、9 个缓存池快照、13 条状态、6 条释放和一次等待刷新。所有记录按相对步号与顺序对齐。9 个有记录的启动快照包括解码批次变化，连续解码其余各步由 21 条迭代记录检查。本样本没有回撤或回收。

## 在兼容的上游环境复跑

使用本地模型配置和单独的 [SGLang 源码树](https://github.com/sgl-project/sglang)，安装兼容的 SRT、SGLang Simulator 和本 wheel。环境变量 `SGLANG_ROOT` 为源码根目录，`MODEL` 为本地 Qwen3.5-0.8B 模型目录。不要使用正在服务的进程。运行以下命令前确保目标文件和输出目录均不存在。

```sh
export PYTHONPATH="$PWD/benchmark:$SGLANG_ROOT"
python bridge/prepare.py
CUDA_VISIBLE_DEVICES="" python bridge/check_runner.py "$MODEL" bridge/synthetic.json native-run --unified-metadata
python bridge/verify.py native-run
```

[测试驱动](check_runner.py) 走 [SGLangBenchmarkRunner](https://github.com/sgl-project/sglang/blob/main/benchmark/simulator/bench_runner.py) 的 OFFLINE CPU 路径，dummy 权重，元数据目标是混合 L3、页长 1、4,096 分块、统一池 4,041,818,112 B、双运行位、优先级 FCFS 与 LRU。没有驱动常驻服务或调用真实 GPU 计算。真实输入只用测试脚本生成的重复整数。测试把客户发送和服务端 CPU 开销设为零，便于分离时间表与调度。常规留出测量保留这些开销。

实验机首次按原生默认设置启动，兼容层把注意力改成 `torch_native`，在 page-major 统一池配置校验处退出。第二次使用 `--unified-metadata`，仅本测试进程把兼容层的三项目标注意力名称指定为 `triton`，保留 CPU 引擎并隐藏 GPU。上游源码、安装目录和服务均未改动。若上游已允许该配置，先不用此开关。核验器会拒绝缺项回退。对重新运行的目录核对查表、逐请求抵扣和完成时间。原记录另外用了只读探针，离线快照还可核对内部状态。重新运行目录无需探针。

本次启动到退出墙钟 29.59 秒，最大常驻集 5,459,996 KiB，含引擎初始化。它与轻量 CPU 仿真器的内层循环口径不同，不作倍数比较。实验环境的源码 SHA-256 如下。

| 文件 | 摘要 |
| --- | --- |
| benchmark/simulator/bench_runner.py | `4eebe97b4cec442f0dce02628224e786546d64d7b6c2c791c474bed2b64d1b48` |
| sglang_simulator/compat.py | `51f833544c270dee5c8440488f80110490779fb713674c5ecc3f6a4b58086310` |
| sglang_simulator/time_predictor/replay.py | `c282839b21e3d2bd98d5ecfb4ab203dd8ce4d44845001d6962e447535d5cf636` |
| check_runner.py 短请求版 | `25d3c0d7a350720d81415a5d4a844d49b012617ff99aed6ff24f00082ec6f609` |
| synthetic.json 末尾加一个 LF | `a922e004ab161f70ea71b718a9480f43053afc90c9f4112a2807e5b487335871` |
| 原始实验归档，未打包 | `806b32dd9db5b3354942ca77c629b0ec8eacce7907fb9e2cf21ada02e7c69ab6` |

## 在混合池中制造回收压力

[合成器](pressure.py) 让 4 条或 5 条链从不同时间起跑。每次同链请求在本分支上轮结束后再等待指定的工具间隔。混合池、页和运行位与上述配置一致。每个提示词是 4,096 的整数倍，单块 5 ms，每次解码 1 ms，去掉通信开销。等长组每个回复 5 个 token。混长组先在轻量仿真器中按既定分位生成 1 到 32 个 token 的样本，再给原生 OFFLINE 执行器相同的停止数和请求时间表。每种策略单独从空池运行。

这样做检查的是在相同输入和成本下，提议的多轮时间表能否在原生执行器中逐项复现。原生这一侧先收到了时间表和停止数，无法用来证明未知长度预测，也不测设备速度。混长组第一次不一致，修正记录见下节。

| 样本 | 策略 | 单策略输入 token | 实际命中率 | 成批前向次数 | 组件回收次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 条等长回复 | LRU | 1,495,040 | 13.9726% | 350 | 492 |
| 同上 | SLRU | 1,495,040 | 17.5342% | 337 | 499 |
| 同上 | TLRU | 1,495,040 | 13.9726% | 350 | 491 |
| 同上 | Priority | 1,495,040 | 20.5479% | 322 | 453 |
| 17 条混长回复 | LRU | 1,429,504 | 22.0630% | 329 | 433 |
| 同上 | SLRU | 1,429,504 | 21.2034% | 332 | 439 |
| 同上 | TLRU | 1,429,504 | 19.1977% | 339 | 453 |
| 同上 | Priority | 1,429,504 | 21.2034% | 332 | 439 |

[离线核验](verify_pressure.py)只给测试进程加临时计数器。在本地推演后再读[合成参考](pressure.json.gz)，两组共 132 条的入参、停止数、发送时刻和命中均一致，结束时间误差最大 1 微秒。2,691 次 forward 的有序请求形状（新增长度、历史深度）逐步相同，原生时间表 0 次缺项。3,699 个回收组件逐项核对组件类型、单位数和节点相对编号。一次叶子逐出可以产生两条组件回收记录。此处不据此推断绝对节点号和每次回收的墙钟时刻。

```sh
PYTHONPATH=benchmark python bridge/verify_pressure.py
```

### 为什么相同计时表也曾错过 17 个请求

第一次混长核对用上一版重叠模型。以 LRU 的第 49 步为例，`00` 到第 2 个 token 停止，`20` 仍需生成到 32。原生已经让 `20` 独自向前解码一步，才处理 `00` 的结束。过早释放使下一条 `40` 在 326 ms 结束，原生要到 327 ms。随后扫描边界差 1 ms，321.25 ms 到达的 `01` 没赶上扫描，`10` 插到了它的前面。之后最远错位 378 ms。四策略一共 17/68 条命中错误。此前正确的固定 5-token 用例没有暴露这种不同步停止。

修正后先锁死第一次原生执行的同一份外部时间表。68 条命中和 1,690 次回收全部一致。然后从头推演客户端，四策略各有 11 条请求改变发送时间。重新跑四次原生得到上表混长组，68 条命中和 1,764 次回收也一致。两次回收总数不同，均保留。第一步消除重算到达表的混淆，第二步检查修正后的自洽性。

### 用独立进程复跑压力测试

延用上述环境。为任一组生成新的计划和结果，切换至等长时去掉 `--mixed`，最后一行改成 `--case equal`。为两次试验指定不同的目录。复跑只要 SRT 报告请求和迭代记录即可，未加载观测模块则打印的回收核对数为零。

```sh
mkdir pressure-run
python bridge/pressure.py --mixed pressure-run/plan.json
for p in lru slru tlru priority
do
  CUDA_VISIBLE_DEVICES="" python bridge/check_runner.py "$MODEL" "pressure-run/$p.json" "pressure-run/$p" --unified-metadata --workload pressure-run/plan.json --policy "$p"
done
python bridge/verify_pressure.py --case mixed --root pressure-run
```

| 原始实验或输入 | SHA-256 |
| --- | --- |
| check_runner.py 等长版 | `d255d0f14b5d68e7bb60393fac75308c1c51447703ce0d5f553ca1248b683222` |
| check_runner.py 当前版，增加混长支持 | `a7987373e87b4debc8301c17a315c0ce634e16613fc42aa792d623c76f27e172` |
| 等长原始记录 | `451c95b441d01ee3a7d27d5edeb972a8243114ee93607cc750ad3c82b9af9ee3` |
| 混长首次记录 | `314e608991fc40128042a16c1adf4c1efd541b20a0d92533e29b3ef153122d7b` |
| 混长重新生成时间表后的记录 | `829f2fa38b3c71b8dabdda2480768c87a23407fe75132a46ccc7a63e51cd5d68` |
| 两个最终用例的核验子集 | `70d8d905c94c1ee0fa1a3c7246053503a004130cdf79075399d269c35c15b6e5` |

等长版在短请求版上增加了策略和形状输入。当前版保留两个旧入口。公开复核材料只包含最终的合成计数。原始归档不进入安装包。

