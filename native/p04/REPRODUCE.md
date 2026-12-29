# 复验入口

在本目录执行。原生实验逐格启动，离线复验只用 Python 3.11 或 3.12 标准库。

```bash
python -I -B verify.py
python -I -B test_replay.py -v
```

[verify.py](verify.py) 对照两轮配对，保留预期反例。对 Weka、32/512、忽略 EOS、回撤以及录制历史检查提交计数和时钟。断言不可用时拒绝启动。[test_replay.py](test_replay.py) 独立展开原始输入和日历，并故意改变缓存索引、事件顺序、终态与不可见标签。`fixtures.zip` 内含旧项目复用模块、两个 Simulator 适配补丁、W5S1 公开投影、已冻结开发先验和合成录制输入。无模型、二进制扩展、私有地址和 W5 的生成标签。见 [NOTICE](NOTICE)。

## Linux 原生环境

实测 Python 3.11.18、torch 2.15.0+cu134、transformers 5.19.0、sglang-kernel 0.4.12、g++ 11.4、Rust 1.91.1。既有虚拟环境需具备 SGLang、同提交 Simulator 及 benchmark 的运行依赖。令 `SRC` 为 [d220950](https://github.com/sgl-project/sglang/tree/d220950a76532e7a116dd59f5fc1c1e6023dbfb1) 的私人、干净 Git 工作副本，`MODEL` 为本地 Qwen3.5-0.8B 目录，`OUT` 为短的全新绝对路径。加载同提交的 sgl_kernel Python 包装层。若二进制安装分离，在该副本的 `python/sglang/kernels/aot/python/sgl_kernel` 下链接匹配 wheel 的 sm90、sm100 和 infllm_ops 扩展。不要替换系统安装。

以下为本轮构建参数，前提是已按 Cargo.lock 缓存依赖。先在隔离环境测试。torch-sys 在这套环境使用版本检查豁免和上游兼容头，不能据此保证别的 PyTorch ABI 可用。若已有同版兼容扩展，可跳过编译。

```bash
(
  set -eu
  cd "$SRC/rust/sglang-radix-tree"
  export CARGO_BUILD_JOBS=2 PYO3_PYTHON="$(command -v python)"
  export LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1
  export CXX=g++ CXXFLAGS="-std=c++20 -include $PWD/torch_compat.h -O0 -g0"
  export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_DEBUG=0
  torchlib=$(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent/"lib")')
  export LD_LIBRARY_PATH="$torchlib:${LD_LIBRARY_PATH:-}"
  cargo build --release --offline --locked --features python-extension
  cargo test --release --offline --locked --lib -- --test-threads=1
  ext=$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
  dst="$SRC/python/sglang/srt/mem_cache/rust_tree_core/mem_cache$ext"
  test ! -e "$dst"
  cp target/release/libmem_cache.so "$dst"
  sha256sum "$dst"
)
bash reproduce.sh "$SRC" "$MODEL" "$OUT"
```

[reproduce.sh](reproduce.sh) 只运行 CPU。它校验 Git 提交，给临时 Simulator 副本应用上一阶段的布局与时钟补丁，串行运行合成控制和 Weka。需要 Linux 的 GNU patch、timeout 和本地 Unix socket。树 62 以外的公开树需要先用 prepare.py 生成各自输入。预测器只支持冻结的 32027 到 32034。此批量脚本整理自实跑命令，做过 Bash 语法检查。远端实测使用私有源码快照和逐格受限任务，没有在全新 Git 克隆上端到端执行此脚本。

## 可选的真机配对

仅在已分配的空闲 5090 上执行。用 `GPU` 指定设备号，令 `OUT` 指向上一步 CPU 目录。下列命令用于自有独占配额，未内置抢占保护。每次启动都需新目录。

```bash
(
  set -eu
  unset SGLANG_USE_CPU_ENGINE PYTORCH_NVML_BASED_CUDA_CHECK
  export PYTHONPATH="$SRC/python:$SRC/python/sglang/kernels/aot/python:$SRC"
  export CUDA_VISIBLE_DEVICES="${GPU:?idle 5090 required}" SGLANG_RUST_BUILD_MODE=never
  export SGLANG_AUTO_NUMA_BIND=0 SGLANG_SET_CPU_AFFINITY=0 HF_HUB_OFFLINE=1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export MAX_JOBS=2 NVCC_THREADS=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
  nice -n 17 python pair.py gpu "$MODEL" "$OUT/gpu"
  python -I -B verify.py --pair "$OUT/cpu" "$OUT/gpu"
  nice -n 17 python pair.py gpu "$MODEL" "$OUT/repeat-gpu" --repeat
  python -I -B verify.py --repeat "$OUT/repeat-cpu" "$OUT/repeat-gpu"
)
```

重复续写反例依赖指定模型真正生成 1203。换模型或后端后需要重新观察首个生成值。不要将该值回填到预测器。

## 本轮资源和证据边界

- 只使用 5090 的 GPU 6。每次启动前连续三次检查计算进程为空、利用率为 0、显存低于 50 MiB。配合本实验文件锁，运行中每约 3 秒监测外部进程和 24 GiB 上限。最终配对采样峰值 3,032 MiB，结束后 1 MiB、0% 且无计算进程。采样值并非硬件瞬时峰值。
- 所有 CPU 实验隔离设备，隐藏 CUDA，限制计算线程，关闭自动 NUMA 和主动绑核。最终闭环任务使用 systemd PrivateDevices、Nice 17、CPUQuota 170%、MemoryMax 10 GiB。未修改共享调度、驱动、已安装包或服务器。CPU 进程的 time 最大 RSS 约 1.95 GiB，该值不代表整组进程的总峰值。
- [matrix.csv](matrix.csv) 的 elapsed_s 包含启动，host_cpu_s 为用户加内核 CPU 时间。recorded_iterations 为 Simulator 已记录步数，events 是相应观测文件记录数。控制实验全量记录发射，Weka 只额外记录 extend、重要采样与结束，解码形状另在 steps 中。evidence.json.gz 保留完整请求、缓存或闭环事件以及虚拟步形状和耗时，剔除易变的宿主预处理和后处理用时。
- cpu/gpu 和 repeat-cpu/repeat-gpu 为最终成对实验，first 为首轮控制，early-repeat 为较早反例。seed0 和 seed1 为最终闭环。staged 表示早期预装对照，live 表示按需提交，private 表示收紧特征输入后的复测，old-clock 仅用于展示修复前的重复计时。32、512、ignore、retract、history 均为合成测试。
- 初次 C++ 编译失败后使用上面已验证的构建参数。早期 cr1 查表缺四个内部切分，live32 构造空请求失败，gr2 因 GPU 进程监控退出。均排除，未拼接。最终 CPU 配对要求全部 37 步精确查表，0 次缺失。Weka 使用固定 5 ms 前向，未用查表补零。
