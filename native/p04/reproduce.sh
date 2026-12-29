#!/usr/bin/env bash
# CPU only. Provide the pinned checkout, a model directory and a new short path.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?SGLang source}")
model=$(realpath "${2:?Qwen3.5-0.8B directory}")
out=$(realpath -m "${3:?new directory}")
py=${PYTHON:-python}
rev=d220950a76532e7a116dd59f5fc1c1e6023dbfb1
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
git -C "$src" diff --exit-code HEAD -- python/sglang rust/sglang-radix-tree benchmark/simulator tools/sglang-simulator
mkdir "$out"
mkdir "$out"/{tmp,logs,overlay}
ulimit -c 0
export CUDA_VISIBLE_DEVICES='' SGLANG_USE_CPU_ENGINE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
export SGLANG_AUTO_NUMA_BIND=0 SGLANG_SET_CPU_AFFINITY=0 SGLANG_RUST_BUILD_MODE=never
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$out/tmp" HF_HOME="$out/tmp/hf" XDG_CACHE_HOME="$out/tmp/cache"
export TORCH_EXTENSIONS_DIR="$out/tmp/ext" TRITON_CACHE_DIR="$out/tmp/triton"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset SGLANG_TEST_RETRACT SGLANG_TEST_RETRACT_INTERVAL
"$py" -I -B -m zipfile -e "$here/fixtures.zip" "$out/fixtures"
f=$out/fixtures
sim=$src/tools/sglang-simulator/src
cp -R "$sim/sglang_simulator" "$out/overlay/"
for fix in layout-m clock; do
    patch -s -F0 -d "$out/overlay" -p4 < "$f/$fix.patch"
done
export PYTHONPATH="$src/python:$src/python/sglang/kernels/aot/python:$out/overlay:$sim:$src:$f"
export P04_PROFILE="$f/profile.json"
"$py" "$here/prepare.py" "$f/W5S1.json.gz" "$out/weka" --tree 62
"$py" "$here/prepare.py" "$f/history-test.json" "$out/prior" --tree 0 --recorded

run_case() {
    local name=$1 script=$2
    shift 2
    echo "$name"
    local cmd=("$py" "$here/$script.py")
    if [[ $script == pair ]]; then cmd+=(cpu); fi
    nice -n 17 timeout -k 15 360 "${cmd[@]}" "$model" "$out/$name" "$@" > "$out/logs/$name.log" 2>&1
    if [[ $script == closed ]]; then
        "$py" -I -B "$here/verify.py" --flow "$name" "$out/$name"
    fi
}
run_case cpu pair
run_case repeat-cpu pair --repeat
run_case 32 closed --control 32
run_case 512 closed --control 512
run_case ignore closed --control 1 --ignore-eos --limit 8
SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=10 run_case retract closed --control 32 --peer 16
run_case history closed --inputs "$out/prior" --tree 0
run_case seed0 closed --inputs "$out/weka" --tree 62 --seed 32027 --limit 32768
run_case seed1 closed --inputs "$out/weka" --tree 62 --seed 32028 --limit 32768
