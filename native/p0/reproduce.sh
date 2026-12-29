#!/usr/bin/env bash
# Fresh Linux processes, one cell at a time. No installation or checkout edits.
set -euo pipefail
umask 077
if [ "$#" != 5 ]; then
    echo "usage: bash reproduce.sh SGLANG_G SGLANG_M QWEN_DIR GLM_DIR NEW_OUT" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
qwen=$(realpath "$3")
glm=$(realpath "$4")
out=$(realpath -m "$5")
mkdir "$out"
mkdir "$out"/{runs,tmp,logs}
data=$here/fixtures
python_bin=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES='' SGLANG_USE_CPU_ENGINE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
export SGLANG_AUTO_NUMA_BIND=0 SGLANG_SET_CPU_AFFINITY=0 SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=0
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python SGLANG_RUST_BUILD_MODE=never
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$out/tmp" TRITON_CACHE_DIR="$out/tmp/triton" TORCH_EXTENSIONS_DIR="$out/tmp/ext"
export XDG_CACHE_HOME="$out/tmp/cache" HF_HOME="$out/tmp/hf" PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE
ulimit -c 0

cell() {
    local tag=$v-$1 arch=$2 case=$3 model=$qwen
    shift 3
    if [[ "$arch" == glm ]]; then model=$glm; fi
    echo "$tag"
    nice -n 17 timeout -k 15 240 "$python_bin" "$here/run.py" "$arch" "$model" \
        "$out/runs/$tag" --case "$case" "$@" > "$out/logs/$tag.log" 2>&1
}

for v in g m; do
    if [[ "$v" == g ]]; then
        src=$(realpath "$1")
        sha=48602b700b00aab999a28a1925c8012bec4c604a
    else
        src=$(realpath "$2")
        sha=d220950a76532e7a116dd59f5fc1c1e6023dbfb1
    fi
    [[ $(git -C "$src" rev-parse HEAD) == "$sha" ]] || { echo "Wrong $v revision"; exit 1; }
    git -C "$src" diff --exit-code HEAD -- python/sglang benchmark/simulator tools/sglang-simulator
    sim=$src/tools/sglang-simulator
    mem=$src/test/registered/unit/mem_cache
    overlay=$out/$v
    mkdir "$overlay"
    cp -R "$sim/src/sglang_simulator" "$overlay/"
    # GNU patch operates only on the isolated simulator copy, even inside another repo.
    patch -s -F0 -d "$overlay" -p4 < "$here/layout-$v.patch"
    export P0_REV="$v" P0_TRACE=''
    export PYTHONPATH="$overlay:$src/python/sglang/kernels/aot/python:$src/python:$sim/src:$src:$here/../../bridge"
    cell q-bridge qwen bridge --source "$data/synthetic.json"
    cell glm-bridge glm bridge --source "$data/synthetic.json"
    P0_TRACE=fork cell q-aligned qwen aligned
    P0_TRACE=fork cell q-fork qwen fork
    P0_TRACE=clock cell q-clock qwen clock
    P0_TRACE=clock cell q-off qwen clock --no-overlap
    P0_TRACE=clock cell q-off-buffer qwen clock --no-overlap --keep-extra-buffer
    for kind in equal mixed; do
        input=revised
        if [[ "$kind" == mixed ]]; then input=paired; fi
        for policy in lru slru tlru priority; do
            P0_TRACE=pressure cell "q-$kind-$policy" qwen pressure \
                --source "$data/$input.json" --policy "$policy"
        done
    done
    pt=(-q -p no:cacheprovider --noconftest --disable-warnings)
    guard=(nice -n 17 "$python_bin" -m pytest "${pt[@]}" "$here/test_clock.py")
    # Both pinned revisions should expose exactly the same two unguarded cases.
    rc=0
    "${guard[@]}" > "$out/logs/$v-stock.log" 2>&1 || rc=$?
    [[ $rc == 1 ]] && grep -q '2 failed, 2 passed' "$out/logs/$v-stock.log" || exit 1
    patch -s -F0 -d "$overlay" -p4 < "$here/clock.patch"
    "${guard[@]}"
    P0_TRACE=clock cell q-clockfix qwen clock
    P0_TRACE=clock cell glm-clock glm clock
    SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1 P0_TRACE=early cell q-early qwen clock
    P0_TRACE=pages cell glm-pages glm pages
    if [[ "$v" == m && ! -e /dev/nvidiactl ]]; then
        P0_TRACE=pressure cell q-isolated qwen pressure --source "$data/paired.json"
        P0_TRACE=clock cell glm-isolated glm clock
    fi

    nice -n 17 "$python_bin" -m pytest "${pt[@]}" \
        "$sim/test/test_simulation_offline_blocking.py::test_offline_idle_host_work_is_counted_once" \
        "$sim/test/test_simulation_offline_blocking.py::test_ignore_cpu_overhead_requires_offline"
    # The upstream test port helper indexes an empty CUDA mask. Keep all GPUs hidden.
    sed 's/os.environ.get("CUDA_VISIBLE_DEVICES", "0")\[0\]/(os.environ.get("CUDA_VISIBLE_DEVICES") or "0")[0]/g' \
        "$src/python/sglang/test/test_utils.py" > "$overlay/test_utils.py"
    PYTHONPATH="$mem:$PYTHONPATH" nice -n 17 "$python_bin" -c '
import pytest, sys
from sglang_simulator.simulation.sglang.sgl_kernel_hook import install_load_utils_stub
install_load_utils_stub()
import sglang.test
sglang.test.__path__.insert(0, sys.argv[1])
sys.exit(pytest.main(sys.argv[2:]))' "$overlay" "${pt[@]}" \
        "$mem/test_mamba_path_state_cap.py::TestMambaPathStateCap" "$here/test_fork.py" \
        "$sim/test/test_mem_cache_allocator_cpu.py" \
        "$mem/"test_{mamba_capacity,paged_allocator_lazy_release,unified_radix_allocation_eviction,unified_capacity_decisions,unified_state_usage,unified_byte_budget_sizing,unified_byte_accounting,fcfs_waiting_prefix_refresh}.py
done
"$python_bin" -I -B "$here/verify.py" --runs "$out/runs"
