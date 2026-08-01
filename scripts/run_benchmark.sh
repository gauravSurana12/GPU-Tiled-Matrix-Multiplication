#!/usr/bin/env bash
# =============================================================================
#  run_benchmark.sh — build and run the GPU vs CPU performance benchmark
#
#  This script compiles benchmarks/benchmark.cu, runs it, and saves the
#  results table to results/benchmark_results.md.
#
#  Usage:
#     ./scripts/run_benchmark.sh           # build, run, save results
#     ./scripts/run_benchmark.sh --no-save # build and run, print only
#
#  Requirements: an NVIDIA GPU with a working driver and CUDA Toolkit.
# =============================================================================
set -eu

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SAVE_FLAG="--save"
for arg in "$@"; do
    [ "$arg" = "--no-save" ] && SAVE_FLAG=""
done

if ! command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
    echo "ERROR: 'nvcc' was not found on PATH." >&2
    echo "  Install the CUDA Toolkit and ensure nvcc is on your PATH." >&2
    exit 127
fi

mkdir -p bin results

echo "Compiling benchmarks/benchmark.cu ..."
"${NVCC:-nvcc}" -O3 -std=c++11 benchmarks/benchmark.cu -o bin/benchmark

echo "Running benchmark ..."
echo ""
# shellcheck disable=SC2086
./bin/benchmark $SAVE_FLAG
