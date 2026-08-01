#!/usr/bin/env bash
# =============================================================================
#  build.sh — compile a single .cu source file
#
#  Usage:
#     ./scripts/build.sh src/cs26m044.cu
#         -> compiles to bin/cs26m044
#
#     ./scripts/build.sh benchmarks/benchmark.cu
#         -> compiles to bin/benchmark
#
#     ./scripts/build.sh src/cs26m044.cu tests/input/input2.txt out2.txt
#         -> compiles, then runs on input2.txt and writes out2.txt
#
#  For a full correctness test run, use scripts/run_tests.sh.
#  For the GPU vs CPU benchmark,   use scripts/run_benchmark.sh.
# =============================================================================
set -eu

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ $# -lt 1 ]; then
    awk 'NR>1 && /^#/ { sub(/^#[[:space:]]?/, ""); print; next } NR>1 { exit }' "$0"
    exit 2
fi

SRC="$1"
INPUT="${2:-}"
OUTPUT="${3:-output.txt}"
BIN_NAME="$(basename "${SRC%.cu}")"
BIN="bin/${BIN_NAME}"

if [ ! -f "$SRC" ]; then
    echo "ERROR: source file '$SRC' not found (looked under $ROOT)." >&2
    exit 2
fi
if ! command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
    echo "ERROR: 'nvcc' was not found on PATH." >&2
    echo "  Install the CUDA Toolkit and ensure nvcc is on your PATH." >&2
    exit 127
fi

mkdir -p bin

FLAGS=(-O3 -std=c++11 -lineinfo)
[ -n "${CUDA_ARCH:-}" ] && FLAGS+=("-arch=${CUDA_ARCH}")

"${NVCC:-nvcc}" "${FLAGS[@]}" "$SRC" -o "$BIN"
echo "Build successful: ./$BIN"

if [ -n "$INPUT" ]; then
    if [ ! -f "$INPUT" ]; then
        echo "ERROR: input file '$INPUT' not found." >&2
        exit 2
    fi
    "./$BIN" "$INPUT" "$OUTPUT"
    echo "Output written to: $OUTPUT"
fi
