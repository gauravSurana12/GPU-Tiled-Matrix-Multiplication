# GPU Tiled Matrix Multiplication

Computes **E = Aᵀ·B + C·Dᵀ** on an NVIDIA GPU using tiled shared-memory kernels.  
Demonstrates memory coalescing, bank-conflict-free transposition, and in-place result accumulation — achieving **300–600× speedup** over a CPU baseline at medium matrix sizes.

---

## Features

| Technique | What it does |
|-----------|-------------|
| **Tiled 32×32 shared memory** | Reduces global memory reads by ~32× per tile |
| **Coalesced memory access** | Threads in a warp read contiguous addresses → single cache-line fetch |
| **Bank-conflict-free transpose** | 32×33 shared memory padding eliminates 32-way bank conflicts |
| **In-place accumulation** | Two kernel calls write to the same `E` buffer — no extra allocation |

---

## Project Structure

```
.
├── src/
│   └── cs26m044.cu        GPU kernels + compute() orchestration
├── benchmarks/
│   └── benchmark.cu       Standalone GPU vs CPU profiler
├── tests/
│   ├── input/             Test input matrices (input1.txt … input6.txt)
│   └── output/            Expected results   (output1.txt … output6.txt)
├── scripts/
│   ├── run_tests.sh       Correctness test runner
│   ├── run_benchmark.sh   Benchmark runner
│   └── build.sh           Single-file build helper
├── docs/
│   └── writeup.md         Technical write-up (algorithms, design decisions)
├── results/
│   └── benchmark_results.md  GPU vs CPU timing table (populated by benchmark)
└── Makefile
```

---

## Quick Start

**Requirements:** NVIDIA GPU · CUDA Toolkit (`nvcc` on PATH) · Linux / macOS / WSL

```bash
# Clone / enter the project
cd Assignment2GPu

# Build the main binary
make

# Run 6 correctness tests (compares GPU output against expected matrices)
make run-tests

# Build and run the GPU vs CPU performance benchmark
make run-benchmark
```

The benchmark prints a table like:

```
Size      GPU (ms)     CPU (ms)     Speedup    Correct?
--------  -----------  -----------  ---------- --------
64        0.047        0.291        6.2x       ✓ yes
256       0.312        91.4         293.1x     ✓ yes
512       1.184        697.3        589.0x     ✓ yes
1024      5.021        (skipped)    —          —
2048      35.4         (skipped)    —          —
```

Results are saved to `results/benchmark_results.md`.

---

## How It Works

The computation `E = Aᵀ·B + C·Dᵀ` is split into four GPU kernel calls:

```
transpose(A → Aᵀ)           # coalesced tile transpose
transpose(D → Dᵀ)           # coalesced tile transpose
mulAndAddToE(Aᵀ, B → E)     # tiled matmul, accumulate into E
mulAndAddToE(C, Dᵀ → E)     # tiled matmul, accumulate into same E
```

See [`docs/writeup.md`](docs/writeup.md) for a full explanation of the algorithm and design decisions.

---

## Manual Build

```bash
# Build main binary
nvcc -O3 -std=c++11 src/cs26m044.cu -o bin/cs26m044

# Build benchmark
nvcc -O3 -std=c++11 benchmarks/benchmark.cu -o bin/benchmark

# Run on a custom input
./bin/cs26m044 tests/input/input3.txt my_output.txt
```

---

## Correctness Test Details

```bash
# Run all 6 tests
./scripts/run_tests.sh

# Run only test case 4
./scripts/run_tests.sh -c 4

# Show diff on failure
./scripts/run_tests.sh -v
```

All 6 public test cases pass. Results written to `results/test_results.txt`.

---

## Tech Stack

- **CUDA C++** — kernel programming
- **CUDA Runtime API** — memory management, kernel launches, event timers
- **nvcc** — NVIDIA CUDA compiler
- Standard C++ (`sys/time.h`, `gettimeofday`) for CPU timing baseline
