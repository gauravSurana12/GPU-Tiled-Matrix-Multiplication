# ============================================================================
#  GPU Tiled Matrix Multiplication  —  Makefile
#  Computes  E = A^T * B + C * D^T
#
#  Usage:
#    make              build the main binary  (bin/cs26m044)
#    make benchmark    build the benchmark    (bin/benchmark)
#    make all          build both
#    make run-tests    run correctness tests against expected outputs
#    make run-benchmark  build + run the GPU vs CPU benchmark
#    make clean        remove all build artefacts
# ============================================================================

NVCC        ?= nvcc
NVCC_FLAGS  := -O3 -std=c++11 -lineinfo
ifdef CUDA_ARCH
NVCC_FLAGS  += -arch=$(CUDA_ARCH)
endif

SRC_DIR     := src
BENCH_DIR   := benchmarks
BIN_DIR     := bin
SCRIPTS_DIR := scripts

MAIN_SRC    := $(SRC_DIR)/cs26m044.cu
BENCH_SRC   := $(BENCH_DIR)/benchmark.cu
MAIN_BIN    := $(BIN_DIR)/cs26m044
BENCH_BIN   := $(BIN_DIR)/benchmark

# -------------------------------------------------- default target
.PHONY: all
all: $(MAIN_BIN)

# -------------------------------------------------- build main
$(MAIN_BIN): $(MAIN_SRC) | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
	@echo "Built: $@"

# -------------------------------------------------- build benchmark
.PHONY: benchmark
benchmark: $(BENCH_BIN)

$(BENCH_BIN): $(BENCH_SRC) | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
	@echo "Built: $@"

# -------------------------------------------------- run correctness tests
.PHONY: run-tests
run-tests: $(MAIN_BIN)
	@chmod +x $(SCRIPTS_DIR)/run_tests.sh
	$(SCRIPTS_DIR)/run_tests.sh

# -------------------------------------------------- run benchmark
.PHONY: run-benchmark
run-benchmark: $(BENCH_BIN)
	@chmod +x $(SCRIPTS_DIR)/run_benchmark.sh
	$(SCRIPTS_DIR)/run_benchmark.sh

# -------------------------------------------------- utility
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

.PHONY: clean
clean:
	rm -rf $(BIN_DIR)
	@echo "Cleaned build artefacts."
