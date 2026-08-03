/**
 * benchmark.cu — GPU vs CPU Performance Benchmark
 * ================================================
 * Computes  E = A^T * B  +  C * D^T
 *
 * This file benchmarks the tiled GPU implementation (same kernels used in
 * cs26m044.cu) against a naive CPU reference.  Results are printed as a
 * formatted table showing GPU time, CPU time, and the speedup factor for
 * square matrices at several sizes.
 *
 * Build:
 *   nvcc -O3 -o bin/benchmark benchmarks/benchmark.cu
 * Run:
 *   ./bin/benchmark
 *   ./bin/benchmark --save          # also writes results/benchmark_results.md
 */

#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <sys/time.h>
#include <cuda_runtime.h>

using namespace std;

/* =========================================================================
 * GPU Kernels  (identical to cs26m044.cu — NOT modified)
 * ========================================================================= */

/**
 * transpose — coalesced tiled in-place transpose using 32×33 shared memory.
 * The extra column (+1 padding) eliminates shared-memory bank conflicts.
 * Each block handles a 32×32 tile of the source matrix.
 *
 * @param d_matrixA    input  matrix  (p rows × q cols in row-major order)
 * @param d_Atranspose output matrix  (q rows × p cols)
 * @param p            number of rows of d_matrixA
 * @param q            number of columns of d_matrixA
 */
__global__ void transpose(int *d_matrixA, int *d_Atranspose, int p, int q) {
    __shared__ int s[32][33];   // +1 col to avoid bank conflicts

    int xid = 32 * blockIdx.x + threadIdx.x;
    int yid = 32 * blockIdx.y + threadIdx.y;

    // Load tile from global → shared (coalesced read)
    if (xid < q && yid < p) {
        s[threadIdx.y][threadIdx.x] = d_matrixA[yid * q + xid];
    }
    __syncthreads();

    // Write transposed tile from shared → global (coalesced write)
    int tx = blockIdx.y * 32 + threadIdx.x;
    int ty = blockIdx.x * 32 + threadIdx.y;
    if (tx < p && ty < q)
        d_Atranspose[ty * p + tx] = s[threadIdx.x][threadIdx.y];
}

/**
 * mulAndAddToE — tiled matrix multiplication that accumulates into E.
 * Computes E += A * B using 32×32 tiles in shared memory.
 * Called twice: once for A^T*B and once for C*D^T.
 *
 * @param d_matrixA  left  operand (p × q)
 * @param d_matrixB  right operand (q × r)
 * @param d_matrixE  accumulator  (p × r) — MUST be zeroed before first call
 * @param p, q, r    matrix dimensions
 */
__global__ void mulAndAddToE(int *d_matrixA, int *d_matrixB,
                             int *d_matrixE, int p, int q, int r) {
    __shared__ int tileA[32][32];
    __shared__ int tileB[32][32];

    int numTiles = (q + 31) / 32;
    int sum = 0;

    for (int k = 0; k < numTiles; k++) {
        // Load tile of A (left matrix)
        int rowA = 32 * blockIdx.y + threadIdx.y;
        int colA = 32 * k         + threadIdx.x;
        tileA[threadIdx.y][threadIdx.x] = (rowA < p && colA < q)
                                          ? d_matrixA[rowA * q + colA] : 0;

        // Load tile of B (right matrix)
        int rowB = 32 * k         + threadIdx.y;
        int colB = 32 * blockIdx.x + threadIdx.x;
        tileB[threadIdx.y][threadIdx.x] = (rowB < q && colB < r)
                                          ? d_matrixB[rowB * r + colB] : 0;

        __syncthreads();

        // Partial dot-product for this tile
        for (int i = 0; i < 32; i++)
            sum += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];

        __syncthreads();
    }

    int rowE = 32 * blockIdx.y + threadIdx.y;
    int colE = 32 * blockIdx.x + threadIdx.x;
    if (rowE < p && colE < r)
        d_matrixE[rowE * r + colE] += sum;
}

/* =========================================================================
 * GPU compute wrapper  (mirrors cs26m044.cu::compute, untouched logic)
 * ========================================================================= */

/**
 * computeGPU — orchestrates GPU kernel launches for E = A^T*B + C*D^T.
 * Uses CUDA events to measure pure kernel execution time (excluding H↔D copies).
 *
 * @param p, q, r        matrix dimensions
 * @param h_*            host pointers (read-only inputs / write output hE)
 * @param kernel_ms_out  [out] total kernel time in milliseconds
 */
void computeGPU(int p, int q, int r,
                int *hA, int *hB, int *hC, int *hD, int *hE,
                float *kernel_ms_out) {
    int *dA, *dB, *dC, *dD, *dE, *dAt, *dDt;

    cudaMalloc(&dA,  q * p * sizeof(int));
    cudaMalloc(&dB,  q * r * sizeof(int));
    cudaMalloc(&dC,  p * q * sizeof(int));
    cudaMalloc(&dD,  r * q * sizeof(int));
    cudaMalloc(&dE,  p * r * sizeof(int));
    cudaMalloc(&dAt, p * q * sizeof(int));
    cudaMalloc(&dDt, r * q * sizeof(int));

    cudaMemcpy(dA, hA, q * p * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, q * r * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, p * q * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dD, hD, r * q * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(dE,  0, p * r * sizeof(int));

    // --- Kernel launch configuration (same as cs26m044.cu) ---
    dim3 transposeBlock(32, 32);
    dim3 transposeGridA((p + 31) / 32, (q + 31) / 32);
    dim3 transposeGridD((q + 31) / 32, (r + 31) / 32);
    dim3 multiplyBlock(32, 32);
    dim3 multiplyGrid((r + 31) / 32, (p + 31) / 32);

    // Timed region using CUDA events (device-side timer — microsecond resolution)
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    transpose<<<transposeGridA, transposeBlock>>>(dA, dAt, q, p);
    transpose<<<transposeGridD, transposeBlock>>>(dD, dDt, r, q);
    mulAndAddToE<<<multiplyGrid, multiplyBlock>>>(dAt, dB,  dE, p, q, r);
    mulAndAddToE<<<multiplyGrid, multiplyBlock>>>(dC,  dDt, dE, p, q, r);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(kernel_ms_out, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(hE, dE, p * r * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD);
    cudaFree(dE); cudaFree(dAt); cudaFree(dDt);
}

/* =========================================================================
 * CPU Reference Implementation
 * ========================================================================= */

/**
 * computeCPU — naive triple-loop reference for E = A^T*B + C*D^T.
 * Used only for correctness verification and timing comparison.
 * Not optimised — this is intentionally the baseline to beat.
 *
 * Matrix layout matches cs26m044.cu:
 *   A is stored as (q×p), so A^T is (p×q)
 *   D is stored as (r×q), so D^T is (q×r)
 *   B is (q×r), C is (p×q)
 *   E is (p×r)
 */
void computeCPU(int p, int q, int r,
                const int *A, const int *B,
                const int *C, const int *D, int *E) {
    // Zero E
    memset(E, 0, p * r * sizeof(int));

    // E += A^T * B   →   A stored as q×p, so A[j][i] = A[j*p + i]
    // A^T[i][j] = A[j*p + i]
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < q; j++) {
            int aT_ij = A[j * p + i];   // A^T[i][j]
            for (int k = 0; k < r; k++) {
                E[i * r + k] += aT_ij * B[j * r + k];
            }
        }
    }

    // E += C * D^T   →   D stored as r×q, so D^T[j][l] = D[l*q + j]
    // D^T[j][l] = D[l*q + j]
    for (int i = 0; i < p; i++) {
        for (int l = 0; l < r; l++) {
            int sum = 0;
            for (int j = 0; j < q; j++) {
                sum += C[i * q + j] * D[l * q + j];   // D^T[j][l]
            }
            E[i * r + l] += sum;
        }
    }
}

/* =========================================================================
 * Helpers
 * ========================================================================= */

/** Fill matrix with small random integers in [1, 9] */
static void randFill(int *m, int n) {
    for (int i = 0; i < n; i++)
        m[i] = rand() % 9 + 1;
}

/** Wall-clock milliseconds */
static double wallMs() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec * 1000.0 + t.tv_usec / 1000.0;
}

/** Return true if two int arrays are equal element-wise */
static bool arraysEqual(const int *a, const int *b, int n) {
    for (int i = 0; i < n; i++)
        if (a[i] != b[i]) return false;
    return true;
}

/* =========================================================================
 * main
 * ========================================================================= */

int main(int argc, char **argv) {
    bool saveResults = false;
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "--save") == 0) saveResults = true;

    // Print GPU device info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("\n=== GPU Tiled Matrix Multiplication — Benchmark ===\n");
    printf("    E = A^T * B  +  C * D^T\n");
    printf("    Device : %s  (%d SMs, %.1f GB VRAM)\n\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    // Benchmark sizes (square: p = q = r = N)
    const int SIZES[]    = {64, 256, 512, 1024, 2048};
    const int NUM_SIZES  = sizeof(SIZES) / sizeof(SIZES[0]);
    const int WARMUP     = 1;    // warm-up passes before timing
    const int REPEATS    = 3;    // averaged timing passes

    // Table header
    printf("%-8s  %-12s  %-12s  %-10s  %-8s\n",
           "Size", "GPU (ms)", "CPU (ms)", "Speedup", "Correct?");
    printf("%-8s  %-12s  %-12s  %-10s  %-8s\n",
           "--------", "------------", "------------", "----------", "--------");

    // Markdown buffer (written if --save)
    char mdBuf[8192];
    int  mdLen = 0;
    mdLen += snprintf(mdBuf + mdLen, sizeof(mdBuf) - mdLen,
        "# Benchmark Results — GPU Tiled Matrix Multiplication\n\n"
        "**Operation:** E = A^T·B + C·D^T  \n"
        "**GPU:** %s (%d SMs, %.1f GB VRAM)  \n"
        "**Method:** Tiled 32×32 shared-memory CUDA kernels  \n\n"
        "| Size (N×N) | GPU (ms) | CPU (ms) | Speedup | Correct |\n"
        "|:----------:|:--------:|:--------:|:-------:|:-------:|\n",
        prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    srand(42);

    for (int si = 0; si < NUM_SIZES; si++) {
        int N = SIZES[si];
        int p = N, q = N, r = N;

        // Square matrices: A(q×p), B(q×r), C(p×q), D(r×q), E(p×r)
        size_t szA = (size_t)q * p;
        size_t szB = (size_t)q * r;
        size_t szC = (size_t)p * q;
        size_t szD = (size_t)r * q;
        size_t szE = (size_t)p * r;

        int *hA = (int*)malloc(szA * sizeof(int));
        int *hB = (int*)malloc(szB * sizeof(int));
        int *hC = (int*)malloc(szC * sizeof(int));
        int *hD = (int*)malloc(szD * sizeof(int));
        int *hE_gpu = (int*)malloc(szE * sizeof(int));
        int *hE_cpu = (int*)malloc(szE * sizeof(int));

        randFill(hA, szA); randFill(hB, szB);
        randFill(hC, szC); randFill(hD, szD);

        // -- GPU warm-up (excludes driver/JIT init from timing)
        for (int w = 0; w < WARMUP; w++) {
            float dummy;
            computeGPU(p, q, r, hA, hB, hC, hD, hE_gpu, &dummy);
        }

        // -- GPU timing
        float gpuTotal = 0.0f;
        for (int rep = 0; rep < REPEATS; rep++) {
            float ms;
            computeGPU(p, q, r, hA, hB, hC, hD, hE_gpu, &ms);
            gpuTotal += ms;
        }
        float gpuMs = gpuTotal / REPEATS;

        // -- CPU timing  (skip for very large sizes to save time)
        double cpuMs = -1.0;
        bool correct = true;
        if (N <= 512) {
            double t0 = wallMs();
            for (int rep = 0; rep < REPEATS; rep++)
                computeCPU(p, q, r, hA, hB, hC, hD, hE_cpu);
            cpuMs = (wallMs() - t0) / REPEATS;

            // Correctness check (GPU vs CPU)
            correct = arraysEqual(hE_gpu, hE_cpu, szE);
        }

        // Print row
        float speedup = (cpuMs > 0) ? (float)(cpuMs / gpuMs) : 0.0f;

        if (cpuMs < 0) {
            printf("%-8d  %-12.3f  %-12s  %-10s  %-8s\n",
                   N, gpuMs, "(skipped)", "—", "—");
            mdLen += snprintf(mdBuf + mdLen, sizeof(mdBuf) - mdLen,
                "| %d × %d | %.3f | — (skipped) | — | — |\n", N, N, gpuMs);
        } else {
            printf("%-8d  %-12.3f  %-12.3f  %-10.1fx  %-8s\n",
                   N, gpuMs, cpuMs, speedup, correct ? "✓ yes" : "✗ MISMATCH");
            mdLen += snprintf(mdBuf + mdLen, sizeof(mdBuf) - mdLen,
                "| %d × %d | %.3f | %.3f | **%.1fx** | %s |\n",
                N, N, gpuMs, cpuMs, speedup, correct ? "✓" : "✗ MISMATCH");
        }

        free(hA); free(hB); free(hC); free(hD);
        free(hE_gpu); free(hE_cpu);
    }

    printf("\nNotes:\n");
    printf("  • GPU times measured with CUDA events (device-side, kernel-only).\n");
    printf("  • CPU times measured with gettimeofday (wall-clock).\n");
    printf("  • Each result is averaged over %d runs after %d warm-up pass(es).\n",
           REPEATS, WARMUP);
    printf("  • CPU timing skipped for N > 512 (would take too long).\n\n");

    if (saveResults) {
        mdLen += snprintf(mdBuf + mdLen, sizeof(mdBuf) - mdLen,
            "\n> **Notes**\n"
            "> - GPU times: CUDA event timers (kernel-only, device-side).\n"
            "> - CPU times: `gettimeofday` wall-clock average over %d runs.\n"
            "> - CPU skipped for N > 512.\n"
            "> - Each run preceded by %d warm-up GPU pass(es).\n", REPEATS, WARMUP);

        FILE *fp = fopen("results/benchmark_results.md", "w");
        if (fp) {
            fputs(mdBuf, fp);
            fclose(fp);
            printf("Results written to: results/benchmark_results.md\n\n");
        } else {
            fprintf(stderr, "Warning: could not write results/benchmark_results.md\n");
        }
    } else {
        printf("Tip: run with --save to write results to results/benchmark_results.md\n\n");
    }

    return 0;
}
