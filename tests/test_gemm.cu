// tests/test_gemm.cu
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../include/gemm.h"

// ---------------- helpers ----------------
static inline void checkCuda(cudaError_t e, const char* msg = nullptr) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error%s: %s\n", msg ? msg : "", cudaGetErrorString(e));
        std::exit(EXIT_FAILURE);
    }
}

static inline void checkCublas(cublasStatus_t s, const char* msg = nullptr) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error%s: %d\n", msg ? msg : "", (int)s);
        std::exit(EXIT_FAILURE);
    }
}

// ---------------- timing / profiling ----------------
typedef void (*wrapper_fn_t)(void*);

struct ProfileResult {
    float ms;       // 平均时间
    float gflops;   // GFLOPS
};

// profile 函数，计算 avg time + GFLOPS + GB/s
ProfileResult profile(wrapper_fn_t fn, void* args, int M, int N, int K,
                      int warmup = 1, int repeats = 10) {
    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start));
    checkCuda(cudaEventCreate(&stop));

    // warmup
    for (int i = 0; i < warmup; ++i) fn(args);

    // measured runs
    float total_ms = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        checkCuda(cudaEventRecord(start));
        fn(args);
        checkCuda(cudaEventRecord(stop));
        checkCuda(cudaEventSynchronize(stop));
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }
    float avg_ms = total_ms / repeats;

    // FLOPs: 2*M*N*K
    float gflops = 2.0f * M * N * K / (avg_ms * 1e6f);

    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));

    return { avg_ms, gflops};
}

// ---------------- GEMM wrappers ----------------
struct GemmArgs {
    const float* A;
    const float* B;
    float* C;
    int M, N, K;
};

void baseline_wrapper(void* p) {
    GemmArgs* a = reinterpret_cast<GemmArgs*>(p);
    const float alpha = 1.2f, beta = 1.0f;
    gemm_baseline(a->A, a->B, a->C, a->M, a->N, a->K, alpha, beta);
}

void cublas_wrapper_fn(void* p) {
    GemmArgs* a = reinterpret_cast<GemmArgs*>(p);
    const float alpha = 1.2f, beta = 1.0f;
    static cublasHandle_t handle = nullptr;
    if (!handle) cublasCreate(&handle);

    checkCublas(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             a->N, a->M, a->K,
                             &alpha,
                             a->B, a->N,
                             a->A, a->K,
                             &beta,
                             a->C, a->N), " sgemm");
    checkCuda(cudaDeviceSynchronize());
}

// ---------------- error checking ----------------
float max_abs_error(const float* ref, const float* out, size_t size) {
    float maxe = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float e = fabsf(ref[i] - out[i]);
        if (e > maxe) maxe = e;
    }
    return maxe;
}

// ---------------- main ----------------
int main(int argc, char** argv) {
    int M = 512, N = 512, K = 512;
    if (argc == 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    printf("GEMM test: M=%d N=%d K=%d\n", M, N, K);

    size_t sizeA = (size_t)M * K;
    size_t sizeB = (size_t)K * N;
    size_t sizeC = (size_t)M * N;

    std::vector<float> hA(sizeA), hB(sizeB), hC(sizeC), hRef(sizeC);

    srand(12345);
    for (size_t i = 0; i < sizeA; ++i) hA[i] = (float)rand() / RAND_MAX - 0.5f;
    for (size_t i = 0; i < sizeB; ++i) hB[i] = (float)rand() / RAND_MAX - 0.5f;

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    checkCuda(cudaMalloc((void**)&dA, sizeA * sizeof(float)));
    checkCuda(cudaMalloc((void**)&dB, sizeB * sizeof(float)));
    checkCuda(cudaMalloc((void**)&dC, sizeC * sizeof(float)));

    checkCuda(cudaMemcpy(dA, hA.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(dB, hB.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));

    GemmArgs args = { dA, dB, dC, M, N, K };

    // ---------- baseline ----------
    checkCuda(cudaMemset(dC, 0, sizeC * sizeof(float)));
    ProfileResult baseline_res = profile(baseline_wrapper, &args, M, N, K);
    printf("[baseline] avg time = %.3f ms, GFLOPS = %.2f\n",
           baseline_res.ms, baseline_res.gflops);

    checkCuda(cudaMemcpy(hRef.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

    // ---------- cuBLAS ----------
    checkCuda(cudaMemset(dC, 0, sizeC * sizeof(float)));
    ProfileResult cublas_res = profile(cublas_wrapper_fn, &args, M, N, K);
    printf("[cuBLAS] avg time = %.3f ms, GFLOPS = %.2f\n",
           cublas_res.ms, cublas_res.gflops);

    checkCuda(cudaMemcpy(hC.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  max error vs baseline = %e\n", max_abs_error(hRef.data(), hC.data(), sizeC));

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    return 0;
}
