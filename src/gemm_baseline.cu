#include <cuda_runtime.h>
#include "gemm.h"

__global__
void kernel_baseline(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row*K + k] * B[k*N + col];
        }
        C[row*N + col] = alpha * sum + beta * C[row*N + col];
    }
}

void gemm_baseline(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    // create as many blocks as necessary to map all of C
    dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32), 1);
    // 32 * 32 = 1024 thread per block
    dim3 blockDim(32, 32, 1);
    kernel_baseline<<<gridDim, blockDim>>>(A, B, C, M, N, K, alpha, beta);
}
