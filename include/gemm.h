#pragma once

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

// baseline
void gemm_baseline(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta);

// // tiled version
// void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K);

// // shared memory version
// void gemm_shared(const float* A, const float* B, float* C, int M, int N, int K);
