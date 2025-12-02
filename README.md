# CUDA GEMM

这是一个用于测试和比较不同 GEMM（矩阵乘法）实现性能的 CUDA 项目，包括：

- **baseline**: 直接的 CUDA kernel 实现
- **cuBLAS**: 官方高性能库
- （TODO）**tiled / shared memory** 实现

## 功能

- 初始化随机矩阵并拷贝到 GPU
- 支持自定义矩阵尺寸：`./test_gemm <M> <N> <K>`
- 自动计算平均执行时间
- 计算最大绝对误差
- 支持性能分析，包括时间和计算吞吐估计

## 编译

```bash
bash build.sh
```

## 运行
```
bash run.sh
```
