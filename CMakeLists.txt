cmake_minimum_required(VERSION 3.18)
project(cuda_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

# 指定 CUDA 架构
set(CMAKE_CUDA_ARCHITECTURES 80)

include_directories(include)

file(GLOB SRC_FILES src/*.cu)

add_executable(test_gemm
    tests/test_gemm.cu
    ${SRC_FILES}
)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(test_gemm PRIVATE CUDA::cublas)
