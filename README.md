# CUDA 项目

CUDA 学习与优化示例集合，涵盖从基础到高级的并行编程技术。

## 项目结构

```
cuda-projects/
├── matrixMul/      # 矩阵乘法（包含多种优化版本）
├── reduce/         # 并行归约（多种实现）
├── SPEC/           # 技术规范和文档
└── CMakeLists.txt  # 根目录 CMake 配置
```

## 子项目说明

### 1. matrixMul
矩阵乘法，包含全面的优化版本：
- v0: 朴素实现
- v1: 朴素分块
- v2: 合并内存访问 + 共享内存
- v3: 完全共享内存使用（行/列主序变体）
- v4: 向量化内存加载（float4）
- v5: 寄存器级优化
- v6: 双缓冲和预取
- CUB 库集成: 使用 `cublasSgemm` 作为基准对比


### 2. reduce
并行归约（求和），包含多种优化实现：
- v0_native: CUDA 动态并行（CDP），parent kernel 启动 child kernel
- v1_block: 单 kernel + atomicAdd 实现跨 block 同步
- v2_unroll_last_warp: 树形归约，最后 warp 展开
- v2_warp_reduce: 优化 warp 级归约
- v3_vector_load: 向量化内存加载（float4），提高带宽利用率
- v4_warp_shuffle_reduce: 结合向量化加载 + Warp Shuffle 指令，性能最优
- CUB 库集成: 使用 `cub::DeviceReduce::Sum` 作为基准对比


## 文档

技术规范存放在 `SPEC/` 目录：
- [CUDA_CPP.md](SPEC/CUDA_CPP.md) - CUDA C++ 编程指南
- [cuda_cmd.md](SPEC/cuda_cmd.md) - CUDA 编译命令
