# CUDA C++ 编程规范

## 1. 线程配置

### 1.1 Block线程数

kernel中每个block的线程数必须是warp线程数的倍数，warp线程数为32。

每个块至少包含2个warp，即每个块的线程数至少是64。

**正确示例：**
```cuda
int threads = 256;  // 256 = 32 * 8 ✓
int threads = 512;  // 512 = 32 * 16 ✓
int threads = 1024; // 1024 = 32 * 32 ✓
```

**错误示例：**
```cuda
int threads = 32;   // 32 不是 64 的倍数 ✗
int threads = 100;  // 100 不是 32 的倍数 ✗
int threads = 500;  // 500 不是 32 的倍数 ✗
```

### 1.2 常用线程配置

| 线程数 | 是否合规 | 说明 |
|--------|----------|------|
| 32 | ✗ | 不足2个warp |
| 64 | ✓ | 2 warps（最小合规值） |
| 128 | ✓ | 4 warps |
| 256 | ✓ | 8 warps |
| 512 | ✓ | 16 warps |
| 1024 | ✓ | 32 warps |

### 1.3 Block数量计算

```cuda
int threads = 256;  // 必须是32的倍数，且>=64
int blocks = (dataSize + threads - 1) / threads;
```

## 2. GRID 配置

### 2.1 GRID 线程数量最大化原则

GRID 中包含的线程数量应该尽可能多，以充分利用 GPU 的并行计算能力。

**GRID 线程数量计算公式：**
```
GRID 线程数量 = block 数量 × 每个 block 包含的线程数量
```

### 2.2 最大化策略

**1. 最大化 Block 数量**
- 根据数据规模和 GPU 硬件限制，尽可能多地启动 Block
- 确保有足够的 Block 来填充所有 SM（Streaming Multiprocessor）

**2. 合理选择每个 Block 的线程数**
- 在满足 1.1 节约束的前提下（≥64 且是 32 的倍数）
- 通常选择 128、256 或 512 线程以获得最佳性能

**3. 计算公式示例**
```cuda
// 假设数据规模为 dataSize，GPU 有 numSMs 个 SM
int threadsPerBlock = 256;  // 每个 block 256 线程
int blocks = (dataSize + threadsPerBlock - 1) / threadsPerBlock;

// 确保有足够的 block 来填充所有 SM
// 通常每个 SM 可以同时执行多个 block
int minBlocks = numSMs * 2;  // 至少每个 SM 2 个 block
if (blocks < minBlocks) {
    blocks = minBlocks;
}

// 最终 GRID 线程数量
int totalThreads = blocks * threadsPerBlock;
```

### 2.3 性能考量

| 因素 | 建议 |
|------|------|
| Block 数量 | 至少为 SM 数量的 2-4 倍 |
| 线程总数 | 尽可能多，但不要超过 GPU 最大线程数限制 |
| 占用率 | 目标 100% 占用率，通过调整 block 大小实现 |

### 2.4 示例代码

```cuda
// 获取设备属性
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
int numSMs = prop.multiProcessorCount;

// 配置 GRID
int threadsPerBlock = 256;
int blocks = (dataSize + threadsPerBlock - 1) / threadsPerBlock;

// 确保足够的并行度
int minBlocks = numSMs * 4;  // 每个 SM 至少 4 个 block
if (blocks < minBlocks) {
    blocks = minBlocks;
}

// 启动 kernel
kernel<<<blocks, threadsPerBlock>>>(...);
```
