#include <stdio.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "cuda_common.cuh"
#include "cooperative_groups.h"

namespace cg = cooperative_groups;


#define N 1024 * 1024 * 64  // 64M elements (128MB)
#define RUN_VERSION 4

#define BLOCK_SIZE 256
#define WARP_SIZE 32

#define CPU_CHECK 0

__device__ void wait_until_reaches(volatile int* counter, int target) {
    // wait counter reaches target
    while (atomicCAS((int*)counter, target, target) != target) {
        // nothing to do, spin wait
    }
}

// last float byte of temp_storage is the atomic counter
#define GET_ATOMIC_COUNTER(addr, offset, type) ((type*)((char*)(addr) + ((offset) - sizeof(type))))

// be launched with one block only
template <typename InputIteratorT, typename OutputIteratorT>
__global__ void block_reduce_v0(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = blockDim.x;
    share[tid_block] = 0.0f;

    // handle all data
    while (tid_global < num_items) {
        share[tid_block] += d_in[tid_global];
        tid_global += total_threads;
    }
    __syncthreads();

    // tree reduction
    for (int i = total_threads >> 1; i > 0; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }

    // write result to global tmp memory
    if (tid_block == 0) {
        *d_out = share[0];
        atomicAdd(atomic_counter, 1);
    }
    return;
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v0_native(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    //int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    //int grid_size = blockDim.x * gridDim.x;
    int data_per_thread = DIV_CEIL(num_items, blockDim.x);
    share[tid_block] = 0.0f;

    block_reduce_v0<<<1, blockDim.x, blockDim.x * sizeof(T)>>>(
        d_temp_storage, temp_storage_bytes,
        &d_in[tid_block * data_per_thread], &g_temp_storage[tid_block],
        data_per_thread, stream
    );

    // wait for all blocks to finish
    wait_until_reaches(atomic_counter, blockDim.x);

    share[tid_block] = g_temp_storage[tid_block];
    __syncthreads();

    // tree reduction
    for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *d_out = share[0];
    }
    return;
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v1_block(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    __shared__ volatile int counter_block;
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    // int grid_size = blockDim.x * gridDim.x;
    share[tid_block] = 0.0f;
    if (tid_global < num_items)
        share[tid_block] += d_in[tid_global];
    __syncthreads();

    // tree reduction
    for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }
    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[0];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();

    // wait for all blocks to finish
    // only one block can enter this section, and must all threads in this block enter this section
    // if all blocks enter this section, wait_until_reaches() maybe cause spin deadlock
    if (counter_block + 1 == gridDim.x) {
        //wait_until_reaches(atomic_counter, gridDim.x);

        share[tid_block] = 0.0f;
        // handle all block result
        for(int i = tid_block; i < gridDim.x; i+=blockDim.x){
            share[tid_block] += g_temp_storage[i];
        }
        __syncthreads();

        // tree reduction
        for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
            if(tid_block < i) {
                share[tid_block] += share[tid_block + i];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            *d_out = share[0];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
    }
    return;
}


template <typename InputIteratorT>
__device__ void warp_reduce(volatile InputIteratorT share, int offset)
{
    share[offset] += share[offset + 32];
    share[offset] += share[offset + 16];
    share[offset] += share[offset + 8];
    share[offset] += share[offset + 4];
    share[offset] += share[offset + 2];
    share[offset] += share[offset + 1];
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v2_unroll_last_warp(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    __shared__ volatile int counter_block;
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    // int grid_size = blockDim.x * gridDim.x;
    share[tid_block] = 0.0f;
    if (tid_global < num_items)
        share[tid_block] += d_in[tid_global];
    __syncthreads();

    // tree reduction
    for (int i = blockDim.x >> 1; i > 32; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }

    if (tid_block < 32)
        warp_reduce(share, tid_block);  

    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[0];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();

    // wait for all blocks to finish
    // only one block can enter this section, and must all threads in this block enter this section
    // if all blocks enter this section, wait_until_reaches() maybe cause spin deadlock
    if (counter_block + 1 == gridDim.x) {
        //wait_until_reaches(atomic_counter, gridDim.x);

        share[tid_block] = 0.0f;
        // handle all block result
        for(int i = tid_block; i < gridDim.x; i+=blockDim.x){
            share[tid_block] += g_temp_storage[i];
        }
        __syncthreads();

        // tree reduction
        for (int i = blockDim.x >> 1; i > 32; i >>= 1) {
            if(tid_block < i) {
                share[tid_block] += share[tid_block + i];
            }
            __syncthreads();
        }

        if (tid_block < 32)
            warp_reduce(share, tid_block);
        
        if (threadIdx.x == 0) {
            *d_out = share[0];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
    }
    return;
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v2_warp_reduce(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    __shared__ volatile int counter_block;
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T ext_share[];
    T *share = ext_share;


    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid_block >> 5;
    int tid_warp = tid_block & 31;
    int warp_size = blockDim.x >> 5;
    int smem_size_per_warp = 64 + 1;
    int warp_share_index = warp_id * smem_size_per_warp;
    int smem_final_warp_reduce_index = warp_size * smem_size_per_warp;
    // int grid_size = blockDim.x * gridDim.x;
    share[warp_share_index + tid_warp] = 0.0f;
    share[warp_share_index + tid_warp + warpSize] = 0.0f;
    if (tid_global < num_items)
        share[warp_share_index + tid_warp] += d_in[tid_global];
    __syncthreads();

    warp_reduce(share, warp_share_index + tid_warp);
    __syncthreads();

#if 0
    T tmp = 0.0f;
    if(warp_id == 0) {
        if (tid_warp == 0)
            tmp = share[warp_share_index];

        share[tid_block] = 0;
        share[tid_block + warpSize] = 0;

        if (tid_warp == 0)
            share[warp_id] = tmp;

        if (tid_warp < warp_size)
            share[tid_warp] = share[smem_size_per_warp * tid_warp];
    
        warp_reduce(share, warp_share_index + tid_warp);
    }
    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[0];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();
#else
    // warp reduce of last warp
    if (warp_id == 0) {
        share[smem_final_warp_reduce_index + tid_warp] = 0.0f;
        share[smem_final_warp_reduce_index + tid_warp + warpSize] = 0.0f;
        if (tid_warp < warp_size)
            share[smem_final_warp_reduce_index + tid_warp] = share[smem_size_per_warp * tid_warp];
        warp_reduce(share, smem_final_warp_reduce_index + tid_warp);
    }
    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[smem_final_warp_reduce_index];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();
#endif
    // wait for all blocks to finish
    // only one block can enter this section, and must all threads in this block enter this section
    // if all blocks enter this section, wait_until_reaches() maybe cause spin deadlock
    if (counter_block + 1 == gridDim.x) {
        //wait_until_reaches(atomic_counter, gridDim.x);

#if 0
        share[tid_block] = 0.0f;
        // handle all block result
        for(int i = tid_block; i < gridDim.x; i+=blockDim.x){
            share[tid_block] += g_temp_storage[i];
        }
        __syncthreads();

        // tree reduction
        for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
            if(tid_block < i) {
                share[tid_block] += share[tid_block + i];
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            *d_out = share[0];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
#else
        share[warp_share_index + tid_warp] = 0.0f;
        share[warp_share_index + tid_warp + warpSize] = 0.0f;
        for(int i = tid_block; i < gridDim.x; i+=blockDim.x){
            share[warp_share_index + tid_warp] += g_temp_storage[i];
        }
        __syncthreads();

        // caution: share pointer must be volatile, it may be optimized to register cache by compiler
        warp_reduce((volatile T*)share, warp_share_index + tid_warp);
        __syncthreads();

        if (warp_id == 0) {
            share[smem_final_warp_reduce_index + tid_warp] = 0.0f;
            share[smem_final_warp_reduce_index + tid_warp + warpSize] = 0.0f;
            if (tid_warp < warp_size)
                share[smem_final_warp_reduce_index + tid_warp] = share[smem_size_per_warp * tid_warp];
            warp_reduce(share, smem_final_warp_reduce_index + tid_warp);
        }
        if (threadIdx.x == 0) {
            *d_out = share[smem_final_warp_reduce_index];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
#endif

    }
    return;
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v3_vector_load(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    __shared__ volatile int counter_block;
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    // int grid_size = blockDim.x * gridDim.x;
    int gmem_index = tid_global << 2;
    int num_items_seg4 = (num_items >> 2) << 2;
    share[tid_block] = 0.0f;
    
    if (gmem_index < num_items_seg4) {
        float4 gval = *reinterpret_cast<float4*>(&d_in[gmem_index]);
        share[tid_block] += gval.x;
        share[tid_block] += gval.y;
        share[tid_block] += gval.z;
        share[tid_block] += gval.w;
        gmem_index += 4;
        // handle tail items
        // while (gmem_index >= num_items_seg4 && gmem_index < num_items) {
        //     share[tid_block] += d_in[gmem_index];
        //     gmem_index ++;
        // }
    }
    __syncthreads();

    // tree reduction
    for (int i = blockDim.x >> 1; i > 32; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }

    if (tid_block < 32)
        warp_reduce(share, tid_block);  

    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[0];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();

    // wait for all blocks to finish
    // only one block can enter this section, and must all threads in this block enter this section
    // if all blocks enter this section, wait_until_reaches() maybe cause spin deadlock
    if (counter_block + 1 == gridDim.x) {
        //wait_until_reaches(atomic_counter, gridDim.x);
        num_items = gridDim.x;
        num_items_seg4 = (num_items >> 2) << 2;
        gmem_index = tid_block << 2;
        share[tid_block] = 0.0f;
        int offset = blockDim.x << 2;
        // handle all block result
        while (gmem_index < num_items_seg4) {
            float4 gval = *reinterpret_cast<float4*>(&g_temp_storage[gmem_index]);
            share[tid_block] += gval.x;
            share[tid_block] += gval.y;
            share[tid_block] += gval.z;
            share[tid_block] += gval.w;
            gmem_index += offset;
        }
        __syncthreads();

        // tree reduction
        for (int i = blockDim.x >> 1; i > 32; i >>= 1) {
            if(tid_block < i) {
                share[tid_block] += share[tid_block + i];
            }
            __syncthreads();
        }

        if (tid_block < 32)
            warp_reduce(share, tid_block);
        
        if (threadIdx.x == 0) {
            *d_out = share[0];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
    }
    return;
}

template <typename InputIteratorT>
__device__ void warp_shuffle_reduce(volatile InputIteratorT share, int offset)
{
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    T val = share[offset];
    val += __shfl_down_sync(0xFFFFFFFF, val, 16);
    val += __shfl_down_sync(0xFFFFFFFF, val, 8);
    val += __shfl_down_sync(0xFFFFFFFF, val, 4);
    val += __shfl_down_sync(0xFFFFFFFF, val, 2);
    val += __shfl_down_sync(0xFFFFFFFF, val, 1);
    share[offset] = val;
}

template <typename InputIteratorT, typename OutputIteratorT>
__global__ void reduceSum_v4_warp_shuffle_reduce(
    void* d_temp_storage,
    size_t temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    int num_items,
    cudaStream_t stream = 0)
{
    (void)d_temp_storage;
    (void)temp_storage_bytes;
    (void)d_in;
    (void)d_out;
    (void)num_items;
    (void)stream;

    float *g_temp_storage = (float*)d_temp_storage;
    int *atomic_counter = GET_ATOMIC_COUNTER(d_temp_storage, temp_storage_bytes, int);
    __shared__ volatile int counter_block;
    using T = typename std::iterator_traits<InputIteratorT>::value_type;
    extern __shared__ T share[];

    int tid_block = threadIdx.x;
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    // int grid_size = blockDim.x * gridDim.x;
    int gmem_index = tid_global << 2;
    int num_items_seg4 = (num_items >> 2) << 2;
    share[tid_block] = 0.0f;
    
    if (gmem_index < num_items_seg4) {
        float4 gval = *reinterpret_cast<float4*>(&d_in[gmem_index]);
        share[tid_block] += gval.x + gval.y + gval.z + gval.w;
        gmem_index += 4;
        // handle tail items
        while (gmem_index >= num_items_seg4 && gmem_index < num_items) {
            share[tid_block] += d_in[gmem_index];
            gmem_index ++;
        }
    }
    __syncthreads();

    // tree reduction
    for (int i = blockDim.x >> 1; i > 16; i >>= 1) {
        if(tid_block < i) {
            share[tid_block] += share[tid_block + i];
        }
        __syncthreads();
    }

    if (tid_block < 32)
        warp_shuffle_reduce(share, tid_block);  

    // write result to global tmp memory
    if (tid_block == 0) {
        g_temp_storage[blockIdx.x] = share[0];
        counter_block = atomicAdd(atomic_counter, 1);
    }
    __syncthreads();

    // wait for all blocks to finish
    // only one block can enter this section, and must all threads in this block enter this section
    // if all blocks enter this section, wait_until_reaches() maybe cause spin deadlock
    if (counter_block + 1 == gridDim.x) {
        //wait_until_reaches(atomic_counter, gridDim.x);
        num_items = gridDim.x;
        num_items_seg4 = (num_items >> 2) << 2;
        gmem_index = tid_block << 2;
        share[tid_block] = 0.0f;
        int offset = blockDim.x << 2;
        // handle all block result
        while (gmem_index < num_items_seg4) {
            float4 gval = *reinterpret_cast<float4*>(&g_temp_storage[gmem_index]);
            share[tid_block] += gval.x + gval.y + gval.z + gval.w;
            gmem_index += offset;
        }
        __syncthreads();

        // tree reduction
        for (int i = blockDim.x >> 1; i > 16; i >>= 1) {
            if(tid_block < i) {
                share[tid_block] += share[tid_block + i];
            }
            __syncthreads();
        }

        if (tid_block < 32)
            warp_shuffle_reduce(share, tid_block);
        
        if (threadIdx.x == 0) {
            *d_out = share[0];
            // printf("atomic_counter = %d\n", *atomic_counter);
        }
    }
    return;
}



typedef float T;

// 方法一：thread 个线程，每个线程处理N/thread个元素,针对thread个线程进行reduce

int main() {
    cudaDeviceProperties();

    printf("N = %d (%.2f MB)\n", N, (float)N * sizeof(T) / (1024 * 1024));

    T *input_h, *output_h, *output_cpu, *output_cub;
    input_h = (T*)malloc(N * sizeof(T));
    output_h = (T*)malloc(sizeof(T));
    output_cpu = (T*)malloc(sizeof(T));
    output_cub = (T*)malloc(sizeof(T));

    memset(input_h, 0, N * sizeof(T));
    memset(output_h, 0, sizeof(*output_cpu));
    memset(output_cpu, 0, sizeof(*output_cpu));
    memset(output_cub, 0, sizeof(*output_cub));

    T *input_d, *output_d;
    CUDA_CALL( cudaMalloc(&input_d, N * sizeof(T)) );
    CUDA_CALL( cudaMalloc(&output_d, sizeof(T)) );

    CUDA_CALL( cudaMemset(input_d, 0, N * sizeof(T)) );
    CUDA_CALL( cudaMemset(output_d, 0, sizeof(T)) );
    
    //initialize input data
    for(int i=0;i<N;i++){
        input_h[i] = (T)(i % 100) / 100.0f;
        //input_h[i] = (T)(i % 100);
    }

    CUDA_CALL( cudaMemcpy(input_d, input_h, N * sizeof(T), cudaMemcpyHostToDevice) );

    void *tmp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    if (RUN_VERSION == 0)
    {
        // reduce sum
        // block size equal to thread size
        int threads_size = 1024;
        temp_storage_bytes = threads_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        {
            Recorder recorder("reduceSum_v0_native");
            reduceSum_v0_native<<<1, threads_size, threads_size * sizeof(T)>>>(tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );   
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    if (RUN_VERSION == 1)
    {
        // reduce sum
        // block size equal to thread size
        int threads_size = 512;
        int block_size = DIV_CEIL(N, threads_size);
        printf("block_size = %d\n", block_size);
        temp_storage_bytes = block_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
        {
            Recorder recorder("reduceSum_v1_block");
            reduceSum_v1_block<<<block_size, threads_size, threads_size * sizeof(T)>>>(tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    if (RUN_VERSION == 2)
    {
        // reduce sum
        // block size equal to thread size
        int threads_size = 512;
        int block_size = DIV_CEIL(N, threads_size);
        printf("block_size = %d\n", block_size);
        temp_storage_bytes = block_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
        {
            Recorder recorder("reduceSum_v2_unroll_last_warp");
            reduceSum_v2_unroll_last_warp<<<block_size, threads_size, threads_size * sizeof(T)>>>(tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    if (RUN_VERSION == 22222)
    {
        // warp reduce: the data per thread handle must be 2
        int threads_size = 512;
        int data_per_thread = 2;
        int block_size = DIV_CEIL(N, threads_size);
        int warp_size = threads_size >> 5;
        printf("block_size = %d\n", block_size);
        printf("warp_size = %d\n", warp_size);
        temp_storage_bytes = block_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
        {
            // the last 64 elements of share memory are used to warp reduce of last warp
            Recorder recorder("reduceSum_v2_warp_reduce");
            reduceSum_v2_warp_reduce<<<block_size, threads_size, 
                                    ((warp_size + 1) * (32 * 2 + 1) * sizeof(T))>>>
                                    (tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    if (RUN_VERSION == 3)
    {
        // reduce sum
        // block size equal to thread size
        int threads_size = 512;
        int block_size = DIV_CEIL(N, threads_size * 4);
        printf("block_size = %d\n", block_size);
        temp_storage_bytes = block_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
        {
            Recorder recorder("reduceSum_v3_vector_load");
            reduceSum_v3_vector_load<<<block_size, threads_size, threads_size * sizeof(T)>>>(tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }
    
    if (RUN_VERSION == 4)
    {
        // reduce sum
        // block size equal to thread size
        int threads_size = 512;
        int block_size = DIV_CEIL(N, threads_size * 4);
        printf("block_size = %d\n", block_size);
        temp_storage_bytes = block_size * sizeof(T) + sizeof(int);
        CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
        CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
        {
            Recorder recorder("reduceSum_v4_warp_shuffle_reduce");
            reduceSum_v4_warp_shuffle_reduce<<<block_size, threads_size, threads_size * sizeof(T)>>>(tmp_storage, temp_storage_bytes, input_d, output_d, N);
            CUDA_CHECK();
            CUDA_CALL( cudaDeviceSynchronize() );
        }
        
        CUDA_CALL( cudaMemcpy(output_h, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
        CUDA_CALL( cudaFree(tmp_storage) );
        tmp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    

#if CPU_CHECK
    reduceSum_cpu(tmp_storage, temp_storage_bytes, input_h, output_cpu, N);
    verifyResult(*output_h, *output_cpu, "cpu");
#endif

    // cub reduce sum
    CUDA_CALL( cub::DeviceReduce::Sum(tmp_storage, temp_storage_bytes, input_d, output_d, N) );
    CUDA_CALL( cudaMalloc(&tmp_storage, temp_storage_bytes) );
    CUDA_CALL( cudaMemset(tmp_storage, 0, temp_storage_bytes) );
    {
        Recorder recorder("cub::DeviceReduce::Sum");
        CUDA_CALL( cub::DeviceReduce::Sum(tmp_storage, temp_storage_bytes, input_d, output_d, N) );
        CUDA_CALL( cudaDeviceSynchronize() );
    }
    CUDA_CALL( cudaMemcpy(output_cub, output_d, sizeof(T), cudaMemcpyDeviceToHost) );
    verifyResult(*output_h, *output_cub, "cub");

    CUDA_CALL( cudaFree(tmp_storage) );
    CUDA_CALL( cudaFree(input_d) );
    CUDA_CALL( cudaFree(output_d) );
    free(output_cpu);
    free(output_cub);
    free(input_h);
    free(output_h);

    return 0;
}
