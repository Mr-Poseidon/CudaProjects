#include <stdio.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "cuda_common.h"


#define MATRIX_M 4096
#define MATRIX_K 4096
#define MATRIX_N 4096

#define SHARE_TILE_SIZE 16
#define DATA_PER_THREAD 2

#define CPU_CHECK 0
#define PRINT_MATRIX 0


#define DIV_CEIL(a, b) (((a) + (b) - 1) / (b))
#define DIV_FLOOR(a, b) ((a) / (b))


// note：raw-major change to column-major equal to once transpose
//       leading dimension no change.
//       column-major leading dimension is row-major‘s row dimension.

// data matrix bigger than thread matrix
// thread matrix bigger than data matrix
// think about thread first, then think about block if necessary
// The parameter is the transposed value
__global__ void matrixMul_v0_naive(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                const float* A,
                                int lda,
                                const float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        double sum = 0;
        // double pre_sum = 0;
        for (int i = 0; i < k; i++) {
            // attention: column-major leading dimension is row
            sum += A[COLUMN_MAJOR_INDEX(row, i, lda)] * B[COLUMN_MAJOR_INDEX(i, col, ldb)];
        }
        C[COLUMN_MAJOR_INDEX(row, col, ldc)] = C[COLUMN_MAJOR_INDEX(row, col, ldc)] * beta;
        C[COLUMN_MAJOR_INDEX(row, col, ldc)] += sum * alpha;
    }
}

// Implement naive matrix multiplication using the tile idea
__global__ void matrixMul_v1_naive_tile(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                const float* A,
                                int lda,
                                const float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        int tile_step = 0;
        double sum = 0;
        for(int tile = 1; tile <= DIV_CEIL(k, SHARE_TILE_SIZE); tile++) {
            // double pre_sum = 0;
            while ( tile_step < tile * SHARE_TILE_SIZE && tile_step < k) {
                // attention: column-major leading dimension is row
                sum += A[COLUMN_MAJOR_INDEX(row, tile_step, lda)] * B[COLUMN_MAJOR_INDEX(tile_step, col, ldb)];
                tile_step++;
            }
        }

        C[COLUMN_MAJOR_INDEX(row, col, ldc)] = C[COLUMN_MAJOR_INDEX(row, col, ldc)] * beta;
        C[COLUMN_MAJOR_INDEX(row, col, ldc)] += sum * alpha;
    }
}



__global__ void matrixMul_v2_coalesced_and_shared(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                const float* A,
                                int lda,
                                const float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;
    
    extern __shared__ float B_shared[];

    // threadBlock[x][y][z] column-major layout x is last dimension
    // threadIdx.x is preferentially grouped into a warp
    // col decide by threadIdx.x to achieve coalesced memory access
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    double sum = 0;
    int tile_size = blockDim.y;
    int tile_step = 0;


    for(int tile = 0; tile < DIV_CEIL(k, tile_size); tile++) {
        int tile_bx = threadIdx.y + tile * tile_size;
        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n)
            B_shared[COLUMN_MAJOR_INDEX(threadIdx.y, threadIdx.x, blockDim.y + 1)] = B[COLUMN_MAJOR_INDEX(tile_bx, col, ldb)];
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();

        if (row < m && col < n) {
            while (tile_step < (tile + 1) * tile_size && tile_step < k) {
                sum += A[COLUMN_MAJOR_INDEX(row, tile_step, lda)] * B_shared[COLUMN_MAJOR_INDEX(tile_step % tile_size, threadIdx.x, blockDim.y + 1)];
                tile_step++;
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();
    }
    
    if (row < m && col < n) {
        C[COLUMN_MAJOR_INDEX(row, col, ldc)] = C[COLUMN_MAJOR_INDEX(row, col, ldc)] * beta;
        C[COLUMN_MAJOR_INDEX(row, col, ldc)] += sum * alpha;
    }
}

__global__ void matrixMul_v3_all_shared(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                const float* A,
                                int lda,
                                const float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;
    
    // colume padding (blockDim.x + 1) can fix shared memory bank conflict
    extern __shared__ float shared[];
    float* A_shared = shared;
    float* B_shared = A_shared + ROW_MAJOR_INDEX(blockDim.y, blockDim.x, blockDim.x + 1);

    // threadBlock[x][y][z] column-major layout x is last dimension
    // threadIdx.x is preferentially grouped into a warp
    // col decide by threadIdx.x to achieve coalesced memory access
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0;
    int tile_size = blockDim.y;
    int tile_step = 0;

    for(int tile = 0; tile < DIV_CEIL(k, tile_size); tile++) {
        int tile_ay = threadIdx.x + tile * tile_size;
        int tile_bx = threadIdx.y + tile * tile_size;
        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n) {
            A_shared[ROW_MAJOR_INDEX(threadIdx.y, threadIdx.x, blockDim.x)] = A[ROW_MAJOR_INDEX(row, tile_ay, lda)];
            B_shared[ROW_MAJOR_INDEX(threadIdx.y, threadIdx.x, blockDim.x)] = B[ROW_MAJOR_INDEX(tile_bx, col, ldb)];
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();

        if (row < m && col < n) {
            while (tile_step < (tile + 1) * tile_size && tile_step < k) {
                sum += A_shared[ROW_MAJOR_INDEX(threadIdx.y, tile_step % tile_size, blockDim.x)] * B_shared[ROW_MAJOR_INDEX(tile_step % tile_size, threadIdx.x, blockDim.x)];
                tile_step++;
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();
    }
    
    if (row < m && col < n) {
        C[ROW_MAJOR_INDEX(row, col, ldc)] = sum * alpha + C[ROW_MAJOR_INDEX(row, col, ldc)] * beta;
    }
}

__device__ void matrixMul_v4_vectorized_load_float4(float* A_ptr, float4 B_ptr) {
    A_ptr[0] = B_ptr.x;
    A_ptr[1] = B_ptr.y;
    A_ptr[2] = B_ptr.z;
    A_ptr[3] = B_ptr.w;
}

__global__ void matrixMul_v4_vectorized_load(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                float* A,
                                int lda,
                                float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;
    
    // colume padding (blockDim.x + 1) can fix shared memory bank conflict
    extern __shared__ float shared[];
    float* A_shared = shared;
    float* B_shared = A_shared + ROW_MAJOR_INDEX(SHARE_TILE_SIZE, SHARE_TILE_SIZE, SHARE_TILE_SIZE + 4);

    // threadBlock[x][y][z] column-major layout x is last dimension
    // threadIdx.x is preferentially grouped into a warp
    // col decide by threadIdx.x to achieve coalesced memory access
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * DATA_PER_THREAD;// 0, 4, 8, 12, ...
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * DATA_PER_THREAD;

    float sum[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    int share_tile_size = SHARE_TILE_SIZE;

    for(int share_tile_idx = 0; share_tile_idx < DIV_CEIL(k, share_tile_size); share_tile_idx++) {
        int tile_a_col = threadIdx.x * DATA_PER_THREAD + share_tile_idx * share_tile_size;// 0, 4, 8, 12, ...
        int tile_b_row = threadIdx.y * DATA_PER_THREAD + share_tile_idx * share_tile_size;

        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n) {
            for (int i = 0; i < DATA_PER_THREAD; i++) {
                // row : vectorized load, col : loop load
                *reinterpret_cast<float4*>(&A_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 4)]) 
                    = *reinterpret_cast<float4*>(&A[ROW_MAJOR_INDEX(row + i, tile_a_col, lda)]);
                *reinterpret_cast<float4*>(&B_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 4)]) 
                    = *reinterpret_cast<float4*>(&B[ROW_MAJOR_INDEX(tile_b_row + i, col, ldb)]);
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();

        if (row < m && col < n) {
            for(int i = 0;i < DATA_PER_THREAD; i++) {
                for(int j = 0;j < DATA_PER_THREAD; j++) {
                    for(int k = 0; k < share_tile_size; k++)
                        sum[i][j] += A_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, k, SHARE_TILE_SIZE + 4)] * B_shared[ROW_MAJOR_INDEX(k, threadIdx.x * DATA_PER_THREAD + j, SHARE_TILE_SIZE + 4)];
                }
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();
    }
    
    if (row < m && col < n) {
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            for(int j = 0;j < DATA_PER_THREAD;j++) {
                sum[i][j] = sum[i][j] * alpha + C[ROW_MAJOR_INDEX(row + i, col + j, ldc)] * beta;
            }
        }
    }
    __syncthreads();

    if (row < m && col < n) {
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            *reinterpret_cast<float4*>(&C[ROW_MAJOR_INDEX(row + i, col, ldc)]) = *reinterpret_cast<float4*>(&sum[i][0]);
        }
    }
}

__global__ void matrixMul_v5_register(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                float* A,
                                int lda,
                                float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;
    
    // colume padding (blockDim.x + 1) can fix shared memory bank conflict
    extern __shared__ float shared[];
    float* A_shared = shared;
    float* B_shared = A_shared + ROW_MAJOR_INDEX(SHARE_TILE_SIZE, SHARE_TILE_SIZE, SHARE_TILE_SIZE + 4);

    // threadBlock[x][y][z] column-major layout x is last dimension
    // threadIdx.x is preferentially grouped into a warp
    // col decide by threadIdx.x to achieve coalesced memory access
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * DATA_PER_THREAD;// 0, 4, 8, 12, ...
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * DATA_PER_THREAD;

    float A_reg[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    float B_reg[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    float sum[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    int share_tile_size = SHARE_TILE_SIZE;

    for(int share_tile_idx = 0; share_tile_idx < DIV_CEIL(k, share_tile_size); share_tile_idx++) {
        int tile_a_col = threadIdx.x * DATA_PER_THREAD + share_tile_idx * share_tile_size;// 0, 4, 8, 12, ...
        int tile_b_row = threadIdx.y * DATA_PER_THREAD + share_tile_idx * share_tile_size;

        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n) {
            for (int i = 0; i < DATA_PER_THREAD; i++) {
                // row : vectorized load, col : loop load
                *reinterpret_cast<float4*>(&A_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 4)]) 
                    = *reinterpret_cast<float4*>(&A[ROW_MAJOR_INDEX(row + i, tile_a_col, lda)]);
                *reinterpret_cast<float4*>(&B_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 4)]) 
                    = *reinterpret_cast<float4*>(&B[ROW_MAJOR_INDEX(tile_b_row + i, col, ldb)]);
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();

        if (row < m && col < n) {
            for (int reg_tile_idx = 0; reg_tile_idx < DIV_CEIL(share_tile_size, DATA_PER_THREAD); reg_tile_idx++) {
                int reg_tile_offset = reg_tile_idx * DATA_PER_THREAD;
                for(int i = 0;i < DATA_PER_THREAD; i++) {
                    *reinterpret_cast<float4*>(&A_reg[i][0]) = *reinterpret_cast<float4*>(&A_shared[ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, reg_tile_offset, SHARE_TILE_SIZE + 4)]);
                    *reinterpret_cast<float4*>(&B_reg[i][0]) = *reinterpret_cast<float4*>(&B_shared[ROW_MAJOR_INDEX(reg_tile_offset + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 4)]);
                }
                for(int i = 0;i < DATA_PER_THREAD; i++) {
                    for(int j = 0;j < DATA_PER_THREAD; j++) {
                        for(int k = 0; k < DATA_PER_THREAD; k++)
                            sum[i][j] += A_reg[i][k] * B_reg[k][j];
                    }
                }
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();
    }
    
    if (row < m && col < n) {
        // vectorized load C
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            *reinterpret_cast<float4*>(&A_reg[i][0]) = *reinterpret_cast<float4*>(&C[ROW_MAJOR_INDEX(row + i, col, ldc)]);
        }
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            for(int j = 0;j < DATA_PER_THREAD;j++) {
                sum[i][j] = sum[i][j] * alpha + A_reg[i][j] * beta;
            }
        }
    }
    __syncthreads();

    if (row < m && col < n) {
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            *reinterpret_cast<float4*>(&C[ROW_MAJOR_INDEX(row + i, col, ldc)]) = *reinterpret_cast<float4*>(&sum[i][0]);
        }
    }
}

__global__ void matrixMul_v6_double_buffer_prefetch(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int m,
                                int n,
                                int k,
                                const float alpha, // no use pointer temporary
                                float* A,
                                int lda,
                                float* B,
                                int ldb,
                                const float beta, // no use pointer temporary
                                float* C,
                                int ldc) {
    (void)handle;
    (void)transa;
    (void)transb;
    
    // colume padding (blockDim.x + 1) can fix shared memory bank conflict
    extern __shared__ float shared[];
    float *A_shared[2], *B_shared[2];
    A_shared[0] = shared;
    B_shared[0] = A_shared[0] + ROW_MAJOR_INDEX(SHARE_TILE_SIZE, SHARE_TILE_SIZE, SHARE_TILE_SIZE + 2);
    A_shared[1] = B_shared[0] + ROW_MAJOR_INDEX(SHARE_TILE_SIZE, SHARE_TILE_SIZE, SHARE_TILE_SIZE + 2);
    B_shared[1] = A_shared[1] + ROW_MAJOR_INDEX(SHARE_TILE_SIZE, SHARE_TILE_SIZE, SHARE_TILE_SIZE + 2);

    // threadBlock[x][y][z] column-major layout x is last dimension
    // threadIdx.x is preferentially grouped into a warp
    // col decide by threadIdx.x to achieve coalesced memory access
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * DATA_PER_THREAD;// 0, 4, 8, 12, ...
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * DATA_PER_THREAD;

    float A_reg[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    float B_reg[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    float sum[DATA_PER_THREAD][DATA_PER_THREAD] = {0.0f};
    int share_tile_size = SHARE_TILE_SIZE;

    // prefetch A_shared B_shared
    int next_shared_tile_idx = 0;
    {
        int tile_a_col = threadIdx.x * DATA_PER_THREAD;// 0, 4, 8, 12, ...
        int tile_b_row = threadIdx.y * DATA_PER_THREAD;

        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n) {
            for (int i = 0; i < DATA_PER_THREAD; i++) {
                // row : vectorized load, col : loop load
                *reinterpret_cast<float2*>(&A_shared[next_shared_tile_idx][ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 2)]) 
                    = *reinterpret_cast<float2*>(&A[ROW_MAJOR_INDEX(row + i, tile_a_col, lda)]);
                *reinterpret_cast<float2*>(&B_shared[next_shared_tile_idx][ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 2)]) 
                    = *reinterpret_cast<float2*>(&B[ROW_MAJOR_INDEX(tile_b_row + i, col, ldb)]);
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        next_shared_tile_idx ++;
        __syncthreads();
    }

    for(int share_tile_idx = 0; share_tile_idx < DIV_CEIL(k, share_tile_size); share_tile_idx++) {
        // prefetch A_shared B_shared
        int tile_a_col = threadIdx.x * DATA_PER_THREAD + next_shared_tile_idx * share_tile_size;// 0, 4, 8, 12, ...
        int tile_b_row = threadIdx.y * DATA_PER_THREAD + next_shared_tile_idx * share_tile_size;
        // The purpose of limiting the range is to avoid memory access violations
        if (row < m && col < n && next_shared_tile_idx < DIV_CEIL(k, share_tile_size)) {
            for (int i = 0; i < DATA_PER_THREAD; i++) {
                // row : vectorized load, col : loop load
                *reinterpret_cast<float2*>(&A_shared[next_shared_tile_idx%2][ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 2)]) 
                    = *reinterpret_cast<float2*>(&A[ROW_MAJOR_INDEX(row + i, tile_a_col, lda)]);
                *reinterpret_cast<float2*>(&B_shared[next_shared_tile_idx%2][ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 2)]) 
                    = *reinterpret_cast<float2*>(&B[ROW_MAJOR_INDEX(tile_b_row + i, col, ldb)]);
            }
        }
        next_shared_tile_idx ++;

        if (row < m && col < n) {
            for (int reg_tile_idx = 0; reg_tile_idx < DIV_CEIL(share_tile_size, DATA_PER_THREAD); reg_tile_idx++) {
                int reg_tile_offset = reg_tile_idx * DATA_PER_THREAD;
                for(int i = 0;i < DATA_PER_THREAD; i++) {
                    *reinterpret_cast<float2*>(&A_reg[i][0]) = *reinterpret_cast<float2*>(&A_shared[share_tile_idx%2][ROW_MAJOR_INDEX(threadIdx.y * DATA_PER_THREAD + i, reg_tile_offset, SHARE_TILE_SIZE + 2)]);
                    *reinterpret_cast<float2*>(&B_reg[i][0]) = *reinterpret_cast<float2*>(&B_shared[share_tile_idx%2][ROW_MAJOR_INDEX(reg_tile_offset + i, threadIdx.x * DATA_PER_THREAD, SHARE_TILE_SIZE + 2)]);
                }
                for(int i = 0;i < DATA_PER_THREAD; i++) {
                    for(int j = 0;j < DATA_PER_THREAD; j++) {
                        for(int k = 0; k < DATA_PER_THREAD; k++)
                            sum[i][j] += A_reg[i][k] * B_reg[k][j];
                    }
                }
            }
        }
        // __syncthreads cannot be used within an if statement, avoid thread deadlock
        __syncthreads();
    }
    
    if (row < m && col < n) {
        // vectorized load C
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            *reinterpret_cast<float2*>(&A_reg[i][0]) = *reinterpret_cast<float2*>(&C[ROW_MAJOR_INDEX(row + i, col, ldc)]);
        }
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            for(int j = 0;j < DATA_PER_THREAD;j++) {
                sum[i][j] = sum[i][j] * alpha + A_reg[i][j] * beta;
            }
        }
    }
    __syncthreads();

    if (row < m && col < n) {
        for(int i = 0;i < DATA_PER_THREAD; i++) {
            *reinterpret_cast<float2*>(&C[ROW_MAJOR_INDEX(row + i, col, ldc)]) = *reinterpret_cast<float2*>(&sum[i][0]);
        }
    }
}

int main() {
    cudaDeviceProperties();

    float *matrix_a, *matrix_b, *matrix_c, *matrix_cublas, *matrix_c_cpu;
    float *matrix_da, *matrix_db, *matrix_dc, *matrix_dcublas;

    // Allocate host memory
    matrix_a = (float *)malloc(MATRIX_M * MATRIX_K * sizeof(float));
    matrix_b = (float *)malloc(MATRIX_N * MATRIX_K * sizeof(float));
    matrix_c = (float *)malloc(MATRIX_M * MATRIX_N * sizeof(float));
    matrix_cublas = (float *)malloc(MATRIX_M * MATRIX_N * sizeof(float));
    matrix_c_cpu = (float *)malloc(MATRIX_M * MATRIX_N * sizeof(float));

    memset(matrix_a, 0, MATRIX_M * MATRIX_K * sizeof(float));
    memset(matrix_b, 0, MATRIX_N * MATRIX_K * sizeof(float));
    memset(matrix_c, 0, MATRIX_M * MATRIX_N * sizeof(float));
    memset(matrix_cublas, 0, MATRIX_M * MATRIX_N * sizeof(float));
    memset(matrix_c_cpu, 0, MATRIX_M * MATRIX_N * sizeof(float));


    // Allocate device memory
    CUDA_CALL( cudaMalloc(&matrix_da, MATRIX_M * MATRIX_K * sizeof(float)) );
    CUDA_CALL( cudaMalloc(&matrix_db, MATRIX_N * MATRIX_K * sizeof(float)) );
    CUDA_CALL( cudaMalloc(&matrix_dc, MATRIX_M * MATRIX_N * sizeof(float)) );
    CUDA_CALL( cudaMalloc(&matrix_dcublas, MATRIX_M * MATRIX_N * sizeof(float)) );

    CUDA_CALL( cudaMemset(matrix_da, 0, MATRIX_M * MATRIX_K * sizeof(float)) );
    CUDA_CALL( cudaMemset(matrix_db, 0, MATRIX_N * MATRIX_K * sizeof(float)) );
    CUDA_CALL( cudaMemset(matrix_dc, 0, MATRIX_M * MATRIX_N * sizeof(float)) );
    CUDA_CALL( cudaMemset(matrix_dcublas, 0, MATRIX_M * MATRIX_N * sizeof(float)) );

    printf("Initializing input matrices...\n");
    for (int i = 0; i < MATRIX_M * MATRIX_K; i++) {
        matrix_a[i] = (float)(i % 100) / 100.0f;
    }
    for (int i = 0; i < MATRIX_N * MATRIX_K; i++) {
        matrix_b[i] = (float)(i % 100) / 100.0f;
    }
    for (int i = 0; i < MATRIX_M * MATRIX_N; i++) {
        matrix_c[i] = 1.0f;
    }
    for (int i = 0; i < MATRIX_M * MATRIX_N; i++) {
        matrix_cublas[i] = 1.0f;
    }
    for (int i = 0; i < MATRIX_M * MATRIX_N; i++) {
        matrix_c_cpu[i] = 1.0f;
    }

    // Kernel configuration
    // 16 * 16 can improve 50% occupancy than 32 * 32, make theoratical occupancy achieve 100%
    dim3 threads(SHARE_TILE_SIZE / DATA_PER_THREAD, SHARE_TILE_SIZE / DATA_PER_THREAD);
    // using block size to cover all matrix elements
    dim3 blocks(DIV_CEIL(MATRIX_N, SHARE_TILE_SIZE),
                DIV_CEIL(MATRIX_M, SHARE_TILE_SIZE));
    float alpha = 1.0f;
    float beta = 0.0f;

    cudaEvent_t start, end;
    CUDA_CALL( cudaEventCreate(&start) );
    CUDA_CALL( cudaEventCreate(&end) );
    float time_ms = 0.0f;

    printf("Copying input data to device...\n");
    CUDA_CALL( cudaMemcpy(matrix_da, matrix_a, MATRIX_M * MATRIX_K * sizeof(float), cudaMemcpyHostToDevice) );
    CUDA_CALL( cudaMemcpy(matrix_db, matrix_b, MATRIX_N * MATRIX_K * sizeof(float), cudaMemcpyHostToDevice) );
    CUDA_CALL( cudaMemcpy(matrix_dc, matrix_c, MATRIX_M * MATRIX_N * sizeof(float), cudaMemcpyHostToDevice) );
    CUDA_CALL( cudaMemcpy(matrix_dcublas, matrix_cublas, MATRIX_M * MATRIX_N * sizeof(float), cudaMemcpyHostToDevice) );

#if CPU_CHECK
    printf("Executing cpu matrix multiplication...\n");
    matrixMul_cpu(nullptr,
                CUBLAS_OP_N, CUBLAS_OP_N,
                MATRIX_M, MATRIX_N, MATRIX_K,
                alpha,
                matrix_a, MATRIX_K,
                matrix_b, MATRIX_N,
                beta,
                matrix_c_cpu, MATRIX_N);
#endif

    printf("Executing native matrix multiplication...\n");
    CUDA_CALL( cudaEventRecord(start, 0) );
    printf("Shared memory per block: %d\n", (int)(SHARE_TILE_SIZE * (SHARE_TILE_SIZE + DATA_PER_THREAD) * sizeof(float) * 4));
    matrixMul_v6_double_buffer_prefetch<<<blocks, threads, SHARE_TILE_SIZE * (SHARE_TILE_SIZE + DATA_PER_THREAD) * sizeof(float) * 4>>>(nullptr,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         MATRIX_N, MATRIX_M, MATRIX_K,
                         alpha,
                         matrix_db, MATRIX_N,
                         matrix_da, MATRIX_K,
                         beta,
                         matrix_dc, MATRIX_N);
    CUDA_CHECK();
    CUDA_CALL( cudaDeviceSynchronize() );
    CUDA_CALL( cudaEventRecord(end, 0) );
    CUDA_CALL( cudaEventSynchronize(end) );
    CUDA_CALL( cudaEventElapsedTime(&time_ms, start, end) );
    printf("Naive matrix multiplication time: %f ms\n", time_ms);

    printf("Copying results to host...\n");
    CUDA_CALL( cudaMemcpy(matrix_c, matrix_dc, MATRIX_M * MATRIX_N * sizeof(float), cudaMemcpyDeviceToHost) );

#if CPU_CHECK
    bool pass = verifyMatrix(matrix_c, matrix_c_cpu, MATRIX_M, MATRIX_N);
    if (!pass) {
        printf("Verify cpu and native matrix multiplication fail.\n");
        goto out;
    }
#endif

    // call cublas matrix multiplication
    printf("Executing cuBLAS matrix multiplication...\n");
    cublasHandle_t handle;
    cublasStatus_t status;
    status = cublasCreate(&handle);
    CUBLAS_CHECK(status);

    // warmup cublas
    cublasSgemm(handle,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         MATRIX_N, MATRIX_M, MATRIX_K,
                         &alpha,
                         matrix_db, MATRIX_N,
                         matrix_da, MATRIX_K,
                         &beta,
                         matrix_dcublas, MATRIX_N);
    
    CUDA_CALL( cudaEventRecord(start, 0) );
    status = cublasSgemm(handle,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         MATRIX_N, MATRIX_M, MATRIX_K,
                         &alpha,
                         matrix_db, MATRIX_N,
                         matrix_da, MATRIX_K,
                         &beta,
                         matrix_dcublas, MATRIX_N);
    CUDA_CALL( cudaEventRecord(end, 0) );
    CUBLAS_CHECK(status);
    status = cublasDestroy(handle);
    CUBLAS_CHECK(status);
    CUDA_CALL( cudaEventSynchronize(end) );
    CUDA_CALL( cudaEventElapsedTime(&time_ms, start, end) );
    printf("cuBLAS matrix multiplication time: %f ms\n", time_ms);

    CUDA_CALL( cudaMemcpy(matrix_cublas, matrix_dcublas, MATRIX_M * MATRIX_N * sizeof(float), cudaMemcpyDeviceToHost) );

#if PRINT_MATRIX
    // Print matrix_a
    printMatrix(matrix_a, MATRIX_M, MATRIX_K);
    printf("\n");
    // Print matrix_b
    printMatrix(matrix_b, MATRIX_K, MATRIX_N);
    printf("\n");
    // Print result
    printf("Native result:\n");
    printMatrix(matrix_c, MATRIX_M, MATRIX_N);
    printf("\n");
    // Print cpu result
    printf("cpu result:\n");
    printMatrix(matrix_c_cpu, MATRIX_M, MATRIX_N);
    printf("\n");
    // Print cuBLAS result
    printf("cuBLAS result:\n");
    printMatrix(matrix_cublas, MATRIX_M, MATRIX_N);
#endif

    // Verify result
    verifyMatrix(matrix_c, matrix_cublas, MATRIX_M, MATRIX_N);

out:
    // Free memory
    free(matrix_a);
    free(matrix_b);
    free(matrix_c);
    free(matrix_cublas);
    free(matrix_c_cpu);
    CUDA_CALL( cudaFree(matrix_da) );
    CUDA_CALL( cudaFree(matrix_db) );
    CUDA_CALL( cudaFree(matrix_dc) );
    CUDA_CALL( cudaFree(matrix_dcublas) );

    return 0;
}