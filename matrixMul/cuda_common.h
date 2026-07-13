#ifndef CUDA_COMMON_H
#define CUDA_COMMON_H


#include <cuda_runtime.h>



#ifdef DEBUG
#define CUDA_CALL(F) if ((F) != cudaSuccess) \
    {printf("CUDA_ERROR [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(cudaGetLastError())); \
    exit(-1);}
#define CUDA_CHECK() if ((cudaPeekAtLastError()) != cudaSuccess) \
    {printf("CUDA_ERROR [%s:%d]: %s\n", __FILE__, __LINE__-1, cudaGetErrorString(cudaGetLastError())); \
    exit(-1);}
#define CUBLAS_CHECK(status) if ((status) != CUBLAS_STATUS_SUCCESS) \
    {printf("CUBLAS_ERROR [%s:%d]: %s\n", __FILE__, __LINE__, cublasGetStatusString(status)); exit(-1);}
#else
#define CUDA_CALL(F) (F)
#define CUDA_CHECK()
#define CUBLAS_CHECK(status) (status)
#endif

#define ROW_MAJOR_INDEX(row, col, ld) ((row) * (ld) + (col))
#define COLUMN_MAJOR_INDEX(row, col, ld) ((col) * (ld) + (row))


cudaDeviceProp cudaDeviceProperties() {
    static cudaDeviceProp prop = {0};
    if (prop.major == 0) {
        cudaGetDeviceProperties(&prop, 0);
        CUDA_CHECK();
        printf("########## Device properties ##########\n");
        printf("Device name: %s\n", prop.name);
        printf("Device compute capability: %d.%d\n", prop.major, prop.minor);
        printf("Device multi processor count: %d\n", prop.multiProcessorCount);
        printf("Device shared memory per multi processor: %d bytes\n", (int)prop.sharedMemPerMultiprocessor);
        printf("Device max blocks per multi processor: %d\n", prop.maxBlocksPerMultiProcessor);
        printf("Device max threads per multi processor: %d\n", prop.maxThreadsPerMultiProcessor);
        printf("Device max threads per block: %d\n", prop.maxThreadsPerBlock);
        printf("Max shared memory per block: %zu bytes\n", prop.sharedMemPerBlockOptin);
        printf("Device shared memory per block: %d bytes\n", (int)prop.sharedMemPerBlock);
        printf("Device registers per block: %d\n", prop.regsPerBlock);
        printf("#######################################\n");
    }
    return prop;
}


void matrixMul_cpu(cublasHandle_t handle,
                                cublasOperation_t transa,
                                cublasOperation_t transb,
                                int M,
                                int N,
                                int K,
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

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[ROW_MAJOR_INDEX(i, k, lda)] * B[ROW_MAJOR_INDEX(k, j, ldb)];
            C[ROW_MAJOR_INDEX(i, j, ldc)] = C[ROW_MAJOR_INDEX(i, j, ldc)] * beta;
            C[ROW_MAJOR_INDEX(i, j, ldc)] += sum * alpha;
        }
}

// print matrix
void printMatrix(float *matrix, int M, int N) {
    for (int i = 0; i < M; i++) {
        printf("[");
        for (int j = 0; j < N; j++) {
            printf("%8.2f ", matrix[i * N + j]);
        }
        printf("]\n");
    }
}

// verify matrix multiplication result
bool verifyMatrix(float *matrix_c, float *matrix_cublas, int M, int N) {
    printf("Verifying results...\n");
    bool pass = true;
    int errors = 0;
    int maxErrorsToShow = 5;
    float maxDiff = 0.0f;
    
    for (int i = 0; i < M && errors < maxErrorsToShow; i++) {
        for (int j = 0; j < N && errors < maxErrorsToShow; j++) {
            float diff = fabsf(matrix_c[ROW_MAJOR_INDEX(i, j, N)] - matrix_cublas[ROW_MAJOR_INDEX(i, j, N)]);
            maxDiff = fmaxf(maxDiff, diff);
            // // printf("Check at [%d][%d]: native=%.2f, cublas=%.2f, diff=%.2f\n",
            // //                i, j, matrix_c[ROW_MAJOR_INDEX(i, j, N)], matrix_cublas[ROW_MAJOR_INDEX(i, j, N)], diff);
            if (diff > 0.01f) {
                pass = false;
                errors++;
                if (errors <= maxErrorsToShow) {
                    printf("Error at [%d][%d]: native=%.2f, cublas=%.2f, diff=%.2f\n",
                           i, j, matrix_c[ROW_MAJOR_INDEX(i, j, N)], matrix_cublas[ROW_MAJOR_INDEX(i, j, N)], diff);
                }
            }
        }
    }
    printf("Max diff: %8.6f\n", maxDiff);

    // 输出结果
    if (pass) {
        printf("Matrix mul pass.\n");
        return true;
    } else {
        printf("Matrix mul fail.\n");
        return false;
    }
}

#endif