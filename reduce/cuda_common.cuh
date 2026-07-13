#ifndef CUDA_COMMON_CUH
#define CUDA_COMMON_CUH

#pragma once

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef DEBUG
#define CUDA_CALL(F) if ((F) != cudaSuccess) \
    {printf("CUDA_ERROR [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(cudaGetLastError())); \
    exit(-1);}
#define CUDA_CHECK() if ((cudaPeekAtLastError()) != cudaSuccess) \
    {printf("CUDA_ERROR [%s:%d]: %s\n", __FILE__, __LINE__-1, cudaGetErrorString(cudaGetLastError())); \
    exit(-1);}
#else
#define CUDA_CALL(F) (F)
#define CUDA_CHECK()
#endif

#define DIV_CEIL(a, b) (((a) + (b) - 1) / (b))
#define DIV_FLOOR(a, b) ((a) / (b))

// Get and print device properties
cudaDeviceProp cudaDeviceProperties() {
    static cudaDeviceProp prop = {0};
    if (prop.major == 0) {
        cudaGetDeviceProperties(&prop, 0);
        CUDA_CHECK();
        printf("########## Device properties ##########\n");
        printf("Device name: %s\n", prop.name);
        printf("Device compute capability: %d.%d\n", prop.major, prop.minor);
        printf("########## Device bandwidth  ##########\n");
        printf("Memory Clock: %.2f GHz\n", prop.memoryClockRate / 1e6);   // kHz → GHz
        printf("Bus Width: %d bits\n", prop.memoryBusWidth);
        printf("Peak BW: %.2f GB/s\n", 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6);
        printf("########## Device other      ##########\n");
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

// CPU reduce sum for result verification
template <typename InputIteratorT, typename OutputIteratorT>
void reduceSum_cpu(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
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

    memset(d_out, 0, sizeof(*d_out));
    for (int i = 0; i < num_items; i++) {
        *d_out += d_in[i];
    }
    return;
}

// Verify GPU reduce result correctness
bool verifyResult(float native_result, float target_result, const char* verify_name = "") {
    printf("Verifying %s result...\n", verify_name);
    float diff = fabsf(target_result - native_result);
    float relErr = diff / (fabsf(native_result) + 1e-6f);
    printf("native result: %f, target result: %f, diff: %f, relErr: %f\n",
           native_result, target_result, diff, relErr);

    // Allow some tolerance due to different floating-point accumulation order
    if (relErr < 0.01f || diff < 1.0f) {
        printf("Reduce pass.\n");
        return true;
    } else {
        printf("Reduce fail.\n");
        return false;
    }
}


class Recorder {
private:
    cudaEvent_t start_event_;
    cudaEvent_t end_event_;
    float duration_ms_;
    const char* name_;
public:
    Recorder(const char* name = "") {
        CUDA_CALL(cudaEventCreate(&start_event_));
        CUDA_CALL(cudaEventCreate(&end_event_));
        duration_ms_ = 0.0f;
        name_ = name;
        CUDA_CALL(cudaEventRecord(start_event_, 0));
    }
    ~Recorder() {
        CUDA_CALL(cudaEventRecord(end_event_, 0));
        CUDA_CALL(cudaEventSynchronize(end_event_));
        CUDA_CALL(cudaEventElapsedTime(&duration_ms_, start_event_, end_event_));
        printf("%s Duration: %.6f ms\n", name_, duration_ms_);
        CUDA_CALL(cudaEventDestroy(start_event_));
        CUDA_CALL(cudaEventDestroy(end_event_));
    }
};

#endif // CUDA_COMMON_CUH
