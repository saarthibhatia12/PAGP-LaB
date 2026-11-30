
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void normalize_kernel(
    float* data, float* means, float* stds, int N, int F
) {
    int feature = blockIdx.x * blockDim.x + threadIdx.x;
    int row     = blockIdx.y * blockDim.y + threadIdx.y;
    if (feature >= F || row >= N) return;
    int idx = row * F + feature;
    data[idx] = (data[idx] - means[feature]) / stds[feature];
}

extern "C" void run_normalize_streams(
    float* h_data, float* h_means, float* h_stds, int N, int F
) {
    if (N <= 0 || F <= 0) return;

    int rows0 = (N + 1) / 2;
    int rows1 = N - rows0;
    size_t elements0 = static_cast<size_t>(rows0) * F;
    size_t elements1 = static_cast<size_t>(rows1) * F;

    float *d_data0, *d_data1 = nullptr, *d_means, *d_stds;
    cudaMalloc(&d_data0, sizeof(float) * elements0);
    if (rows1 > 0) cudaMalloc(&d_data1, sizeof(float) * elements1);
    cudaMalloc(&d_means, sizeof(float) * F);
    cudaMalloc(&d_stds,  sizeof(float) * F);
    cudaMemcpy(d_means, h_means, sizeof(float) * F, cudaMemcpyHostToDevice);
    cudaMemcpy(d_stds,  h_stds,  sizeof(float) * F, cudaMemcpyHostToDevice);

    cudaStream_t stream0, stream1;
    cudaStreamCreate(&stream0);
    cudaStreamCreate(&stream1);

    dim3 block(32, 32);
    dim3 grid0((F + 31) / 32, (rows0 + 31) / 32);

    cudaMemcpyAsync(d_data0, h_data, sizeof(float) * elements0, cudaMemcpyHostToDevice, stream0);
    normalize_kernel<<<grid0, block, 0, stream0>>>(d_data0, d_means, d_stds, rows0, F);
    cudaMemcpyAsync(h_data, d_data0, sizeof(float) * elements0, cudaMemcpyDeviceToHost, stream0);

    if (rows1 > 0) {
        dim3 grid1((F + 31) / 32, (rows1 + 31) / 32);
        cudaMemcpyAsync(d_data1, h_data + elements0, sizeof(float) * elements1, cudaMemcpyHostToDevice, stream1);
        normalize_kernel<<<grid1, block, 0, stream1>>>(d_data1, d_means, d_stds, rows1, F);
        cudaMemcpyAsync(h_data + elements0, d_data1, sizeof(float) * elements1, cudaMemcpyDeviceToHost, stream1);
    }
    
    cudaStreamSynchronize(stream0);
    cudaStreamSynchronize(stream1);
    cudaStreamDestroy(stream0); cudaStreamDestroy(stream1);
    cudaFree(d_data0);
    if (d_data1 != nullptr) cudaFree(d_data1);
    cudaFree(d_means); cudaFree(d_stds);
}
