// Fused interpolation, geometric weighting and view reduction; first-order transpose.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr int THREADS = 128;
constexpr float PI = 3.14159265358979323846f;

__device__ inline void learned_indices(float index, int count,
                                      int& low, int& high, float& f, float& t) {
    float base = floorf(index);
    f = index - base;
    float sub = f * 5.0f;
    t = sub - floorf(sub);
    low = static_cast<int>(base) * 11 + 5 + static_cast<int>(floorf(sub));
    high = min(low + 6, count - 2);
}

template <typename W, bool LEARNED>
__global__ void forward_kernel(const float* samples, const float* indices,
                               const W* weights, float* image,
                               int pixels, int views, int count) {
    int lane = threadIdx.x & 31;
    int pixel = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (pixel >= pixels) return;
    float total = 0.0f;
    for (int v = lane; v < views; v += 32) {
        int q = pixel * views + v;
        float index = indices[q], value;
        if (LEARNED) {
            int low, high; float f, t;
            learned_indices(index, count, low, high, f, t);
            float lo = samples[low] * (1.0f - t) + samples[low + 1] * t;
            float hi = samples[high] * (1.0f - t) + samples[high + 1] * t;
            value = lo * (1.0f - f) + hi * f;
        } else {
            int low = static_cast<int>(floorf(index));
            int high = min(static_cast<int>(ceilf(index)), count - 1);
            float f = index - floorf(index);
            value = samples[low] * (1.0f - f) + samples[high] * f;
        }
        // Reference multiplies by possibly float64 w2 before casting to float32.
        total += static_cast<float>(static_cast<W>(value) * weights[q]);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
    if (lane == 0) image[pixel] = (total * PI) / static_cast<float>(views);
}

template <typename W, bool LEARNED>
__global__ void backward_kernel(const float* grad_image, const float* indices,
                                const W* weights, float* grad_samples,
                                int pixels, int views, int count) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= pixels * views) return;
    int pixel = q / views;
    float upstream = (grad_image[pixel] / static_cast<float>(views)) * PI;
    float g = static_cast<float>(static_cast<W>(upstream) * weights[q]);
    float index = indices[q];
    if (LEARNED) {
        int low, high; float f, t;
        learned_indices(index, count, low, high, f, t);
        float gl = g * (1.0f - f), gh = g * f;
        atomicAdd(grad_samples + low, gl * (1.0f - t));
        atomicAdd(grad_samples + low + 1, gl * t);
        atomicAdd(grad_samples + high, gh * (1.0f - t));
        atomicAdd(grad_samples + high + 1, gh * t);
    } else {
        int low = static_cast<int>(floorf(index));
        int high = min(static_cast<int>(ceilf(index)), count - 1);
        float f = index - floorf(index);
        atomicAdd(grad_samples + low, g * (1.0f - f));
        atomicAdd(grad_samples + high, g * f);
    }
}

void check_geometry(torch::Tensor indices, torch::Tensor weights,
                    int64_t pixels, int64_t views, int64_t count) {
    TORCH_CHECK(pixels > 0 && views > 0 && count > 1, "Invalid geometry sizes");
    TORCH_CHECK(pixels * views < 2147483647 && count < 2147483647, "Geometry exceeds int32 indexing");
    TORCH_CHECK(indices.is_cuda() && weights.is_cuda(), "Geometry must be CUDA tensors");
    TORCH_CHECK(indices.device() == weights.device(), "Geometry devices differ");
    TORCH_CHECK(indices.is_contiguous() && weights.is_contiguous(), "Geometry must be contiguous");
    TORCH_CHECK(indices.scalar_type() == torch::kFloat32, "Indices must be float32");
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 || weights.scalar_type() == torch::kFloat64,
                "Weights must be float32 or float64");
    TORCH_CHECK(indices.numel() == pixels * views && weights.numel() == pixels * views,
                "Geometry tensor sizes differ from image/views");
}

torch::Tensor linfbp_forward(torch::Tensor samples, torch::Tensor indices,
                             torch::Tensor weights, int64_t pixels,
                             int64_t views, bool learned) {
    int64_t count = samples.numel();
    check_geometry(indices, weights, pixels, views, count);
    TORCH_CHECK(samples.is_cuda() && samples.device() == indices.device(), "Sample device differs");
    TORCH_CHECK(samples.scalar_type() == torch::kFloat32 && samples.is_contiguous(),
                "Samples must be contiguous float32");
    TORCH_CHECK(!learned || count % 11 == 0, "Learned samples require 11 coefficients per bin");
    c10::cuda::CUDAGuard guard(samples.device());
    auto output = torch::empty({pixels}, samples.options());
    int blocks = (pixels * 32 + THREADS - 1) / THREADS;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(weights.scalar_type(), "linfbp_forward", [&] {
        if (learned)
            forward_kernel<scalar_t, true><<<blocks, THREADS, 0, stream>>>(
                samples.data_ptr<float>(), indices.data_ptr<float>(), weights.data_ptr<scalar_t>(),
                output.data_ptr<float>(), pixels, views, count);
        else
            forward_kernel<scalar_t, false><<<blocks, THREADS, 0, stream>>>(
                samples.data_ptr<float>(), indices.data_ptr<float>(), weights.data_ptr<scalar_t>(),
                output.data_ptr<float>(), pixels, views, count);
    });
    auto error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "LInFBP forward launch failed: ", cudaGetErrorString(error));
    return output;
}

torch::Tensor linfbp_backward(torch::Tensor grad_image, torch::Tensor indices,
                              torch::Tensor weights, int64_t pixels,
                              int64_t views, int64_t count, bool learned) {
    check_geometry(indices, weights, pixels, views, count);
    TORCH_CHECK(grad_image.is_cuda() && grad_image.device() == indices.device(), "Gradient device differs");
    TORCH_CHECK(grad_image.scalar_type() == torch::kFloat32 && grad_image.is_contiguous()
                && grad_image.numel() == pixels, "Invalid image gradient");
    c10::cuda::CUDAGuard guard(grad_image.device());
    auto grad = torch::zeros({count}, grad_image.options());
    int blocks = (pixels * views + THREADS - 1) / THREADS;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(weights.scalar_type(), "linfbp_backward", [&] {
        if (learned)
            backward_kernel<scalar_t, true><<<blocks, THREADS, 0, stream>>>(
                grad_image.data_ptr<float>(), indices.data_ptr<float>(), weights.data_ptr<scalar_t>(),
                grad.data_ptr<float>(), pixels, views, count);
        else
            backward_kernel<scalar_t, false><<<blocks, THREADS, 0, stream>>>(
                grad_image.data_ptr<float>(), indices.data_ptr<float>(), weights.data_ptr<scalar_t>(),
                grad.data_ptr<float>(), pixels, views, count);
    });
    auto error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "LInFBP backward launch failed: ", cudaGetErrorString(error));
    return grad;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &linfbp_forward);
    m.def("backward", &linfbp_backward);
}
