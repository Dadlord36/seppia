#include "models/nemochonk/runtime_kernels.h"

#include "core/cuda_check.h"
#include "models/nemochonk/codec.h"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace seppia::models::nemochonk::kernels {
namespace {

constexpr int k_max_wide_hidden = 3072;

__device__ __forceinline__ float bf16f(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float value) { return __float2bfloat16_rn(value); }

__device__ __forceinline__ uint16_t load16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t load32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float half_value(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float bf16_value(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ int superblock_bytes(uint8_t codec) {
    switch (codec) {
        case 8:
        case 13: return 70;
        case 9: return 102;
        case 10: return 134;
        case 11: return 166;
        case 12: return 198;
        case 14: return 262;
        default: return 0;
    }
}

__device__ __forceinline__ float e2m1_value(uint32_t nibble) {
    const uint32_t exponent = (nibble >> 1) & 3U;
    const uint32_t mantissa = nibble & 1U;
    const float magnitude = exponent != 0
                                ? (1.0f + 0.5f * static_cast<float>(mantissa)) *
                                      static_cast<float>(1U << (exponent - 1U))
                                : 0.5f * static_cast<float>(mantissa);
    return (nibble & 8U) != 0 ? -magnitude : magnitude;
}

__device__ __forceinline__ float ue8m0_scale(uint8_t encoded) {
    return encoded == 255 ? 0.0f : exp2f(static_cast<float>(static_cast<int>(encoded) - 127));
}

__device__ __forceinline__ float sk_value(uint8_t codec, const uint8_t* sb, int element,
                                          const uint8_t* e8p) {
    const auto byte = [&](int offset) { return sb[offset]; };
    switch (codec) {
        case 14: return static_cast<float>(static_cast<int8_t>(byte(6 + element)));
        case 12: {
            const uint32_t low = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            const uint32_t high = (byte(134 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            return static_cast<float>(low | (high << 4)) - 31.5f;
        }
        case 10: {
            const uint32_t value = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            return static_cast<float>(value) - 7.5f;
        }
        case 11: {
            const uint32_t low = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            const uint32_t high = (byte(134 + (element >> 3)) >> (element & 7)) & 0x1U;
            return static_cast<float>(low | (high << 4)) - 15.5f;
        }
        case 9: {
            const uint32_t low = (byte(6 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            const uint32_t high = (byte(70 + (element >> 3)) >> (element & 7)) & 0x1U;
            return static_cast<float>(low | (high << 2)) - 3.5f;
        }
        case 8: {
            const uint32_t value = (byte(6 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            return static_cast<float>(value) - 1.5f;
        }
        case 13: {
            const int group = element >> 3;
            const int lane = element & 7;
            const uint8_t index = byte(6 + 2 * group);
            const uint8_t signs = byte(7 + 2 * group);
            const float magnitude = static_cast<float>(e8p[index * 8 + lane]);
            if (magnitude == 0.0f) return 0.0f;
            return ((signs >> lane) & 1U) != 0 ? -magnitude : magnitude;
        }
        default: return 0.0f;
    }
}

__device__ __forceinline__ float decode_value(uint8_t codec, const uint8_t* src, int64_t index,
                                               int rows, int cols, const uint8_t* e8p) {
    switch (codec) {
        case 0: return __uint_as_float(load32(src + index * 4));
        case 1: return bf16_value(load16(src + index * 2));
        case 2: return half_value(load16(src + index * 2));
        case 3: return static_cast<float>(src[index]);
        case 4: return static_cast<float>(static_cast<int8_t>(src[index]));
        case 5: return static_cast<float>(static_cast<int16_t>(load16(src + index * 2)));
        case 6: return static_cast<float>(load16(src + index * 2));
        case 7: return static_cast<float>(static_cast<int32_t>(load32(src + index * 4)));
        case 15: {
            const int64_t count = static_cast<int64_t>(rows) * cols;
            const int64_t block = index >> 5;
            const int lane = static_cast<int>(index & 31);
            const uint8_t packed = src[block * 16 + (lane >> 1)];
            const uint8_t nibble = (lane & 1) != 0 ? (packed >> 4) : (packed & 0xFU);
            const float scale = ue8m0_scale(src[count / 2 + block]);
            return e2m1_value(nibble) * scale;
        }
        default: {
            const int block_bytes = superblock_bytes(codec);
            const int64_t block = index >> 8;
            const int element = static_cast<int>(index & 255);
            const uint8_t* sb = src + block * block_bytes;
            const float d = half_value(load16(sb));
            const float scale = d * (static_cast<float>(sb[2 + (element >> 6)]) / 255.0f);
            return scale * sk_value(codec, sb, element, e8p);
        }
    }
}

__device__ __forceinline__ void fwht128_smem(float* values, int tid) {
    #pragma unroll
    for (int width = 1; width < 128; width <<= 1) {
        __syncthreads();
        const float a = values[tid];
        const float b = values[tid ^ width];
        __syncthreads();
        values[tid] = (tid & width) != 0 ? b - a : a + b;
    }
    __syncthreads();
    values[tid] *= 0.08838834764831845f;
    __syncthreads();
}

__device__ __forceinline__ float reduce_128(float value, float* warp, float* result) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) warp[wid] = value;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 4 ? warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffffU, v, offset);
        }
        if (lane == 0) *result = v;
    }
    __syncthreads();
    return *result;
}

__device__ __forceinline__ float reduce_256(float value, float* warp, float* result) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) warp[wid] = value;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 8 ? warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffffU, v, offset);
        }
        if (lane == 0) *result = v;
    }
    __syncthreads();
    return *result;
}

__device__ __forceinline__ float reduce_max_256(float value, float* warp, float* result) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffU, value, offset));
    }
    if (lane == 0) warp[wid] = value;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 8 ? warp[lane] : -CUDART_INF_F;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, offset));
        }
        if (lane == 0) *result = v;
    }
    __syncthreads();
    return *result;
}

__global__ void dequantize_elements_kernel(const uint8_t* src, uint8_t codec, int rows, int cols,
                                            const uint8_t* e8p, __nv_bfloat16* dst, int64_t count) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    dst[index] = f2bf(decode_value(codec, src, index, rows, cols, e8p));
}

__global__ void dequantize_fwht_kernel(const uint8_t* src, uint8_t codec, int rows, int cols,
                                        const uint8_t* e8p, __nv_bfloat16* dst) {
    __shared__ float values[128];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    for (int col = 0; col < cols; col += 128) {
        values[tid] = decode_value(codec, src, static_cast<int64_t>(row) * cols + col + tid,
                                   rows, cols, e8p);
        __syncthreads();
        fwht128_smem(values, tid);
        dst[static_cast<int64_t>(row) * cols + col + tid] = f2bf(values[tid]);
        __syncthreads();
    }
}

__global__ void embed_row_kernel(const uint8_t* src, uint8_t codec, int row, int cols,
                                  int64_t matrix_rows, bool fwht, const uint8_t* e8p,
                                  __nv_bfloat16* dst) {
    __shared__ float values[128];
    const int tid = threadIdx.x;
    for (int col = 0; col < cols; col += 128) {
        values[tid] = decode_value(codec, src, static_cast<int64_t>(row) * cols + col + tid,
                                   matrix_rows, cols, e8p);
        if (fwht) {
            __syncthreads();
            fwht128_smem(values, tid);
        }
        dst[col + tid] = f2bf(values[tid]);
        __syncthreads();
    }
}

__global__ void embed_wide_kernel(const __nv_bfloat16* embed, float* streams, int hidden) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hidden * 3) return;
    streams[index] = bf16f(embed[index % hidden]);
}

__global__ void fwht128_kernel(__nv_bfloat16* values, int count) {
    __shared__ float shared[128];
    const int base = blockIdx.x * 128;
    const int tid = threadIdx.x;
    if (base + tid >= count) return;
    shared[tid] = bf16f(values[base + tid]);
    __syncthreads();
    fwht128_smem(shared, tid);
    values[base + tid] = f2bf(shared[tid]);
}

__global__ void relu2_kernel(__nv_bfloat16* values, int count, float clamp_scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float x = bf16f(values[index]);
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.0f ? c : 0.0f;
    values[index] = f2bf(r * r);
}

__global__ void wide_read_kernel(const float* streams, const float* read_param,
                                 const __nv_bfloat16* norm_weight, __nv_bfloat16* out, int hidden,
                                 float eps) {
    __shared__ __nv_bfloat16 mixed[k_max_wide_hidden];
    __shared__ float warp[8];
    __shared__ float result;
    __shared__ float factors[3];
    const int tid = threadIdx.x;
    if (tid < 3) factors[tid] = 1.0f / (1.0f + expf(-read_param[tid]));
    __syncthreads();
    float sumsq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float mix = fmaf(streams[i], factors[0],
                               fmaf(streams[hidden + i], factors[1], streams[2 * hidden + i] * factors[2]));
        const __nv_bfloat16 rounded = f2bf(mix);
        mixed[i] = rounded;
        const float x = bf16f(rounded);
        sumsq = fmaf(x, x, sumsq);
    }
    const float total = reduce_256(sumsq, warp, &result);
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float x = bf16f(mixed[i]);
        out[i] = f2bf(x * inv * bf16f(norm_weight[i]));
    }
}

__global__ void wide_write_kernel(float* streams, const __nv_bfloat16* update,
                                  const __nv_bfloat16* extra_update, const float* write_param,
                                  const float* ret_param, float max_forget, int hidden) {
    __shared__ float write_w[3];
    __shared__ float write_r[3];
    const int tid = threadIdx.x;
    if (tid < 3) {
        write_w[tid] = 2.0f / (1.0f + expf(-write_param[tid]));
        write_r[tid] = 1.0f - max_forget + max_forget / (1.0f + expf(-ret_param[tid]));
    }
    __syncthreads();
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hidden) return;
    float u = update != nullptr ? bf16f(update[index]) : 0.0f;
    if (extra_update != nullptr) u += bf16f(extra_update[index]);
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        streams[s * hidden + index] = fmaf(streams[s * hidden + index], write_r[s], write_w[s] * u);
    }
}

__global__ void gdp_conv_kernel(const __nv_bfloat16* fused, const __nv_bfloat16* conv_weight,
                                __nv_bfloat16* conv_state, __nv_bfloat16* out, int channels) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const float p0 = bf16f(conv_state[channel]);
    const float p1 = bf16f(conv_state[channels + channel]);
    const float p2 = bf16f(conv_state[2 * channels + channel]);
    const float x = bf16f(fused[channel]);
    const float w0 = bf16f(conv_weight[channel * 4]);
    const float w1 = bf16f(conv_weight[channel * 4 + 1]);
    const float w2 = bf16f(conv_weight[channel * 4 + 2]);
    const float w3 = bf16f(conv_weight[channel * 4 + 3]);
    const float acc = fmaf(p0, w0, fmaf(p1, w1, fmaf(p2, w2, x * w3)));
    out[channel] = f2bf(acc / (1.0f + expf(-acc)));
    conv_state[channel] = conv_state[channels + channel];
    conv_state[channels + channel] = conv_state[2 * channels + channel];
    conv_state[2 * channels + channel] = fused[channel];
}

__global__ void gdp_params_kernel(const __nv_bfloat16* fused, const float* a_log,
                                  const float* dt_bias, float* beta, float* decay) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 72) return;
    const int head = index / 3;
    const int part = index % 3;
    beta[index] = 1.0f / (1.0f + expf(-bf16f(fused[18456 + index])));
    if (part == 0) {
        const float input = bf16f(fused[18432 + head]) + dt_bias[head];
        const float softplus = input > 20.0f ? input : log1pf(expf(fminf(input, 20.0f)));
        decay[head] = expf(-expf(a_log[head]) * softplus);
    }
}

__global__ void gdp_recurrence_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                      const __nv_bfloat16* v, const float* beta,
                                      const float* decay, float* state, __nv_bfloat16* out, float eps) {
    __shared__ float warp[4];
    __shared__ float result;
    const int head = blockIdx.x >> 6;
    const int value = blockIdx.x & 63;
    const int tid = threadIdx.x;
    const int state_index = (head * 64 + value) * 128 + tid;
    float s = state[state_index] * decay[head];
    state[state_index] = s;
    #pragma unroll
    for (int part = 0; part < 3; ++part) {
        const float kv = bf16f(k[(head * 3 + part) * 128 + tid]);
        const float ksq = reduce_128(kv * kv, warp, &result);
        const float k_hat = kv * rsqrtf(ksq + eps);
        const float prediction = reduce_128(s * k_hat, warp, &result);
        const float v_value = bf16f(v[(head * 3 + part) * 64 + value]);
        const float delta = (v_value - prediction) * beta[head * 3 + part];
        s = fmaf(delta, k_hat, s);
        state[state_index] = s;
    }
    const float qv = bf16f(q[head * 128 + tid]);
    const float qsq = reduce_128(qv * qv, warp, &result);
    const float q_hat = qv * (rsqrtf(qsq + eps) * rsqrtf(128.0f));
    const float output = reduce_128(s * q_hat, warp, &result);
    if (tid == 0) out[head * 64 + value] = f2bf(output);
}

__global__ void gdp_post_kernel(const __nv_bfloat16* fused, const __nv_bfloat16* out,
                                const __nv_bfloat16* norm_weight, __nv_bfloat16* dst) {
    __shared__ float warp[4];
    __shared__ float result;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    float x = 0.0f;
    if (tid < 64) {
        const float gate = bf16f(fused[16896 + head * 64 + tid]);
        x = bf16f(out[head * 64 + tid]) * (gate / (1.0f + expf(-gate)));
    }
    const float total = reduce_128(x * x, warp, &result);
    const float inv = rsqrtf(total / 64.0f + 1e-5f);
    if (tid < 64) {
        dst[head * 64 + tid] = f2bf(x * inv * bf16f(norm_weight[head * 64 + tid]));
    }
}

__global__ void layer_norm_float_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                                         const __nv_bfloat16* bias, int count, float eps,
                                         __nv_bfloat16* out) {
    __shared__ float warp[8];
    __shared__ float result;
    const int tid = threadIdx.x;
    float mean = 0.0f;
    for (int i = tid; i < count; i += blockDim.x) mean += bf16f(input[i]);
    mean = reduce_256(mean, warp, &result) / static_cast<float>(count);
    float variance = 0.0f;
    for (int i = tid; i < count; i += blockDim.x) {
        const float d = bf16f(input[i]) - mean;
        variance = fmaf(d, d, variance);
    }
    const float inv = rsqrtf(reduce_256(variance, warp, &result) / static_cast<float>(count) + eps);
    for (int i = tid; i < count; i += blockDim.x) {
        out[i] = f2bf((bf16f(input[i]) - mean) * inv * bf16f(weight[i]) + bf16f(bias[i]));
    }
}

__global__ void dsa_attention_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                     const __nv_bfloat16* v, const int32_t* indices, int count,
                                     __nv_bfloat16* out) {
    __shared__ float scores[2048];
    __shared__ float warp[8];
    __shared__ float max_result;
    __shared__ float sum_result;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int dimension = tid;
    for (int j = 0; j < count; ++j) {
        const int key = indices != nullptr ? indices[j] : j;
        const float partial = bf16f(q[head * 256 + dimension]) * bf16f(k[key * 256 + dimension]);
        const float dot = reduce_256(partial, warp, &sum_result);
        if (tid == 0) scores[j] = dot * 0.0625f;
        __syncthreads();
    }
    float maximum = -CUDART_INF_F;
    for (int j = tid; j < count; j += blockDim.x) maximum = fmaxf(maximum, scores[j]);
    maximum = reduce_max_256(maximum, warp, &max_result);
    for (int j = tid; j < count; j += blockDim.x) scores[j] = expf(scores[j] - maximum);
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < count; j += blockDim.x) sum += scores[j];
    const float total = reduce_256(sum, warp, &sum_result);
    float acc = 0.0f;
    for (int j = tid; j < count; j += blockDim.x) {
        const int key = indices != nullptr ? indices[j] : j;
        acc += scores[j] * bf16f(v[key * 256 + dimension]);
    }
    out[head * 256 + dimension] = f2bf(acc / total);
}

__global__ void prepare_f32_kernel(const __nv_bfloat16* input, float* output, int count, float clamp_scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float x = bf16f(input[index]);
    if (clamp_scale > 0.0f) {
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.0f ? c : 0.0f;
        x = r * r;
    }
    output[index] = x;
}

__global__ void relu2_f32_kernel(float* values, int count, float clamp_scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float x = values[index];
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.0f ? c : 0.0f;
    values[index] = r * r;
}

__global__ void fwht128_f32_kernel(float* values) {
    __shared__ float shared[128];
    const int base = blockIdx.x * 128;
    const int tid = threadIdx.x;
    shared[tid] = values[base + tid];
    __syncthreads();
    fwht128_smem(shared, tid);
    values[base + tid] = shared[tid];
}

__device__ __forceinline__ void store_gemv(void* output, int row, float acc, bool output_f32) {
    if (output_f32) {
        static_cast<float*>(output)[row] = acc;
    } else {
        static_cast<__nv_bfloat16*>(output)[row] = f2bf(acc);
    }
}

__global__ void codec_gemv_kernel(const uint8_t* src, uint8_t codec, int rows, int cols,
                                  const uint8_t* e8p, const float* input, void* output, bool output_f32) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) return;
    float acc = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        const float weight = decode_value(codec, src, static_cast<int64_t>(row) * cols + col, rows, cols, e8p);
        acc = fmaf(weight, input[col], acc);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffffU, acc, offset);
    }
    if (lane == 0) store_gemv(output, row, acc, output_f32);
}

__global__ void s8_gemv_kernel(const uint8_t* src, int rows, int cols, const float* input,
                               void* output, bool output_f32) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) return;
    const int superblocks = cols / 256;
    float acc = 0.0f;
    for (int sb = 0; sb < superblocks; ++sb) {
        const uint8_t* block = src + (static_cast<int64_t>(row) * superblocks + sb) * 262;
        const float d = half_value(load16(block));
        float eff[4];
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            eff[group] = d * (static_cast<float>(block[2 + group]) / 255.0f);
        }
        const int element = lane * 8;
        uint16_t packed[4];
        #pragma unroll
        for (int part = 0; part < 4; ++part) packed[part] = load16(block + 6 + element + 2 * part);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int index = element + j;
            const uint32_t word = static_cast<uint32_t>(packed[j >> 1] >> ((j & 1) * 8));
            const float q = static_cast<float>(static_cast<int8_t>(word & 0xffU));
            acc = fmaf(q * eff[index >> 6], input[sb * 256 + index], acc);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffffU, acc, offset);
    }
    if (lane == 0) store_gemv(output, row, acc, output_f32);
}

__global__ void mxfp4_gemv_kernel(const uint8_t* src, int rows, int cols, const float* input,
                                  void* output, bool output_f32) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) return;
    const int blocks = cols / 32;
    float acc = 0.0f;
    for (int block = lane; block < blocks; block += 32) {
        const int64_t weight_offset = static_cast<int64_t>(row) * (cols / 2) + block * 16;
        uint32_t words[4];
        #pragma unroll
        for (int part = 0; part < 4; ++part) words[part] = load32(src + weight_offset + 4 * part);
        const int64_t scale_offset = static_cast<int64_t>(rows) * (cols / 2) +
                                     static_cast<int64_t>(row) * blocks + block;
        const float scale = ue8m0_scale(src[scale_offset]);
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            #pragma unroll
            for (int nibble = 0; nibble < 8; ++nibble) {
                const int element = block * 32 + part * 8 + nibble;
                const float weight = e2m1_value((words[part] >> (4 * nibble)) & 0xfU) * scale;
                acc = fmaf(weight, input[element], acc);
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffffU, acc, offset);
    }
    if (lane == 0) store_gemv(output, row, acc, output_f32);
}

__global__ void weighted_accumulate_f32_kernel(float* dst, const float* src, float weight, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    dst[index] = fmaf(weight, src[index], dst[index]);
}

}  // namespace

void dequantize_matrix(const uint8_t* src, uint8_t codec, int rows, int cols, bool fwht,
                       const uint8_t* e8p, __nv_bfloat16* dst, Stream stream) {
    if (rows <= 0 || cols <= 0 || (fwht && cols % 128 != 0)) {
        throw std::invalid_argument("dequantize_matrix: invalid shape");
    }
    const int64_t count = static_cast<int64_t>(rows) * cols;
    if (fwht) {
        dequantize_fwht_kernel<<<rows, 128, 0, stream>>>(src, codec, rows, cols, e8p, dst);
    } else {
        const int blocks = static_cast<int>((count + 255) / 256);
        dequantize_elements_kernel<<<blocks, 256, 0, stream>>>(src, codec, rows, cols, e8p, dst, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void embed_row(const uint8_t* src, uint8_t codec, int row, int cols, int64_t matrix_rows, bool fwht,
               const uint8_t* e8p, __nv_bfloat16* dst, Stream stream) {
    if (row < 0 || row >= matrix_rows || cols <= 0 || (fwht && cols % 128 != 0)) {
        throw std::invalid_argument("embed_row: invalid row or shape");
    }
    embed_row_kernel<<<1, 128, 0, stream>>>(src, codec, row, cols, matrix_rows, fwht, e8p, dst);
    CUDA_CHECK(cudaGetLastError());
}

void embed_wide(const __nv_bfloat16* embed, float* streams, int hidden, Stream stream) {
    const int blocks = (hidden * 3 + 255) / 256;
    embed_wide_kernel<<<blocks, 256, 0, stream>>>(embed, streams, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void fwht128(__nv_bfloat16* values, int count, Stream stream) {
    if (count <= 0 || count % 128 != 0) throw std::invalid_argument("FWHT128 count must be a positive multiple of 128");
    fwht128_kernel<<<count / 128, 128, 0, stream>>>(values, count);
    CUDA_CHECK(cudaGetLastError());
}

void relu2_clamp(__nv_bfloat16* values, int count, float clamp_scale, Stream stream) {
    const int blocks = (count + 255) / 256;
    relu2_kernel<<<blocks, 256, 0, stream>>>(values, count, clamp_scale);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_f32(const __nv_bfloat16* input, float* output, int count, bool relu2, bool fwht,
                 float clamp_scale, Stream stream) {
    if (count <= 0 || (fwht && count % 128 != 0) || input == nullptr || output == nullptr) {
        throw std::invalid_argument("prepare_f32: invalid shape or pointer");
    }
    const int blocks = (count + 255) / 256;
    prepare_f32_kernel<<<blocks, 256, 0, stream>>>(input, output, count, relu2 ? clamp_scale : 0.0f);
    CUDA_CHECK(cudaGetLastError());
    if (fwht) {
        fwht128_f32_kernel<<<count / 128, 128, 0, stream>>>(output);
        CUDA_CHECK(cudaGetLastError());
    }
}

void transform_f32(float* values, int count, bool relu2, bool fwht, float clamp_scale, Stream stream) {
    if (count <= 0 || (fwht && count % 128 != 0) || values == nullptr) {
        throw std::invalid_argument("transform_f32: invalid shape or pointer");
    }
    if (relu2) {
        const int blocks = (count + 255) / 256;
        relu2_f32_kernel<<<blocks, 256, 0, stream>>>(values, count, clamp_scale);
        CUDA_CHECK(cudaGetLastError());
    }
    if (fwht) {
        fwht128_f32_kernel<<<count / 128, 128, 0, stream>>>(values);
        CUDA_CHECK(cudaGetLastError());
    }
}

void codec_gemv(const uint8_t* src, uint8_t codec, int rows, int cols, const uint8_t* e8p,
                const float* input, void* output, bool output_f32, Stream stream) {
    if (rows <= 0 || cols <= 0 || src == nullptr || input == nullptr || output == nullptr) {
        throw std::invalid_argument("codec_gemv: invalid shape or pointer");
    }
    const int blocks = (rows + 7) / 8;
    if (codec == static_cast<uint8_t>(Codec::s8_k)) {
        if (cols % 256 != 0) throw std::invalid_argument("codec_gemv: S8_K shape must be a multiple of 256");
        s8_gemv_kernel<<<blocks, 256, 0, stream>>>(src, rows, cols, input, output, output_f32);
    } else if (codec == static_cast<uint8_t>(Codec::mxfp4)) {
        if (cols % 32 != 0) throw std::invalid_argument("codec_gemv: MXFP4 shape must be a multiple of 32");
        mxfp4_gemv_kernel<<<blocks, 256, 0, stream>>>(src, rows, cols, input, output, output_f32);
    } else {
        codec_gemv_kernel<<<blocks, 256, 0, stream>>>(src, codec, rows, cols, e8p, input, output, output_f32);
    }
    CUDA_CHECK(cudaGetLastError());
}

void weighted_accumulate_f32(float* dst, const float* src, float weight, int count, Stream stream) {
    if (count <= 0 || dst == nullptr || src == nullptr) {
        throw std::invalid_argument("weighted_accumulate_f32: invalid count or pointer");
    }
    const int blocks = (count + 255) / 256;
    weighted_accumulate_f32_kernel<<<blocks, 256, 0, stream>>>(dst, src, weight, count);
    CUDA_CHECK(cudaGetLastError());
}

void wide_read(const float* streams, const float* read_param, const __nv_bfloat16* norm_weight,
               __nv_bfloat16* out, int hidden, float eps, Stream stream) {
    if (hidden <= 0 || hidden > k_max_wide_hidden) {
        throw std::invalid_argument("wide_read: hidden size must be in [1, 3072]");
    }
    wide_read_kernel<<<1, 256, 0, stream>>>(streams, read_param, norm_weight, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void wide_write(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                const float* write_param, const float* ret_param, float max_forget,
                int hidden, Stream stream) {
    const int blocks = (hidden + 255) / 256;
    wide_write_kernel<<<blocks, 256, 0, stream>>>(streams, update, extra_update, write_param,
                                                   ret_param, max_forget, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv(const __nv_bfloat16* fused, const __nv_bfloat16* conv_weight,
              __nv_bfloat16* conv_state, __nv_bfloat16* out, int channels, Stream stream) {
    const int blocks = (channels + 255) / 256;
    gdp_conv_kernel<<<blocks, 256, 0, stream>>>(fused, conv_weight, conv_state, out, channels);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_params(const __nv_bfloat16* fused, const float* a_log, const float* dt_bias,
                float* beta, float* decay, Stream stream) {
    gdp_params_kernel<<<1, 256, 0, stream>>>(fused, a_log, dt_bias, beta, decay);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, const float* beta, const float* decay,
                    float* state, __nv_bfloat16* out, float eps, Stream stream) {
    gdp_recurrence_kernel<<<24 * 64, 128, 0, stream>>>(q, k, v, beta, decay, state, out, eps);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_post(const __nv_bfloat16* fused, const __nv_bfloat16* out, const __nv_bfloat16* norm_weight,
              __nv_bfloat16* dst, Stream stream) {
    gdp_post_kernel<<<24, 128, 0, stream>>>(fused, out, norm_weight, dst);
    CUDA_CHECK(cudaGetLastError());
}

void layer_norm_float(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, int count, float eps, __nv_bfloat16* out, Stream stream) {
    layer_norm_float_kernel<<<1, 256, 0, stream>>>(input, weight, bias, count, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   const int32_t* indices, int count, __nv_bfloat16* out, Stream stream) {
    if (count <= 0 || count > 2048) throw std::invalid_argument("dsa_attention: invalid key count");
    dsa_attention_kernel<<<16, 256, 0, stream>>>(q, k, v, indices, count, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemochonk::kernels
