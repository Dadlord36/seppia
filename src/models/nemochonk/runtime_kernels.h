#pragma once

#include "seppia/types.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels {

void dequantize_matrix(const uint8_t* src, uint8_t codec, int rows, int cols, bool fwht,
                       const uint8_t* e8p, __nv_bfloat16* dst, Stream stream);
void embed_row(const uint8_t* src, uint8_t codec, int row, int cols, int64_t matrix_rows, bool fwht,
               const uint8_t* e8p, __nv_bfloat16* dst, Stream stream);
void embed_wide(const __nv_bfloat16* embed, float* streams, int hidden, Stream stream);
void fwht128(__nv_bfloat16* values, int count, Stream stream);
void relu2_clamp(__nv_bfloat16* values, int count, float clamp_scale, Stream stream);
void prepare_f32(const __nv_bfloat16* input, float* output, int count, bool relu2, bool fwht,
                 float clamp_scale, Stream stream);
void transform_f32(float* values, int count, bool relu2, bool fwht, float clamp_scale, Stream stream);
void codec_gemv(const uint8_t* src, uint8_t codec, int rows, int cols, const uint8_t* e8p,
                const float* input, void* output, bool output_f32, Stream stream);
void weighted_accumulate_f32(float* dst, const float* src, float weight, int count, Stream stream);
void wide_read(const float* streams, const float* read_param, const __nv_bfloat16* norm_weight,
               __nv_bfloat16* out, int hidden, float eps, Stream stream);
void wide_write(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                const float* write_param, const float* ret_param, float max_forget,
                int hidden, Stream stream);
void gdp_conv(const __nv_bfloat16* fused, const __nv_bfloat16* conv_weight,
              __nv_bfloat16* conv_state, __nv_bfloat16* out, int channels, Stream stream);
void gdp_params(const __nv_bfloat16* fused, const float* a_log, const float* dt_bias,
                float* beta, float* decay, Stream stream);
void gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, const float* beta, const float* decay,
                    float* state, __nv_bfloat16* out, float eps, Stream stream);
void gdp_post(const __nv_bfloat16* fused, const __nv_bfloat16* out, const __nv_bfloat16* norm_weight,
              __nv_bfloat16* dst, Stream stream);
void layer_norm_float(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, int count, float eps, __nv_bfloat16* out, Stream stream);
void dsa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   const int32_t* indices, int count, __nv_bfloat16* out, Stream stream);

}  // namespace seppia::models::nemochonk::kernels
