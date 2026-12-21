#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace seppia;
using namespace seppia::test;
namespace mg = seppia::models::muse_glimmer;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t pattern_val(int tok, int elem, int salt) {
    const float v = std::sin(static_cast<float>(tok * 13 + elem * 3 + salt) * 0.07f) * 2.5f;
    return f32_to_bf16(v);
}

void test_swa_ring_write_stage_and_commit() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_win = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = 128;
    constexpr int k_row = k_kv_heads * k_hd;

    const std::size_t ring_bytes =
        static_cast<std::size_t>(k_win) * static_cast<std::size_t>(k_row) * sizeof(uint16_t);
    cuda::DeviceBuffer d_k_ring(ring_bytes);
    cuda::DeviceBuffer d_v_ring(ring_bytes);
    CUDA_CHECK(cudaMemsetAsync(d_k_ring.data(), 0, ring_bytes, stream.get()));
    CUDA_CHECK(cudaMemsetAsync(d_v_ring.data(), 0, ring_bytes, stream.get()));

    cuda::DeviceBuffer d_k_one(static_cast<std::size_t>(k_row) * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_one(static_cast<std::size_t>(k_row) * sizeof(uint16_t));
    cuda::DeviceBuffer d_pos(2u * sizeof(int64_t));
    cuda::DeviceBuffer d_staged_pos(2u * sizeof(int64_t));

    std::vector<uint16_t> h_k(k_row);
    std::vector<uint16_t> h_v(k_row);
    for (int pos = 0; pos < 25; ++pos) {
        for (int e = 0; e < k_row; ++e) {
            h_k[static_cast<std::size_t>(e)] = pattern_val(pos, e, 1);
            h_v[static_cast<std::size_t>(e)] = pattern_val(pos, e, 2);
        }
        const int64_t p_pair[2] = {pos, pos};
        CUDA_CHECK(cudaMemcpyAsync(d_k_one.data(), h_k.data(), h_k.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_v_one.data(), h_v.data(), h_v.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_pos.data(), p_pair, sizeof(p_pair), cudaMemcpyHostToDevice,
                                   stream.get()));
        mg::kernels_mg::swa_ring_write_one(d_k_one.data(), d_v_one.data(), d_k_ring.data(),
                                           d_v_ring.data(), 0,
                                           static_cast<const int64_t*>(d_pos.data()), k_win,
                                           k_kv_heads, k_hd, stream.get());
    }

    constexpr int k_m = 4;
    std::vector<uint16_t> h_k_new(static_cast<std::size_t>(k_m) * k_row);
    std::vector<uint16_t> h_v_new(static_cast<std::size_t>(k_m) * k_row);
    for (int t = 0; t < k_m; ++t) {
        for (int e = 0; e < k_row; ++e) {
            h_k_new[static_cast<std::size_t>(t * k_row + e)] = pattern_val(25 + t, e, 1);
            h_v_new[static_cast<std::size_t>(t * k_row + e)] = pattern_val(25 + t, e, 2);
        }
    }
    cuda::DeviceBuffer d_k_new(h_k_new.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_new(h_v_new.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_k_stage(static_cast<std::size_t>(k_win - 1 + k_m) * k_row * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_stage(static_cast<std::size_t>(k_win - 1 + k_m) * k_row * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_k_new.data(), h_k_new.data(), h_k_new.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_v_new.data(), h_v_new.data(), h_v_new.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream.get()));
    const int64_t p25[2] = {25, 25};
    CUDA_CHECK(cudaMemcpyAsync(d_pos.data(), p25, sizeof(p25), cudaMemcpyHostToDevice, stream.get()));

    mg::kernels_mg::swa_ring_stage_tail_and_new(
        d_k_ring.data(), d_v_ring.data(), d_k_new.data(), d_v_new.data(), d_k_stage.data(),
        d_v_stage.data(), 0, static_cast<const int64_t*>(d_pos.data()),
        static_cast<int64_t*>(d_staged_pos.data()), k_m, k_win, k_kv_heads, k_hd, stream.get());

    int64_t h_staged_pos[2] = {-1, -1};
    std::vector<uint16_t> h_ks(static_cast<std::size_t>(k_win - 1 + k_m) * k_row);
    std::vector<uint16_t> h_vs(static_cast<std::size_t>(k_win - 1 + k_m) * k_row);
    CUDA_CHECK(cudaMemcpyAsync(h_staged_pos, d_staged_pos.data(), sizeof(h_staged_pos),
                               cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_ks.data(), d_k_stage.data(), h_ks.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_vs.data(), d_v_stage.data(), h_vs.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_download(stream.get());

    SEPPIA_TEST_EQ(h_staged_pos[0], int64_t{k_win - 1});
    for (int r = 0; r < k_win - 1 + k_m; ++r) {
        const int orig_pos = 25 - (k_win - 1) + r;
        for (int e = 0; e < k_row; ++e) {
            SEPPIA_TEST_EQ(h_ks[static_cast<std::size_t>(r * k_row + e)],
                           pattern_val(orig_pos, e, 1));
            SEPPIA_TEST_EQ(h_vs[static_cast<std::size_t>(r * k_row + e)],
                           pattern_val(orig_pos, e, 2));
        }
    }

    kernels::TreeCommit tc{};
    tc.count = 2;
    tc.path[0] = 0;
    tc.path[1] = 2;
    cuda::DeviceBuffer d_tc(sizeof(tc));
    CUDA_CHECK(cudaMemcpyAsync(d_tc.data(), &tc, sizeof(tc), cudaMemcpyHostToDevice, stream.get()));
    mg::kernels_mg::swa_ring_commit_range(
        d_k_new.data(), d_v_new.data(), d_k_ring.data(), d_v_ring.data(), 25, nullptr, k_m,
        static_cast<const kernels::TreeCommit*>(d_tc.data()), k_win, k_kv_heads, k_hd,
        stream.get());

    std::vector<uint16_t> h_ring_k(static_cast<std::size_t>(k_win) * k_row);
    CUDA_CHECK(cudaMemcpyAsync(h_ring_k.data(), d_k_ring.data(), ring_bytes, cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((25 % k_win) * k_row)], pattern_val(25, 0, 1));
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((26 % k_win) * k_row)], pattern_val(27, 0, 1));
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((27 % k_win) * k_row)], pattern_val(11, 0, 1));
}

void test_post_norm_eps_mutation_proof() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_cols = 256;
    std::vector<uint16_t> h_x(k_cols);
    std::vector<float> h_w(k_cols, 1.0f);
    for (int i = 0; i < k_cols; ++i) {
        h_x[static_cast<std::size_t>(i)] = f32_to_bf16(1.0e-4f * ((i & 1) ? 1.0f : -1.0f));
    }
    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_w(h_w.size() * sizeof(float));
    cuda::DeviceBuffer d_o_e8(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_o_e5(h_x.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_w.data(), h_w.data(), d_w.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));

    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(d_x.data()),
                            static_cast<const float*>(d_w.data()), 1, k_cols,
                            mg::k_default_post_norm_eps,
                            static_cast<__nv_bfloat16*>(d_o_e8.data()), stream.get());
    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(d_x.data()),
                            static_cast<const float*>(d_w.data()), 1, k_cols,
                            mg::k_default_rms_norm_eps,
                            static_cast<__nv_bfloat16*>(d_o_e5.data()), stream.get());

    std::vector<uint16_t> o_e8(k_cols);
    std::vector<uint16_t> o_e5(k_cols);
    CUDA_CHECK(cudaMemcpyAsync(o_e8.data(), d_o_e8.data(), d_o_e8.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(o_e5.data(), d_o_e5.data(), d_o_e5.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());

    const float v_e8 = std::abs(bf16_to_f32(o_e8[0]));
    const float v_e5 = std::abs(bf16_to_f32(o_e5[0]));
    SEPPIA_TEST_CHECK(v_e8 > 0.65f && v_e8 < 0.75f);
    SEPPIA_TEST_CHECK(v_e5 < 0.05f);
    SEPPIA_TEST_CHECK(v_e8 > 10.0f * v_e5);
}

void test_apply_logit_softcap_edges() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    const std::vector<float> in{
        0.0f,
        1.0f,
        -1.0f,
        50.0f,
        -50.0f,
        1.0e6f,
        -1.0e6f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    cuda::DeviceBuffer d_logits(in.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), in.data(), d_logits.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    kernels::head::apply_logit_softcap(static_cast<float*>(d_logits.data()), in.size(),
                                       mg::k_default_output_multiplier,
                                       mg::k_default_final_logit_softcapping, stream.get());
    std::vector<float> out(in.size(), 0.0f);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_logits.data(), d_logits.bytes(),
                               cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_download(stream.get());

    SEPPIA_TEST_CHECK(std::abs(out[0]) < 1e-6f);
    for (std::size_t i = 1; i < 7; ++i) {
        const double ref =
            static_cast<double>(mg::k_default_final_logit_softcapping) *
            std::tanh(static_cast<double>(in[i]) *
                      static_cast<double>(mg::k_default_output_multiplier) /
                      static_cast<double>(mg::k_default_final_logit_softcapping));
        SEPPIA_TEST_CHECK(std::abs(static_cast<double>(out[i]) - ref) < 1e-4);
    }
    SEPPIA_TEST_CHECK(std::abs(out[7] - mg::k_default_final_logit_softcapping) < 1e-5f);
    SEPPIA_TEST_CHECK(std::abs(out[8] + mg::k_default_final_logit_softcapping) < 1e-5f);
    SEPPIA_TEST_CHECK(std::isnan(out[9]));
}

void test_apply_edit_bf16() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_rows = 2;
    constexpr int k_hidden = 128;
    std::vector<uint16_t> h_x(static_cast<std::size_t>(k_rows) * k_hidden);
    std::vector<float> h_steer(k_hidden);
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_hidden; ++c) {
            h_x[static_cast<std::size_t>(r * k_hidden + c)] =
                f32_to_bf16(0.25f * static_cast<float>(r + 1) + 0.01f * static_cast<float>(c));
        }
    }
    for (int c = 0; c < k_hidden; ++c) h_steer[static_cast<std::size_t>(c)] = 0.5f;

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_s(h_steer.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_s.data(), h_steer.data(), d_s.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    edit::Visit v{};
    v.steer_vec = static_cast<const float*>(d_s.data());
    v.steer_alpha = 2.0f;
    mg::kernels_mg::apply_edit_bf16(d_x.data(), k_rows, k_hidden, v, stream.get());

    std::vector<uint16_t> out(h_x.size());
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_x.data(), d_x.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());

    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const float want = bf16_to_f32(h_x[i]) + 1.0f;
        const float got = bf16_to_f32(out[i]);
        SEPPIA_TEST_CHECK(std::abs(got - want) < 0.03f);
    }
}

}  // namespace

int main() {
    if (seppia::test::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_muse_glimmer", [] {
        test_swa_ring_write_stage_and_commit();
        test_post_norm_eps_mutation_proof();
        test_apply_logit_softcap_edges();
        test_apply_edit_bf16();
    });
}
