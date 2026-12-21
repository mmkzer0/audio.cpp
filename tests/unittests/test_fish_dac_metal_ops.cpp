#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "test_assert.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace engine;

std::vector<float> patterned(size_t count, float phase, float scale) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        out[i] = scale * (std::sin(phase + 0.131f * x) + 0.45f * std::cos(phase * 0.7f + 0.083f * x));
    }
    return out;
}

bool has_op(ggml_cgraph * graph, ggml_op op) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i)->op == op) {
            return true;
        }
    }
    return false;
}

void test_snake1d_metal(ggml_backend_t metal_backend, ggml_backend_t cpu_backend) {
    for (const bool with_inv_alpha : {false, true}) {
        const int64_t channels = 24;
        const int64_t frames = 37;
        const auto shape = core::TensorShape::from_dims({1, channels, frames});

        auto run_once = [&](ggml_backend_t backend, core::BackendType build_type, int repeat, bool expect_fused) {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(
                ggml_init({16 * 1024 * 1024, nullptr, true}), ggml_free);
            test::require(gctx != nullptr, "ggml_init failed");
            core::ModuleBuildContext ctx{gctx.get(), "snake1d_test", build_type};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, shape);
            auto alpha = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({channels}));
            modules::Snake1dWeights weights{alpha, std::nullopt};
            if (with_inv_alpha) {
                weights.inverse_alpha = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({channels}));
            }
            auto out = modules::Snake1dModule({channels}).build(ctx, input, weights);
            auto * graph = ggml_new_graph_custom(gctx.get(), 128, false);
            ggml_build_forward_expand(graph, out.tensor);
            test::require(has_op(graph, GGML_OP_SNAKE_1D) == expect_fused,
                          "Snake1dModule fusion selection mismatch");

            std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
                ggml_backend_alloc_ctx_tensors(gctx.get(), backend), ggml_backend_buffer_free);
            test::require(buf != nullptr, "backend tensor alloc failed");

            auto x = patterned(static_cast<size_t>(shape.num_elements()), 0.3f + 0.5f * repeat, 2.0f);
            auto a = patterned(static_cast<size_t>(channels), 1.1f + 0.2f * repeat, 0.7f);
            for (float & v : a) {
                v = 0.25f + std::abs(v);
            }
            core::write_tensor_float(input, x);
            core::write_tensor_float(alpha, a);
            if (with_inv_alpha) {
                std::vector<float> inv_a(a.size());
                for (size_t i = 0; i < a.size(); ++i) {
                    inv_a[i] = 1.0f / (a[i] + 1.0e-9f);
                }
                core::write_tensor_float(*weights.inverse_alpha, inv_a);
            }

            test::require(core::compute_backend_graph(backend, graph) == GGML_STATUS_SUCCESS,
                          "Snake1d graph execution failed");
            auto result = core::read_tensor_f32(out.tensor);
            core::release_backend_graph_resources(backend, graph, true);
            return result;
        };

        std::vector<float> first_metal;
        for (const int repeat : {0, 1, 0}) {
            const auto expected = run_once(cpu_backend, core::BackendType::Cpu, repeat, false);
            const auto actual = run_once(metal_backend, core::BackendType::Metal, repeat, !with_inv_alpha);
            test::require(actual.size() == expected.size(), "Snake1d output size mismatch");
            float max_diff = 0.0f;
            for (size_t i = 0; i < actual.size(); ++i) {
                test::require(std::isfinite(actual[i]), "Snake1d non-finite output");
                max_diff = std::max(max_diff, std::abs(actual[i] - expected[i]));
            }
            test::require(max_diff <= 1.0e-5f, "Snake1d Metal vs CPU parity mismatch");
            if (first_metal.empty()) {
                first_metal = actual;
            } else if (repeat == 0) {
                test::require(std::memcmp(first_metal.data(), actual.data(), actual.size() * sizeof(float)) == 0,
                              "Snake1d Metal output not deterministic across repeats");
            }
        }
    }
}

void test_conv_transpose1d_channel_fast_out(ggml_backend_t metal_backend) {
    struct Case {
        int64_t in_ch;
        int64_t out_ch;
        int stride;
        int64_t frames;
        bool use_bias;
    };
    const Case cases[] = {
        {32, 16, 8, 7, true},
        {24, 12, 8, 5, false},
        {16, 8, 4, 9, true},
        {16, 8, 2, 11, true},
    };

    for (const auto & tc : cases) {
        const modules::ConvTranspose1dConfig cfg{
            tc.in_ch, tc.out_ch, 2 * tc.stride, tc.stride, 0, 1, tc.use_bias};

        std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(
            ggml_init({64 * 1024 * 1024, nullptr, true}), ggml_free);
        test::require(gctx != nullptr, "ggml_init failed");
        core::ModuleBuildContext ctx{gctx.get(), "conv_t_cf_test", core::BackendType::Metal};
        test::require(modules::is_conv_transpose1d_col2im_fast_path_eligible(ctx, cfg),
                      "expected Fish DAC stride config to be eligible");

        auto input_cf = core::make_tensor(
            ctx, GGML_TYPE_F32, core::TensorShape::from_dims({tc.frames, tc.in_ch}));
        auto weight = core::make_tensor(
            ctx, GGML_TYPE_F32, core::TensorShape::from_dims({tc.in_ch, tc.out_ch, cfg.kernel_size}));
        modules::ConvTranspose1dWeights weights{weight, std::nullopt, std::nullopt};
        if (tc.use_bias) {
            weights.bias = core::make_tensor(
                ctx, GGML_TYPE_F32, core::TensorShape::from_dims({tc.out_ch}));
        }

        ggml_tensor * ref_tf = modules::conv_transpose1d_col2im_channel_fast(ctx, weights, input_cf.tensor, cfg);
        ggml_tensor * cand_cf = modules::conv_transpose1d_col2im_channel_fast_out(ctx, weights, input_cf.tensor, cfg);
        test::require(cand_cf->ne[0] == tc.out_ch && cand_cf->ne[1] == ref_tf->ne[0],
                      "channel-fast conv_transpose1d output shape mismatch");

        auto * graph = ggml_new_graph_custom(gctx.get(), 256, false);
        ggml_build_forward_expand(graph, ref_tf);
        ggml_build_forward_expand(graph, cand_cf);

        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
            ggml_backend_alloc_ctx_tensors(gctx.get(), metal_backend), ggml_backend_buffer_free);
        test::require(buf != nullptr, "backend alloc failed");

        core::write_tensor_float(input_cf, patterned(static_cast<size_t>(tc.in_ch * tc.frames), 0.41f, 1.0f));
        core::write_tensor_float(
            weight, patterned(static_cast<size_t>(tc.in_ch * tc.out_ch * cfg.kernel_size), 0.73f, 0.2f));
        if (tc.use_bias) {
            core::write_tensor_float(*weights.bias, patterned(static_cast<size_t>(tc.out_ch), 1.19f, 0.15f));
        }

        test::require(core::compute_backend_graph(metal_backend, graph) == GGML_STATUS_SUCCESS,
                      "conv_transpose1d graph execution failed");
        const auto ref_vals = core::read_tensor_f32(ref_tf);
        const auto cand_vals = core::read_tensor_f32(cand_cf);
        core::release_backend_graph_resources(metal_backend, graph, true);

        const int64_t frames_out = ref_tf->ne[0];
        float max_abs_val = 1.0f;
        float max_diff = 0.0f;
        for (int64_t f = 0; f < frames_out; ++f) {
            for (int64_t c = 0; c < tc.out_ch; ++c) {
                const float r = ref_vals[static_cast<size_t>(c * frames_out + f)];
                const float v = cand_vals[static_cast<size_t>(f * tc.out_ch + c)];
                test::require(std::isfinite(v), "non-finite conv_transpose1d output");
                max_abs_val = std::max(max_abs_val, std::abs(r));
                max_diff = std::max(max_diff, std::abs(v - r));
            }
        }
        test::require(max_diff <= 1.0e-5f * max_abs_val,
                      "conv_transpose1d_col2im_channel_fast_out differs from reference");
    }
}

void test_conv_transpose1d_channel_fast_out_guards() {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(
        ggml_init({8 * 1024 * 1024, nullptr, true}), ggml_free);
    test::require(gctx != nullptr, "ggml_init failed");

    auto expect_throw = [](auto && fn, const char * msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        test::require(threw, msg);
    };

    core::ModuleBuildContext cpu_ctx{gctx.get(), "cpu_guard", core::BackendType::Cpu};
    core::ModuleBuildContext metal_ctx{gctx.get(), "metal_guard", core::BackendType::Metal};
    const modules::ConvTranspose1dConfig valid_cfg{8, 4, 4, 2, 0, 1, false};
    const modules::ConvTranspose1dConfig bad_dilation_cfg{8, 4, 4, 2, 0, 2, false};

    auto input_cf = core::make_tensor(metal_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({5, 8}));
    auto weight = core::make_tensor(metal_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({8, 4, 4}));
    modules::ConvTranspose1dWeights weights{weight, std::nullopt, std::nullopt};

    expect_throw([&]() {
        (void) modules::conv_transpose1d_col2im_channel_fast_out(cpu_ctx, weights, input_cf.tensor, valid_cfg);
    }, "expected non-Metal build context to be rejected");

    expect_throw([&]() {
        (void) modules::conv_transpose1d_col2im_channel_fast_out(metal_ctx, weights, input_cf.tensor, bad_dilation_cfg);
    }, "expected ineligible dilation config to be rejected");

    ggml_tensor * transposed = ggml_transpose(gctx.get(), input_cf.tensor);
    expect_throw([&]() {
        (void) modules::conv_transpose1d_col2im_channel_fast_out(metal_ctx, weights, transposed, valid_cfg);
    }, "expected non-contiguous input to be rejected");
}

}  // namespace

int main() {
    ggml_backend_t metal_backend = nullptr;
    try {
        metal_backend = engine::core::init_backend({engine::core::BackendType::Metal, 0, 1});
    } catch (...) {
        metal_backend = nullptr;
    }
    if (metal_backend == nullptr) {
        std::cout << "SKIP: Metal backend unavailable\n";
        return 77;
    }

    ggml_backend_t cpu_backend = engine::core::init_backend({engine::core::BackendType::Cpu, 0, 2});
    test::require(cpu_backend != nullptr, "CPU backend init failed");

    try {
        test_snake1d_metal(metal_backend, cpu_backend);
        test_conv_transpose1d_channel_fast_out(metal_backend);
        test_conv_transpose1d_channel_fast_out_guards();
    } catch (...) {
        ggml_backend_free(cpu_backend);
        ggml_backend_free(metal_backend);
        throw;
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_free(metal_backend);
    std::cout << "PASS: Snake1d Metal fusion and channel-fast conv_transpose1d helper\n";
    return 0;
}
