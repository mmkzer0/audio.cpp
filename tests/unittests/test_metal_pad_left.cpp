#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include "engine/framework/core/backend.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Differential tests for Metal GGML_OP_PAD left-padding (kernel_pad_left_f32_4
// vectorized row-axis F32 fast path and scalar fallback guards):
//   - bit-exact parity against CPU GGML_OP_PAD across contiguous row-axis shapes
//     (zero prefix only, zero prefix + zero suffix, multi-threadgroup sizes,
//     16-byte-aligned views, and signed zero / special finite bit patterns)
//   - bit-exact fallback parity when any fast-path precondition does not hold
//     (ne0 % 4 != 0, lp0 > 0, rp0 > 0, ne2/ne3 > 1, non-contiguous transposed
//     source, 4-byte misaligned view offset, F16 and I32 tensors)

namespace {

std::vector<float> make_f32_values(size_t count, float phase) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        if (i == 0) {
            out[i] = -0.0f;
        } else if (i == 1) {
            out[i] = 1e-38f;
        } else {
            out[i] = std::sin(float(i) * 0.29f + phase) * 3.5f;
        }
    }
    return out;
}

void assert_bit_exact_bytes(
    const std::vector<uint8_t> & ref,
    const std::vector<uint8_t> & got,
    const std::string & label) {
    if (ref.size() != got.size()) {
        throw std::runtime_error(label + ": byte size mismatch");
    }
    if (std::memcmp(ref.data(), got.data(), ref.size()) != 0) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i] != got[i]) {
                std::cerr << label << " first mismatch at byte=" << i
                          << " ref=0x" << std::hex << int(ref[i])
                          << " got=0x" << int(got[i]) << std::dec << '\n';
                break;
            }
        }
        throw std::runtime_error(label + ": bit mismatch");
    }
}

struct GraphRunner {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_backend_t backend = nullptr;

    explicit GraphRunner(ggml_backend_t b, size_t mem = 16 * 1024 * 1024) : backend(b) {
        ctx = ggml_init({mem, nullptr, true});
        if (!ctx) throw std::runtime_error("ggml_init failed");
        graph = ggml_new_graph_custom(ctx, 128, false);
    }

    ~GraphRunner() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }

    void allocate() {
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) {
            throw std::runtime_error("ggml_gallocr_alloc_graph failed");
        }
    }

    void compute() {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ggml_backend_graph_compute failed");
        }
        ggml_backend_synchronize(backend);
    }
};

struct PadCase {
    std::string label;
    ggml_type type;
    int64_t ne[4];
    int lp[4];
    int rp[4];
};

std::vector<uint8_t> make_input_bytes(ggml_type type, size_t count, float phase) {
    if (type == GGML_TYPE_F32) {
        auto vals = make_f32_values(count, phase);
        std::vector<uint8_t> bytes(count * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        return bytes;
    }
    if (type == GGML_TYPE_F16) {
        auto vals = make_f32_values(count, phase);
        std::vector<ggml_fp16_t> f16(count);
        for (size_t i = 0; i < count; ++i) {
            f16[i] = ggml_fp32_to_fp16(vals[i]);
        }
        std::vector<uint8_t> bytes(count * sizeof(ggml_fp16_t));
        std::memcpy(bytes.data(), f16.data(), bytes.size());
        return bytes;
    }
    if (type == GGML_TYPE_I32) {
        std::vector<int32_t> vals(count);
        for (size_t i = 0; i < count; ++i) {
            vals[i] = int32_t((i * 17 + 3) % 1009) - 500;
        }
        std::vector<uint8_t> bytes(count * sizeof(int32_t));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        return bytes;
    }
    throw std::runtime_error("unsupported test type");
}

std::vector<uint8_t> make_reference_pad_bytes(
    const PadCase & tc,
    const std::vector<uint8_t> & input_bytes) {
    const size_t elem_size = ggml_type_size(tc.type);
    const int64_t out_ne[4] = {
        tc.ne[0] + tc.lp[0] + tc.rp[0],
        tc.ne[1] + tc.lp[1] + tc.rp[1],
        tc.ne[2] + tc.lp[2] + tc.rp[2],
        tc.ne[3] + tc.lp[3] + tc.rp[3],
    };
    const size_t out_elems = size_t(out_ne[0]) * size_t(out_ne[1]) * size_t(out_ne[2]) * size_t(out_ne[3]);
    std::vector<uint8_t> out(out_elems * elem_size, 0);
    for (int64_t i3 = 0; i3 < tc.ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tc.ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tc.ne[1]; ++i1) {
                const size_t src_row = size_t(((i3 * tc.ne[2] + i2) * tc.ne[1] + i1) * tc.ne[0]);
                const size_t dst_row = size_t(
                    ((((i3 + tc.lp[3]) * out_ne[2] + (i2 + tc.lp[2])) * out_ne[1] + (i1 + tc.lp[1])) * out_ne[0])
                    + tc.lp[0]);
                std::memcpy(
                    out.data() + dst_row * elem_size,
                    input_bytes.data() + src_row * elem_size,
                    size_t(tc.ne[0]) * elem_size);
            }
        }
    }
    return out;
}

std::vector<uint8_t> run_pad_case(
    ggml_backend_t backend,
    const PadCase & tc,
    const std::vector<uint8_t> & input_bytes) {
    GraphRunner gr(backend);
    ggml_tensor * src = ggml_new_tensor_4d(gr.ctx, tc.type, tc.ne[0], tc.ne[1], tc.ne[2], tc.ne[3]);
    ggml_set_input(src);
    ggml_tensor * out = ggml_pad_ext(
        gr.ctx, src,
        tc.lp[0], tc.rp[0],
        tc.lp[1], tc.rp[1],
        tc.lp[2], tc.rp[2],
        tc.lp[3], tc.rp[3]);
    if (!ggml_backend_supports_op(backend, out)) {
        throw std::runtime_error(tc.label + ": backend rejected GGML_OP_PAD");
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gr.graph, out);
    gr.allocate();
    ggml_backend_tensor_set(src, input_bytes.data(), 0, input_bytes.size());
    gr.compute();
    std::vector<uint8_t> result(ggml_nbytes(out));
    ggml_backend_tensor_get(out, result.data(), 0, result.size());
    return result;
}

// Verify contiguous 2D views at both 16-byte-aligned (fast path) and 4-byte-misaligned
// (scalar fallback) byte offsets match CPU bit-for-bit.
void check_view_offset_parity(ggml_backend_t cpu, ggml_backend_t metal, size_t offset_elems) {
    const int64_t ne0 = 16;
    const int64_t ne1 = 24;
    const int64_t total_base = ne0 * ne1 + int64_t(offset_elems);
    const int lp1 = 5;
    const int rp1 = 3;

    auto base_vals = make_f32_values(size_t(total_base), 0.7f);
    std::vector<uint8_t> base_bytes(base_vals.size() * sizeof(float));
    std::memcpy(base_bytes.data(), base_vals.data(), base_bytes.size());

    auto run = [&](ggml_backend_t backend) {
        GraphRunner gr(backend);
        ggml_tensor * base = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, total_base);
        ggml_set_input(base);
        ggml_tensor * view = ggml_view_2d(
            gr.ctx, base, ne0, ne1, ne0 * sizeof(float), offset_elems * sizeof(float));
        ggml_tensor * out = ggml_pad_ext(gr.ctx, view, 0, 0, lp1, rp1, 0, 0, 0, 0);
        if (!ggml_backend_supports_op(backend, out)) {
            throw std::runtime_error("view offset pad rejected");
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gr.graph, out);
        gr.allocate();
        ggml_backend_tensor_set(base, base_bytes.data(), 0, base_bytes.size());
        gr.compute();
        std::vector<uint8_t> res(ggml_nbytes(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size());
        return res;
    };

    assert_bit_exact_bytes(
        run(cpu),
        run(metal),
        "view_offset_elems=" + std::to_string(offset_elems));
}

// Non-contiguous transposed source must fall back to scalar kernel_pad_left_f32.
void check_noncontiguous_parity(ggml_backend_t cpu, ggml_backend_t metal) {
    const int64_t rows = 12;
    const int64_t cols = 20;
    auto vals = make_f32_values(size_t(rows * cols), 1.2f);
    std::vector<uint8_t> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());

    auto run = [&](ggml_backend_t backend) {
        GraphRunner gr(backend);
        ggml_tensor * src = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, cols, rows);
        ggml_set_input(src);
        ggml_tensor * tr = ggml_transpose(gr.ctx, src); // [rows=12, cols=20], non-contiguous
        ggml_tensor * out = ggml_pad_ext(gr.ctx, tr, 0, 0, 4, 2, 0, 0, 0, 0);
        if (!ggml_backend_supports_op(backend, out)) {
            throw std::runtime_error("noncontiguous pad rejected");
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gr.graph, out);
        gr.allocate();
        ggml_backend_tensor_set(src, bytes.data(), 0, bytes.size());
        gr.compute();
        std::vector<uint8_t> res(ggml_nbytes(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size());
        return res;
    };

    assert_bit_exact_bytes(run(cpu), run(metal), "noncontiguous_transpose");
}

} // namespace

int main() {
    engine::core::ensure_backends_loaded();
    ggml_backend_t metal = nullptr;
    try {
        metal = engine::core::init_backend({engine::core::BackendType::Metal, 0, 1});
    } catch (...) {
        metal = nullptr;
    }
    if (metal == nullptr) {
        std::cout << "SKIP: Metal backend unavailable\n";
        return 77;
    }
    ggml_backend_t cpu = nullptr;
    try {
        cpu = engine::core::init_backend({engine::core::BackendType::Cpu, 0, 1});
    } catch (...) {
        cpu = nullptr;
    }
    if (cpu == nullptr) {
        std::cerr << "CPU backend unavailable\n";
        ggml_backend_free(metal);
        return 1;
    }

    try {
        const std::vector<PadCase> cases = {
            // Fast path: contiguous F32 row-axis pad_left (ne0 % 4 == 0, lp1 > 0)
            {"f32_vec_min_4x1_lp1",        GGML_TYPE_F32, {4,    1,   1, 1}, {0, 1, 0, 0}, {0, 0, 0, 0}},
            {"f32_vec_12x17_lp3_rp5",      GGML_TYPE_F32, {12,   17,  1, 1}, {0, 3, 0, 0}, {0, 5, 0, 0}},
            {"f32_vec_64x128_lp6_rp0",     GGML_TYPE_F32, {64,   128, 1, 1}, {0, 6, 0, 0}, {0, 0, 0, 0}},
            {"f32_vec_128x257_lp4_rp4",    GGML_TYPE_F32, {128,  257, 1, 1}, {0, 4, 0, 0}, {0, 4, 0, 0}},
            {"f32_vec_256x512_lp12_rp0",   GGML_TYPE_F32, {256,  512, 1, 1}, {0, 12, 0, 0}, {0, 0, 0, 0}},
            {"f32_vec_1024x120_lp7_rp3",   GGML_TYPE_F32, {1024, 120, 1, 1}, {0, 7, 0, 0}, {0, 3, 0, 0}},
            // Fallback guards: must fall back to scalar kernel_pad_left_*
            {"f32_fallback_ne0_mod4_6",    GGML_TYPE_F32, {6,    19,  1, 1}, {0, 3, 0, 0}, {0, 2, 0, 0}},
            {"f32_fallback_ne0_mod4_13",   GGML_TYPE_F32, {13,   11,  1, 1}, {0, 5, 0, 0}, {0, 0, 0, 0}},
            {"f32_fallback_lp0_nonzero",   GGML_TYPE_F32, {16,   10,  1, 1}, {2, 3, 0, 0}, {0, 0, 0, 0}},
            {"f32_fallback_rp0_nonzero",   GGML_TYPE_F32, {16,   10,  1, 1}, {0, 3, 0, 0}, {4, 0, 0, 0}},
            {"f32_fallback_ne2_gt1",       GGML_TYPE_F32, {16,   10,  3, 1}, {0, 2, 0, 0}, {0, 1, 0, 0}},
            {"f32_fallback_ne3_gt1",       GGML_TYPE_F32, {8,    6,   2, 2}, {0, 1, 0, 0}, {0, 0, 0, 0}},
            {"f32_fallback_lp2_nonzero",   GGML_TYPE_F32, {16,   8,   2, 1}, {0, 1, 1, 0}, {0, 0, 0, 0}},
            {"f16_fallback_row_axis",      GGML_TYPE_F16, {32,   16,  1, 1}, {0, 3, 0, 0}, {0, 2, 0, 0}},
            {"i32_fallback_row_axis",      GGML_TYPE_I32, {32,   16,  1, 1}, {0, 3, 0, 0}, {0, 2, 0, 0}},
        };

        float phase = 0.1f;
        for (const auto & tc : cases) {
            const size_t count = size_t(tc.ne[0]) * size_t(tc.ne[1]) * size_t(tc.ne[2]) * size_t(tc.ne[3]);
            const auto input_bytes = make_input_bytes(tc.type, count, phase);
            phase += 0.37f;
            const auto metal_bytes = run_pad_case(metal, tc, input_bytes);
            if (tc.type == GGML_TYPE_F32) {
                assert_bit_exact_bytes(run_pad_case(cpu, tc, input_bytes), metal_bytes, tc.label);
            } else {
                assert_bit_exact_bytes(make_reference_pad_bytes(tc, input_bytes), metal_bytes, tc.label);
            }
        }

        // View offsets: 4 floats (16 bytes -> fast path) and 1 float (4 bytes -> scalar fallback).
        check_view_offset_parity(cpu, metal, 4);
        check_view_offset_parity(cpu, metal, 1);

        // Non-contiguous transposed source -> scalar fallback.
        check_noncontiguous_parity(cpu, metal);

        ggml_backend_free(metal);
        ggml_backend_free(cpu);
        std::cout << "metal_pad_left_test PASSED (" << (cases.size() + 3) << " cases)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "metal_pad_left_test FAILED: " << e.what() << '\n';
        ggml_backend_free(metal);
        ggml_backend_free(cpu);
        return 1;
    }
}
