#include "engine/framework/core/module.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace core = engine::core;
using namespace engine::modules;

constexpr size_t kGraphBytes = 8 * 1024 * 1024;
constexpr size_t kGraphNodes = 2048;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool is_round_bf16(const ggml_tensor * node) {
    return node != nullptr && node->op == GGML_OP_UNARY &&
        ggml_get_unary_op(node) == GGML_UNARY_OP_ROUND_BF16;
}

int count_op(ggml_cgraph * graph, ggml_op op) {
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        count += node != nullptr && node->op == op ? 1 : 0;
    }
    return count;
}

int count_round_bf16(ggml_cgraph * graph) {
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        count += is_round_bf16(ggml_graph_node(graph, i)) ? 1 : 0;
    }
    return count;
}

std::string graph_dump(ggml_cgraph * graph) {
    std::ostringstream out;
    out << "nodes=" << ggml_graph_n_nodes(graph) << '\n';
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr) {
            out << i << ":null\n";
            continue;
        }
        out << i << ":" << (is_round_bf16(node) ? "ROUND_BF16" : ggml_op_name(node->op))
            << " ne=[" << node->ne[0] << "," << node->ne[1] << "," << node->ne[2] << "," << node->ne[3] << "]"
            << " nb=[" << node->nb[0] << "," << node->nb[1] << "," << node->nb[2] << "," << node->nb[3] << "]"
            << " offs=" << node->view_offs << " type=" << ggml_type_name(node->type);
        if (node->src[0] != nullptr) {
            out << " src0=" << (is_round_bf16(node->src[0]) ? "ROUND_BF16" : ggml_op_name(node->src[0]->op));
        }
        out << '\n';
    }
    return out.str();
}

core::TensorValue make_tensor(
    core::ModuleBuildContext & ctx,
    ggml_type type,
    std::initializer_list<int64_t> dims) {
    return core::make_tensor(ctx, type, core::TensorShape::from_dims(dims));
}

std::vector<ggml_tensor *> graph_nodes(ggml_cgraph * graph) {
    std::vector<ggml_tensor *> nodes;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        nodes.push_back(ggml_graph_node(graph, i));
    }
    return nodes;
}

core::TensorValue make_offset_view(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & base,
    const core::TensorShape & shape,
    size_t offset_bytes,
    bool contiguous_rows = true) {
    const auto dims = core::to_ggml_dims(shape);
    const size_t element_size = ggml_type_size(base.type);
    ggml_tensor * view = nullptr;
    if (shape.rank == 4) {
        const size_t nb1 = contiguous_rows ? element_size * dims[0] : element_size * (dims[0] + 4);
        const size_t nb2 = nb1 * dims[1];
        const size_t nb3 = nb2 * dims[2];
        view = ggml_view_4d(ctx.ggml, base.tensor, dims[0], dims[1], dims[2], dims[3],
            nb1, nb2, nb3, offset_bytes);
    } else if (shape.rank == 3) {
        const size_t nb1 = contiguous_rows ? element_size * dims[0] : element_size * (dims[0] + 4);
        const size_t nb2 = nb1 * dims[1];
        view = ggml_view_3d(ctx.ggml, base.tensor, dims[0], dims[1], dims[2], nb1, nb2, offset_bytes);
    } else {
        throw std::runtime_error("unsupported test view rank");
    }
    return core::wrap_tensor(view, shape, base.type);
}

void test_layout_predicate_and_ensure() {
    ggml_init_params params{kGraphBytes, nullptr, true};
    ggml_context * ggml = ggml_init(params);
    if (ggml == nullptr) {
        throw std::runtime_error("failed to initialize layout test context");
    }
    try {
        core::ModuleBuildContext metal_ctx{ggml, "layout_test", core::BackendType::Metal};
        core::ModuleBuildContext cpu_ctx{ggml, "layout_test", core::BackendType::Cpu};
        const auto base = make_tensor(metal_ctx, GGML_TYPE_F32, {1, 1, 1, 128});
        // 16-byte aligned single-row offset view, [1,1,4,16].
        const auto single_row = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 64);
        require(core::has_single_row_offset_view_layout(single_row),
            "single-row aligned offset view must be recognized");
        require(core::ensure_backend_addressable_layout(metal_ctx, single_row).tensor == single_row.tensor,
            "Metal must consume single-row offset view without materializing");
        const auto cpu_result = core::ensure_backend_addressable_layout(cpu_ctx, single_row);
        require(cpu_result.tensor != single_row.tensor && cpu_result.tensor->op == GGML_OP_CONT,
            "non-Metal must materialize single-row offset view");
        require(cpu_result.tensor->view_offs == 0,
            "materialized layout must have zero view offset");

        // Rank-3 packed QKV slice shape [1,1,64] with offset 64 bytes.
        const auto slice = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 64}), 64);
        require(core::has_single_row_offset_view_layout(slice),
            "single-row rank-3 offset slice must be recognized");
        require(core::ensure_backend_addressable_layout(metal_ctx, slice).tensor == slice.tensor,
            "Metal must consume single-row rank-3 offset slice");

        const auto misaligned = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 8);
        require(!core::has_single_row_offset_view_layout(misaligned),
            "misaligned offset view must not be accepted");
        require(core::ensure_backend_addressable_layout(metal_ctx, misaligned).tensor != misaligned.tensor,
            "misaligned offset view must materialize on Metal");

        const auto unshifted = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 0);
        require(!core::has_single_row_offset_view_layout(unshifted),
            "zero-offset view is not an offset view");
        require(core::has_backend_addressable_layout(unshifted.tensor),
            "zero-offset contiguous view stays addressable");

        const auto multi_row = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 2, 2, 16}), 64);
        require(!core::has_single_row_offset_view_layout(multi_row),
            "multi-step offset view must not be recognized as single-row");
        require(core::ensure_backend_addressable_layout(metal_ctx, multi_row).tensor != multi_row.tensor,
            "Metal must still materialize multi-step offset view");

        const auto batched = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({2, 1, 2, 16}), 64);
        require(!core::has_single_row_offset_view_layout(batched),
            "batched offset view must not be recognized as single-row");
        require(core::ensure_backend_addressable_layout(metal_ctx, batched).tensor != batched.tensor,
            "Metal must still materialize batched offset view");

        const auto non_contiguous = make_offset_view(
            metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 64, false);
        require(!core::has_single_row_offset_view_layout(non_contiguous),
            "non-contiguous offset view must not be recognized");
        require(core::ensure_backend_addressable_layout(metal_ctx, non_contiguous).tensor != non_contiguous.tensor,
            "non-contiguous offset view must materialize");

        const auto f16_base = make_tensor(metal_ctx, GGML_TYPE_F16, {1, 1, 1, 128});
        const auto f16_view = make_offset_view(metal_ctx, f16_base, core::TensorShape::from_dims({1, 1, 4, 16}), 64);
        require(!core::has_single_row_offset_view_layout(f16_view),
            "non-F32 offset view must not use the Metal offset acceptance");
    } catch (...) {
        ggml_free(ggml);
        throw;
    }
    ggml_free(ggml);
}

struct LayerGraph {
    ggml_context * ggml = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * key_cache = nullptr;
    ggml_tensor * value_cache = nullptr;
    ggml_tensor * cache_slot = nullptr;
    int64_t q_out = 0;
    int64_t kv_out = 0;
    int64_t head_dim = 0;
    int64_t kv_heads = 0;
    size_t k_offset = 0;
    size_t v_offset = 0;
};

enum class GraphKind {
    Tail,
    Block,
    Eager,
    Batched,
};

LayerGraph build_layer_graph(
    core::BackendType backend_type,
    bool use_qk_norm,
    std::initializer_list<int64_t> input_dims,
    GraphKind kind) {
    LayerGraph result;
    ggml_init_params params{kGraphBytes, nullptr, true};
    result.ggml = ggml_init(params);
    if (result.ggml == nullptr) {
        throw std::runtime_error("failed to initialize decoder graph test context");
    }
    core::ModuleBuildContext ctx{result.ggml, "decoder_offset_view_test", backend_type};
    constexpr int64_t hidden = 64;
    constexpr int64_t heads = 4;
    constexpr int64_t kv_heads = 2;
    constexpr int64_t head_dim = 16;
    constexpr int64_t intermediate = 32;
    constexpr int64_t q_out = heads * head_dim;
    constexpr int64_t kv_out = kv_heads * head_dim;
    constexpr int64_t qkv_out = q_out + 2 * kv_out;
    constexpr int64_t cache_steps = 4;
    result.q_out = q_out;
    result.kv_out = kv_out;
    result.head_dim = head_dim;
    result.kv_heads = kv_heads;
    result.k_offset = static_cast<size_t>(q_out) * sizeof(float);
    result.v_offset = static_cast<size_t>(q_out + kv_out) * sizeof(float);

    const auto input = make_tensor(ctx, GGML_TYPE_F32, input_dims);
    auto steps_it = input_dims.begin();
    const int64_t batch = *steps_it;
    ++steps_it;
    const int64_t steps = *steps_it;
    const bool batched = kind == GraphKind::Batched;
    const auto positions = make_tensor(ctx, GGML_TYPE_I32, {batched ? batch : steps});
    const auto cache_key = make_tensor(
        ctx, GGML_TYPE_F16, {batched ? batch : 1, cache_steps, kv_heads, head_dim});
    const auto cache_value = make_tensor(
        ctx, GGML_TYPE_F16, {batched ? batch : 1, cache_steps, kv_heads, head_dim});
    const auto cache_slot = make_tensor(
        ctx,
        (batched || kind == GraphKind::Block) ? GGML_TYPE_I32 : GGML_TYPE_I64,
        {batched ? batch : (kind == GraphKind::Block ? steps : 1)});
    const auto attention_mask = kind == GraphKind::Eager
        ? make_tensor(ctx, GGML_TYPE_F16, {1, 1, steps, steps})
        : make_tensor(ctx, GGML_TYPE_F16, {batched ? batch : 1, 1, 1, cache_steps});
    result.key_cache = cache_key.tensor;
    result.value_cache = cache_value.tensor;
    result.cache_slot = cache_slot.tensor;

    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.self_attention.qkv_weight =
        make_tensor(ctx, GGML_TYPE_Q8_0, {qkv_out, hidden});
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_F32, {hidden, hidden});
    weights.mlp.gate_up_proj = LinearWeights{
        make_tensor(ctx, GGML_TYPE_F32, {intermediate * 2, hidden}),
        std::nullopt,
    };
    weights.mlp.down_proj = {
        make_tensor(ctx, GGML_TYPE_F32, {hidden, intermediate}),
        std::nullopt,
    };

    DecoderLayerConfig config;
    config.hidden_size = hidden;
    config.num_attention_heads = heads;
    config.num_key_value_heads = kv_heads;
    config.head_dim = head_dim;
    config.intermediate_size = intermediate;
    config.rms_norm_eps = 1e-5f;
    config.rope_type = GGML_ROPE_TYPE_NORMAL;
    config.qkv_layout = DecoderQKVLayout::PackedQKV;
    config.use_qk_norm = use_qk_norm;
    config.position_encoding = DecoderPositionEncoding::Rotary;
    config.activation_cast.enabled = true;
    config.activation_cast.type = GGML_TYPE_BF16;
    config.activation_cast.fused_round = true;
    config.activation_cast.after_input_norm = true;
    config.activation_cast.after_qkv_projection = true;
    config.activation_cast.after_qk_norm = true;
    config.activation_cast.after_rope = true;
    config.activation_cast.after_static_cache_update = false;
    config.activation_cast.after_attention = true;
    config.activation_cast.after_attention_output = true;
    config.activation_cast.after_residual = true;
    config.activation_cast.after_ffn_norm = true;
    config.activation_cast.after_mlp_projection = true;
    config.activation_cast.after_mlp_silu = true;
    config.activation_cast.after_mlp_mul = true;
    config.activation_cast.after_output = true;
    config.runtime.attention.prefill_mode = DecoderAttentionMode::FlashGroupedViewKV;
    config.runtime.attention.static_mode = DecoderAttentionMode::FlashGroupedViewKV;
    config.runtime.static_cache.update_mode = DecoderStaticCacheUpdateMode::DirectSetRows;
    config.runtime.static_cache.set_rows_mode = DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    config.runtime.mlp.mode = DecoderMLPMode::PackedGateUp;

    result.graph = ggml_new_graph_custom(result.ggml, kGraphNodes, false);
    const DecoderLayerModule layer(config);
    DecoderLayerOutputs outputs;
    switch (kind) {
        case GraphKind::Tail:
            outputs = layer.build_with_static_cache_tail(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            break;
        case GraphKind::Block:
            outputs = layer.build_with_static_cache_block(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            break;
        case GraphKind::Eager:
            outputs = layer.build(ctx, input, positions, weights, std::nullopt, std::nullopt,
                attention_mask);
            break;
        case GraphKind::Batched:
            outputs = layer.build_with_static_cache_tail_batched(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            break;
    }
    ggml_build_forward_expand(result.graph, outputs.output.tensor);
    result.output = outputs.output.tensor;
    return result;
}

void dump_if_requested(const char * label, ggml_cgraph * graph) {
    if (std::getenv("DECODER_OFFSET_VIEW_TEST_DUMP") != nullptr) {
        std::cout << "=== " << label << " ===\n" << graph_dump(graph);
    }
}

void test_single_row_metal_graph(bool use_qk_norm) {
    const auto layer = build_layer_graph(core::BackendType::Metal, use_qk_norm, {1, 1, 64}, GraphKind::Tail);
    dump_if_requested(use_qk_norm ? "single_row_slow_metal" : "single_row_fast_metal", layer.graph);
    const auto nodes = graph_nodes(layer.graph);
    const int cont_count = count_op(layer.graph, GGML_OP_CONT);
    require(cont_count == 1, "single-row Metal graph must have only the Q-head transpose copy, got " +
        std::to_string(cont_count) + "\n" + graph_dump(layer.graph));

    // Packed QKV round must be before the slices: one round on the packed width.
    int packed_rounds = 0;
    for (const auto * node : nodes) {
        if (!is_round_bf16(node) || node->ne[0] != layer.q_out + 2 * layer.kv_out) {
            continue;
        }
        const auto * src = node->src[0];
        require(src != nullptr && ggml_are_same_shape(src, node) && src->view_offs == 0 &&
                ggml_is_contiguous(src), "packed QKV round must consume the contiguous projection output");
        ++packed_rounds;
    }
    require(packed_rounds == 1, "single-row Metal graph must contain one packed QKV round");
    for (const auto * node : nodes) {
        if (!is_round_bf16(node) || node->src[0] == nullptr || node->src[0]->op != GGML_OP_VIEW) {
            continue;
        }
        const auto * slice_src = node->src[0];
        require(slice_src->src[0] == nullptr ||
                slice_src->src[0]->ne[0] != layer.q_out + 2 * layer.kv_out ||
                (slice_src->ne[0] != layer.q_out && slice_src->ne[0] != layer.kv_out),
            "single-row Metal graph must not round decoupled Q/K/V slices");
    }

    // K slice is a contiguous rank-3 offset view, reshaped with preserved offset and strides.
    ggml_tensor * k_slice = nullptr;
    ggml_tensor * q_slice = nullptr;
    ggml_tensor * v_slice = nullptr;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_VIEW || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
            continue;
        }
        if (node->ne[0] == layer.q_out && node->view_offs == 0) {
            q_slice = const_cast<ggml_tensor *>(node);
        } else if (node->ne[0] == layer.kv_out && node->view_offs == layer.k_offset) {
            k_slice = const_cast<ggml_tensor *>(node);
        } else if (node->ne[0] == layer.kv_out && node->view_offs == layer.v_offset) {
            v_slice = const_cast<ggml_tensor *>(node);
        }
    }
    require(k_slice != nullptr && v_slice != nullptr && q_slice != nullptr,
        "expected decoupled Q/K/V slice views offsets 0/" + std::to_string(layer.k_offset) + "/" +
        std::to_string(layer.v_offset));
    require(ggml_is_contiguous(q_slice) && ggml_is_contiguous(k_slice) && ggml_is_contiguous(v_slice),
        "decoupled slice views must stay contiguous");

    auto find_head_view = [&](size_t offset, int64_t heads) -> ggml_tensor * {
        for (const auto * node : nodes) {
            if (node->op == GGML_OP_RESHAPE && node->view_offs == offset &&
                node->ne[0] == layer.head_dim && node->ne[1] == heads &&
                node->ne[2] == 1 && node->ne[3] == 1) {
                return const_cast<ggml_tensor *>(node);
            }
        }
        return nullptr;
    };
    auto * q_heads_view = find_head_view(0, 4);
    auto * k_heads_view = find_head_view(layer.k_offset, layer.kv_heads);
    auto * v_heads_view = find_head_view(layer.v_offset, layer.kv_heads);
    require(q_heads_view != nullptr && k_heads_view != nullptr && v_heads_view != nullptr,
        "head reshape views must preserve slice offsets");
    for (const auto * view : {q_heads_view, k_heads_view, v_heads_view}) {
        const size_t row_stride = static_cast<size_t>(layer.q_out) * sizeof(float);
        require(view->nb[0] == sizeof(float) &&
                view->nb[1] == static_cast<size_t>(layer.head_dim) * sizeof(float) &&
                view->nb[2] == (view == q_heads_view ? row_stride :
                                static_cast<size_t>(layer.kv_out) * sizeof(float)) &&
                view->nb[3] == view->nb[2],
            "head-reshaped offset view must preserve contiguous head strides");
    }
    for (const auto * node : nodes) {
        if (node->op == GGML_OP_CONT) {
            require(node->src[0] != k_heads_view && node->src[0] != v_heads_view &&
                    node->src[0] != k_slice && node->src[0] != v_slice,
                "single-row Metal graph must not materialize K/V offset views");
        }
    }

    // Norm and RoPE entry layouts.
    int qk_norm_nodes = 0;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_RMS_NORM) {
            continue;
        }
        if (node->src[0] == q_heads_view) {
            ++qk_norm_nodes;
            require(q_heads_view->view_offs == 0, "Q norm must enter with zero offset");
        } else if (node->src[0] == k_heads_view) {
            ++qk_norm_nodes;
            require(k_heads_view->view_offs == layer.k_offset, "K norm must enter on the offset view");
        }
    }
    require(qk_norm_nodes == (use_qk_norm ? 2 : 0),
        "unexpected Q/K RMSNorm node count " + std::to_string(qk_norm_nodes));

    int rope_nodes = 0;
    int rope_q_entries = 0;
    int rope_k_entries = 0;
    int rope_offset_entries = 0;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_ROPE) {
            continue;
        }
        ++rope_nodes;
        const auto * src = node->src[0];
        require(src != nullptr && src->ne[0] == layer.head_dim &&
                (src->ne[1] == 4 || src->ne[1] == layer.kv_heads) &&
                src->ne[2] == 1 && src->ne[3] == 1 &&
                src->nb[0] == sizeof(float) &&
                src->nb[1] == static_cast<size_t>(layer.head_dim) * sizeof(float) &&
                src->nb[2] == static_cast<size_t>(src->ne[1] * layer.head_dim) * sizeof(float),
            "RoPE entry strides mismatch");
        if (src->ne[1] == 4) {
            ++rope_q_entries;
        } else {
            ++rope_k_entries;
        }
        if (src->view_offs == layer.k_offset) {
            ++rope_offset_entries;
        }
    }
    require(rope_nodes == 2 && rope_q_entries == 1 && rope_k_entries == 1,
        "expected one Q and one K RoPE node");
    if (!use_qk_norm) {
        require(rope_offset_entries == 1, "fast RoPE must consume the offset K head view directly");
    } else {
        require(rope_offset_entries == 0, "slow RoPE entry follows fresh norm outputs");
    }

    // Value set-rows consumes the offset row directly.
    int set_rows_count = 0;
    int offset_row_count = 0;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_SET_ROWS) {
            continue;
        }
        ++set_rows_count;
        const auto * row = node->src[0];
        require(row != nullptr && row->op == GGML_OP_VIEW && row->ne[0] == layer.kv_out &&
                row->ne[1] == 1, "set-rows must consume a flattened KV row view");
        if (row->view_offs == layer.v_offset) {
            ++offset_row_count;
            require(row->src[0] == v_heads_view, "value row must come from the V head view");
            require(row->nb[0] == sizeof(float) &&
                    row->nb[1] == static_cast<size_t>(layer.kv_out) * sizeof(float),
                "flattened value row strides mismatch");
            require(node->src[2] == layer.value_cache,
                "value set-rows must write the value cache");
        }
    }
    require(set_rows_count == 2, "both KV caches must use set-rows");
    require(offset_row_count == 1, "one set-rows row must retain the V slice offset");

    ggml_free(layer.ggml);
}

void require_slice_rounds_kept(const LayerGraph & layer, const std::string & label) {
    int packed_rounds = 0;
    int slice_rounds = 0;
    for (int i = 0; i < ggml_graph_n_nodes(layer.graph); ++i) {
        const auto * node = ggml_graph_node(layer.graph, i);
        if (!is_round_bf16(node)) {
            continue;
        }
        if (node->ne[0] == layer.q_out + 2 * layer.kv_out) {
            ++packed_rounds;
        }
        if (node->src[0] != nullptr && node->src[0]->op == GGML_OP_VIEW &&
            node->src[0]->src[0] != nullptr &&
            node->src[0]->src[0]->ne[0] == layer.q_out + 2 * layer.kv_out) {
            ++slice_rounds;
        }
    }
    require(packed_rounds == 0, label + " must keep the per-slice QKV cast placement");
    require(slice_rounds == 3, label + " must round Q/K/V slices separately, got " +
        std::to_string(slice_rounds));
}

void test_non_metal_and_multi_row_paths_unchanged() {
    const auto cpu = build_layer_graph(core::BackendType::Cpu, true, {1, 1, 64}, GraphKind::Tail);
    dump_if_requested("single_row_cpu", cpu.graph);
    require(count_op(cpu.graph, GGML_OP_CONT) == 1,
        "non-Metal single-row graph keeps only the Q-head transpose copy");
    require_slice_rounds_kept(cpu, "non-Metal single-row");
    ggml_free(cpu.ggml);

    const auto prefill = build_layer_graph(core::BackendType::Metal, true, {1, 3, 64}, GraphKind::Eager);
    dump_if_requested("prefill_metal", prefill.graph);
    require_slice_rounds_kept(prefill, "prefill multi-row");
    ggml_free(prefill.ggml);

    const auto block = build_layer_graph(core::BackendType::Metal, true, {1, 2, 64}, GraphKind::Block);
    dump_if_requested("block_metal", block.graph);
    require_slice_rounds_kept(block, "paired block");
    ggml_free(block.ggml);

    const auto batched = build_layer_graph(core::BackendType::Metal, true, {2, 1, 64}, GraphKind::Batched);
    dump_if_requested("batched_metal", batched.graph);
    require_slice_rounds_kept(batched, "batched");
    ggml_free(batched.ggml);
}

}  // namespace

int main() {
    try {
        test_layout_predicate_and_ensure();
        test_single_row_metal_graph(false);
        test_single_row_metal_graph(true);
        test_non_metal_and_multi_row_paths_unchanged();
        std::cout << "decoder_offset_views_test: ok\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "decoder_offset_views_test: failed: " << ex.what() << "\n";
        return 1;
    }
}
