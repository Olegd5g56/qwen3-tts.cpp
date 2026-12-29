#include "tts_transformer.h"
#include "env_config.h"
#include "gguf_loader.h"
#include "ggml-cpu.h"
#include "log.h"
#include "op_profiler.h"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <random>
#include <unordered_set>
#include <cstdlib>
#include <cctype>
#include <chrono>
#include <sys/stat.h>

namespace qwen3_tts {

// On CUDA and HIP a matmul whose weights use the DS4 or D2S6 layout packs the
// activations as block_q8_1, which carries the block's sum in F16
// (ggml-common.h:263) so the kernel can correct for those types' dequant
// offset. Q8_0 and friends use the D4 layout, which has no sum field, which is
// why they are immune.
//
// A block covers 32 values, so the sum can reach 32x the largest of them. This
// model's SwiGLU reaches ~185k, the sum runs past F16's 65504, and the field
// becomes inf on the first frame. See docs/known-issues.md #21.
//
// The list below is mmq_get_q8_1_ds_layout() in ggml-cuda/mmq.cuh: every type
// it maps to DS4 or D2S6 belongs here. Adding a weight type without checking
// that table gets you inf on frame 0 and nothing else to go on.
static bool needs_q8_1_activation_sum(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:   // DS4
        case GGML_TYPE_Q4_1:   // DS4
        case GGML_TYPE_Q5_1:   // DS4
        case GGML_TYPE_Q4_K:   // DS4
        case GGML_TYPE_Q5_K:   // DS4
        case GGML_TYPE_IQ1_S:  // DS4
        case GGML_TYPE_Q2_K:   // D2S6
            return true;
        default:
            return false;
    }
}

// Divides the activation going into such a matmul and multiplies the result
// back. The matmul is linear so the answer is unchanged, and Q8_1 quantisation
// is per-block, so the integer quants come out bit-identical - only the block's
// d and s shrink by the same factor, which is exactly what has to happen.
//
// 128 is a power of two (so the scaling itself is exact) and clears the worst
// case: 32 x 185587 / 128 = 46.4k against a 65504 ceiling.
static const float QWEN3_TTS_Q8_1_ACT_SCALE = 128.0f;


TTSTransformer::TTSTransformer() = default;

TTSTransformer::~TTSTransformer() {
    unload_model();
}

void TTSTransformer::unload_model() {
    // Before the backend goes: the cached graphs hold buffers on it.
    release_cached_graphs();
    code_pred_step_graphs_.clear();
    graph_reuse_ = false;

    free_tts_kv_cache(state_.cache);
    free_tts_kv_cache(state_.code_pred_cache);
    free_transformer_model(model_);

    coreml_code_predictor_.unload();
    use_coreml_code_predictor_ = false;
    coreml_code_predictor_path_.clear();
    skip_ggml_code_pred_layers_ = false;

    if (state_.sched) {
        ggml_backend_sched_free(state_.sched);
        state_.sched = nullptr;
    }
    if (state_.backend) {
        release_preferred_backend(state_.backend);
        state_.backend = nullptr;
    }
    if (state_.backend_cpu) {
        ggml_backend_free(state_.backend_cpu);
        state_.backend_cpu = nullptr;
    }

    state_.compute_meta.clear();
    last_hidden_.clear();
    embd_row_fp16_scratch_.clear();

    // Both caches hold bytes shaped by this model's hidden size and KV
    // geometry. A different model must not inherit them.
    voice_prefix_cache_.clear();
    voice_prefix_cache_.shrink_to_fit();
    prefix_kv_cache_.clear();
    prefix_kv_cache_.shrink_to_fit();
}

bool TTSTransformer::load_model(const std::string & model_path) {
    unload_model();

    skip_ggml_code_pred_layers_ = false;
#if defined(__APPLE__)
    const bool coreml_disabled = qwen3_tts::env().coreml_disabled;

    if (!coreml_disabled) {
        std::string coreml_path;
        if (!qwen3_tts::env().coreml_model.empty()) {
            coreml_path = qwen3_tts::env().coreml_model;
        } else {
            size_t slash = model_path.find_last_of("/\\");
            const std::string model_dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
            coreml_path = model_dir + "/coreml/code_predictor.mlpackage";
        }

        struct stat st = {};
        if (stat(coreml_path.c_str(), &st) == 0) {
            // Skip GGML code-predictor weights when CoreML package is present.
            skip_ggml_code_pred_layers_ = true;
        } else if (use_coreml_env && use_coreml_env[0] != '\0') {
            // Explicit opt-in should remain strict to surface configuration errors.
            skip_ggml_code_pred_layers_ = true;
        }
    }
#endif

    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };
    
    struct gguf_context * ctx = gguf_init_from_file(model_path.c_str(), params);
    if (!ctx) {
        error_msg_ = "Failed to open GGUF file: " + model_path;
        return false;
    }
    
    if (!parse_config(ctx)) {
        gguf_free(ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    
    if (!create_tensors(ctx)) {
        gguf_free(ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    
    if (!load_tensor_data(model_path, ctx)) {
        free_transformer_model(model_);
        gguf_free(ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    
    gguf_free(ctx);
    if (meta_ctx) ggml_free(meta_ctx);
    
    state_.backend = init_preferred_backend("TTSTransformer", &error_msg_);
    if (!state_.backend) {
        return false;
    }
    ggml_backend_dev_t device = ggml_backend_get_device(state_.backend);
    const char * device_name = device ? ggml_backend_dev_name(device) : "Unknown";
    log_debug("TTSTransformer backend: %s", device_name);

    if (device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        state_.backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!state_.backend_cpu) {
            error_msg_ = "Failed to initialize CPU fallback backend for TTSTransformer";
            return false;
        }
    }

    apply_n_threads_to_backend(state_.backend,     state_.n_threads);
    apply_n_threads_to_backend(state_.backend_cpu, state_.n_threads);

    std::vector<ggml_backend_t> backends;
    backends.push_back(state_.backend);
    if (state_.backend_cpu) {
        backends.push_back(state_.backend_cpu);
    }
    state_.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), QWEN3_TTS_MAX_NODES, false, true);
    if (!state_.sched) {
        error_msg_ = "Failed to create backend scheduler";
        return false;
    }
    op_profiler_attach(state_.sched, "generate");

    state_.compute_meta.resize(ggml_tensor_overhead() * QWEN3_TTS_MAX_NODES + ggml_graph_overhead());

    // The per-op profiler and the numeric probe both hook the scheduler's eval
    // callback, and a cached graph never reaches the scheduler. Diagnostics
    // win: they are why anyone turns them on.
    const auto & cfg_env = qwen3_tts::env();
    graph_reuse_ = cfg_env.graph_reuse && !cfg_env.profile_ops && !cfg_env.probe_num;
    // A second load into the same object must not inherit graphs built against
    // the first model's tensors.
    release_cached_graphs();
    code_pred_step_graphs_.assign(16, tts_cached_graph{});

    if (!try_init_coreml_code_predictor(model_path)) {
        return false;
    }

    return true;
}

void TTSTransformer::set_n_threads(int32_t n_threads) {
    state_.n_threads = n_threads;
    apply_n_threads_to_backend(state_.backend,     state_.n_threads);
    apply_n_threads_to_backend(state_.backend_cpu, state_.n_threads);
}

bool TTSTransformer::try_init_coreml_code_predictor(const std::string & model_path) {
    (void)model_path;
    use_coreml_code_predictor_ = false;
    coreml_code_predictor_path_.clear();

    const bool coreml_disabled = qwen3_tts::env().coreml_disabled;

    if (coreml_disabled) {
        return true;
    }

#if !defined(__APPLE__)
    if (qwen3_tts::env().coreml_requested) {
        log_warn("CoreML code predictor requested but this build is not on Apple platform");
    }
    return true;
#else
    std::string coreml_path;
    if (!qwen3_tts::env().coreml_model.empty()) {
        coreml_path = qwen3_tts::env().coreml_model;
    } else {
        size_t slash = model_path.find_last_of("/\\");
        const std::string model_dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
        coreml_path = model_dir + "/coreml/code_predictor.mlpackage";
    }

    if (!coreml_code_predictor_.load(coreml_path, model_.config.n_codebooks - 1)) {
        if (skip_ggml_code_pred_layers_) {
            error_msg_ = "CoreML code predictor load failed in strict mode: " + coreml_code_predictor_.get_error();
            return false;
        } else {
            log_warn("CoreML code predictor load failed: %s",
                     coreml_code_predictor_.get_error().c_str());
            log_warn("falling back to GGML code predictor");
            return true;
        }
    }

    use_coreml_code_predictor_ = true;
    coreml_code_predictor_path_ = coreml_path;
    log_debug("CoreML code predictor enabled: %s", coreml_code_predictor_path_.c_str());
    return true;
#endif
}

bool TTSTransformer::parse_config(struct gguf_context * ctx) {
    auto get_u32_any = [&](std::initializer_list<const char *> keys, int32_t default_val) -> int32_t {
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx >= 0) {
                return (int32_t)gguf_get_val_u32(ctx, idx);
            }
        }
        return default_val;
    };
    
    auto get_f32_any = [&](std::initializer_list<const char *> keys, float default_val) -> float {
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx >= 0) {
                return gguf_get_val_f32(ctx, idx);
            }
        }
        return default_val;
    };
    
    auto & cfg = model_.config;
    cfg.text_vocab_size = get_u32_any({
        "qwen3-tts.text.vocab_size",
        "qwen3-tts.text_vocab_size",
    }, 151936);
    cfg.text_embd_dim = get_u32_any({
        "qwen3-tts.text.embedding_dim",
        "qwen3-tts.text_hidden_size",
    }, 2048);
    cfg.hidden_size = get_u32_any({
        "qwen3-tts.talker.embedding_length",
        "qwen3-tts.embedding_length",
    }, 1024);
    cfg.n_layers = get_u32_any({
        "qwen3-tts.talker.block_count",
        "qwen3-tts.block_count",
    }, 28);
    cfg.n_attention_heads = get_u32_any({
        "qwen3-tts.talker.attention.head_count",
        "qwen3-tts.attention.head_count",
    }, 16);
    cfg.n_key_value_heads = get_u32_any({
        "qwen3-tts.talker.attention.head_count_kv",
        "qwen3-tts.attention.head_count_kv",
    }, 8);
    cfg.intermediate_size = get_u32_any({
        "qwen3-tts.talker.feed_forward_length",
        "qwen3-tts.feed_forward_length",
    }, 3072);
    cfg.head_dim = get_u32_any({
        "qwen3-tts.talker.attention.key_length",
        "qwen3-tts.attention.key_length",
    }, 128);
    cfg.rms_norm_eps = get_f32_any({
        "qwen3-tts.talker.attention.layer_norm_rms_epsilon",
        "qwen3-tts.attention.layer_norm_rms_epsilon",
    }, 1e-6f);
    cfg.rope_theta = get_f32_any({
        "qwen3-tts.talker.rope.freq_base",
        "qwen3-tts.rope.freq_base",
    }, 1000000.0f);

    cfg.codec_vocab_size = get_u32_any({
        "qwen3-tts.talker.codec_vocab_size",
        "qwen3-tts.vocab_size",
    }, 3072);
    cfg.n_codebooks = get_u32_any({
        "qwen3-tts.talker.num_codebooks",
        "qwen3-tts.num_code_groups",
    }, 16);

    cfg.code_pred_layers = get_u32_any({
        "qwen3-tts.code_pred.layer_count",
        "qwen3-tts.code_predictor.layer_count",
    }, 5);
    cfg.code_pred_vocab_size = get_u32_any({
        "qwen3-tts.code_pred.vocab_size",
        "qwen3-tts.code_predictor.vocab_size",
    }, 2048);
    cfg.code_pred_hidden_size = get_u32_any({
        "qwen3-tts.code_pred.embedding_length",
        "qwen3-tts.code_predictor.embedding_length",
    }, 0);  // 0 = same as hidden_size
    cfg.code_pred_intermediate_size = get_u32_any({
        "qwen3-tts.code_pred.feed_forward_length",
        "qwen3-tts.code_predictor.feed_forward_length",
    }, 0);  // 0 = same as intermediate_size

    cfg.codec_pad_id = get_u32_any({
        "qwen3-tts.codec.pad_id",
    }, 2148);
    cfg.codec_bos_id = get_u32_any({
        "qwen3-tts.codec.bos_id",
    }, 2149);
    cfg.codec_eos_id = get_u32_any({
        "qwen3-tts.codec.eos_id",
        "qwen3-tts.codec.eos_token_id",
    }, 2150);

    cfg.tts_bos_token_id = get_u32_any({
        "qwen3-tts.tts_bos_token_id",
        "qwen3-tts.tts.bos_token_id",
        "qwen3-tts.tts.bos_id",
    }, 151672);
    cfg.tts_eos_token_id = get_u32_any({
        "qwen3-tts.tts_eos_token_id",
        "qwen3-tts.tts.eos_token_id",
        "qwen3-tts.tts.eos_id",
    }, 151673);
    cfg.tts_pad_token_id = get_u32_any({
        "qwen3-tts.tts_pad_token_id",
        "qwen3-tts.tts.pad_token_id",
        "qwen3-tts.tts.pad_id",
    }, 151671);

    cfg.codec_think_id = get_u32_any({
        "qwen3-tts.codec.think_id",
        "qwen3-tts.codec_think_id",
    }, 2154);
    cfg.codec_nothink_id = get_u32_any({
        "qwen3-tts.codec.nothink_id",
        "qwen3-tts.codec_nothink_id",
    }, 2155);
    cfg.codec_think_bos_id = get_u32_any({
        "qwen3-tts.codec.think_bos_id",
        "qwen3-tts.codec_think_bos_id",
    }, 2156);
    cfg.codec_think_eos_id = get_u32_any({
        "qwen3-tts.codec.think_eos_id",
        "qwen3-tts.codec_think_eos_id",
    }, 2157);

    cfg.english_language_id = get_u32_any({
        "qwen3-tts.language.english_id",
        "qwen3-tts.codec.language.english_id",
        "qwen3-tts.language_id",
    }, 2050);

    // model variant metadata
    auto get_str = [&](const char * key, const char * default_val) -> std::string {
        int64_t idx = gguf_find_key(ctx, key);
        if (idx >= 0) return gguf_get_val_str(ctx, idx);
        return default_val;
    };
    cfg.model_type = get_str("qwen3-tts.model_type", "base");
    cfg.model_size = get_str("qwen3-tts.model_size", "");

    // speaker encoder presence
    cfg.has_speaker_encoder = (gguf_find_key(ctx, "qwen3-tts.speaker_encoder.embedding_length") >= 0);

    // speaker presets (custom_voice models)
    auto read_str_array = [&](const char * key, std::vector<std::string> & out) {
        int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) return;
        int n = (int)gguf_get_arr_n(ctx, idx);
        out.resize(n);
        for (int i = 0; i < n; i++) {
            out[i] = gguf_get_arr_str(ctx, idx, i);
        }
    };
    auto read_u32_array = [&](const char * key, std::vector<int32_t> & out) {
        int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) return;
        int n = (int)gguf_get_arr_n(ctx, idx);
        out.resize(n);
        for (int i = 0; i < n; i++) {
            out[i] = (int32_t)((const uint32_t *)gguf_get_arr_data(ctx, idx))[i];
        }
    };

    read_str_array("qwen3-tts.speaker.names", cfg.speaker_names);
    read_u32_array("qwen3-tts.speaker.ids", cfg.speaker_ids);
    read_str_array("qwen3-tts.speaker.dialects", cfg.speaker_dialects);
    read_str_array("qwen3-tts.language.names", cfg.language_names);
    read_u32_array("qwen3-tts.language.ids", cfg.language_ids);

    return true;
}

bool TTSTransformer::create_tensors(struct gguf_context * ctx) {
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    auto & cfg = model_.config;

    // Resolve code_pred sizes: 0 means same as talker
    if (cfg.code_pred_hidden_size == 0) {
        cfg.code_pred_hidden_size = cfg.hidden_size;
    }
    if (cfg.code_pred_intermediate_size == 0) {
        cfg.code_pred_intermediate_size = cfg.intermediate_size;
    }
    const int32_t cp_hidden = cfg.code_pred_hidden_size;
    const int32_t cp_intermediate = cfg.code_pred_intermediate_size;
    
    model_.layers.resize(cfg.n_layers);
    model_.code_pred_layers.resize(cfg.code_pred_layers);
    model_.code_pred_embd.resize(cfg.n_codebooks - 1);
    model_.code_pred_head.resize(cfg.n_codebooks - 1);

    // ---- weight fusion, planned before anything is created ---------------
    //
    // Q, K and V become one weight and gate and up another, so a one-token
    // step runs one matmul where it ran three (and two). Doing it here rather
    // than by copying after the load is what makes it free: the three are
    // created as *views* into the fused tensor and the loader writes each into
    // its own slice, so nothing is duplicated and nothing extra is allocated.
    //
    // A group is skipped whenever its members disagree on type, which is what
    // a mixed --tensor-type model produces.
    struct fuse_part { std::string name; int64_t rows; };
    struct fuse_group {
        std::vector<fuse_part> parts;
        int64_t                ne0  = 0;
        int64_t                rows = 0;
        enum ggml_type         type = GGML_TYPE_COUNT;
        struct ggml_tensor **  dst  = nullptr;
    };
    std::vector<fuse_group> fuse_plan;

    auto plan_group = [&](const std::string & prefix, int64_t ne0,
                          std::vector<fuse_part> parts, struct ggml_tensor ** dst) {
        fuse_group g;
        g.ne0 = ne0;
        g.dst = dst;
        for (auto & part : parts) {
            part.name = prefix + part.name;
            const int64_t idx = gguf_find_tensor(ctx, part.name.c_str());
            if (idx < 0) {
                return;
            }
            const enum ggml_type t = gguf_get_tensor_type(ctx, idx);
            if (g.type == GGML_TYPE_COUNT) {
                g.type = t;
            } else if (g.type != t) {
                return;
            }
            g.rows += part.rows;
            g.parts.push_back(part);
        }
        fuse_plan.push_back(std::move(g));
    };

    const int fuse = qwen3_tts::env().fuse_weights;
    // The talker's pair is decided by the backend when nobody said. It is
    // worth -4% of generation on Vulkan and -1% on ROCm, and *costs* 1.2% on
    // CUDA, where one 4096-row matmul lands on a different kernel than three
    // smaller ones. The code predictor's pair is a win on all three, so it is
    // fused whenever fusion is on at all.
    bool fuse_talker = fuse != 0;
    if (fuse < 0) {
        ggml_backend_t probe = init_preferred_backend("TTSTransformer", nullptr);
        if (probe) {
            ggml_backend_dev_t dev = ggml_backend_get_device(probe);
            const char * dev_name = dev ? ggml_backend_dev_name(dev) : "";
            fuse_talker = strncmp(dev_name, "CUDA", 4) != 0;
            release_preferred_backend(probe);
        }
    }

    if (fuse != 0) {
        const int64_t q_rows = (int64_t) cfg.n_attention_heads * cfg.head_dim;
        const int64_t kv_rows = (int64_t) cfg.n_key_value_heads * cfg.head_dim;
        for (int il = 0; fuse_talker && il < cfg.n_layers; ++il) {
            const std::string prefix = "talker.blk." + std::to_string(il) + ".";
            plan_group(prefix, cfg.hidden_size,
                       {{"attn_q.weight", q_rows}, {"attn_k.weight", kv_rows}, {"attn_v.weight", kv_rows}},
                       &model_.layers[il].attn_qkv);
            plan_group(prefix, cfg.hidden_size,
                       {{"ffn_gate.weight", cfg.intermediate_size}, {"ffn_up.weight", cfg.intermediate_size}},
                       &model_.layers[il].ffn_gate_up);
        }
        if (!skip_ggml_code_pred_layers_) {
            for (int il = 0; il < cfg.code_pred_layers; ++il) {
                const std::string prefix = "code_pred.blk." + std::to_string(il) + ".";
                plan_group(prefix, cp_hidden,
                           {{"attn_q.weight", q_rows}, {"attn_k.weight", kv_rows}, {"attn_v.weight", kv_rows}},
                           &model_.code_pred_layers[il].attn_qkv);
                plan_group(prefix, cp_hidden,
                           {{"ffn_gate.weight", cp_intermediate}, {"ffn_up.weight", cp_intermediate}},
                           &model_.code_pred_layers[il].ffn_gate_up);
            }
        }
    }

    const size_t ctx_size = (n_tensors + fuse_plan.size()) * ggml_tensor_overhead();
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    
    model_.ctx = ggml_init(params);
    if (!model_.ctx) {
        error_msg_ = "Failed to create GGML context";
        return false;
    }

    // The fused tensors have to exist before the views into them, and be
    // allocated before them too - ggml_backend_alloc_ctx_tensors walks the
    // context in creation order.
    std::map<std::string, std::pair<struct ggml_tensor *, size_t>> fused_slots;
    for (auto & g : fuse_plan) {
        struct ggml_tensor * fused = ggml_new_tensor_2d(model_.ctx, g.type, g.ne0, g.rows);
        if (!fused) {
            error_msg_ = "Failed to create fused tensor for " + g.parts[0].name;
            return false;
        }
        ggml_format_name(fused, "%s.fused", g.parts[0].name.c_str());
        *g.dst = fused;

        size_t offset = 0;
        for (const auto & part : g.parts) {
            fused_slots[part.name] = {fused, offset};
            offset += (size_t) part.rows * fused->nb[1];
        }
    }
    if (!fuse_plan.empty()) {
        log_debug("fused %zu weight groups: Q/K/V into one matmul, gate/up into another",
                  fuse_plan.size());
    }
    
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        enum ggml_type type = gguf_get_tensor_type(ctx, i);
        
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        int n_dims = 0;
        
        if (strstr(name, "spk_enc.") || strstr(name, "tok_")) {
            continue;
        }
        
        if (strstr(name, "talker.text_embd.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.text_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc1.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.text_embd_dim;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc1.bias")) {
            ne[0] = cfg.text_embd_dim;
            n_dims = 1;
        } else if (strstr(name, "talker.text_proj.fc2.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.hidden_size;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc2.bias")) {
            ne[0] = cfg.hidden_size;
            n_dims = 1;
        } else if (strstr(name, "talker.codec_embd.weight")) {
            ne[0] = cfg.hidden_size;
            ne[1] = cfg.codec_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.codec_head.weight")) {
            ne[0] = cfg.hidden_size;
            ne[1] = cfg.codec_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.output_norm.weight")) {
            ne[0] = cfg.hidden_size;
            n_dims = 1;
        } else if (strstr(name, "talker.blk.")) {
            int layer_idx = -1;
            if (sscanf(name, "talker.blk.%d.", &layer_idx) == 1 && 
                layer_idx >= 0 && layer_idx < cfg.n_layers) {
                
                if (strstr(name, "attn_norm.weight")) {
                    ne[0] = cfg.hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "attn_q_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_k_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_q.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_attention_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_k.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_v.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_output.weight")) {
                    ne[0] = cfg.n_attention_heads * cfg.head_dim;
                    ne[1] = cfg.hidden_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_norm.weight")) {
                    ne[0] = cfg.hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "ffn_gate.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_up.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_down.weight")) {
                    ne[0] = cfg.intermediate_size;
                    ne[1] = cfg.hidden_size;
                    n_dims = 2;
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.blk.")) {
            if (skip_ggml_code_pred_layers_) {
                continue;
            }
            int layer_idx = -1;
            if (sscanf(name, "code_pred.blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < cfg.code_pred_layers) {

                if (strstr(name, "attn_norm.weight")) {
                    ne[0] = cp_hidden;
                    n_dims = 1;
                } else if (strstr(name, "attn_q_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_k_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_q.weight")) {
                    ne[0] = cp_hidden;
                    ne[1] = cfg.n_attention_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_k.weight")) {
                    ne[0] = cp_hidden;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_v.weight")) {
                    ne[0] = cp_hidden;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_output.weight")) {
                    ne[0] = cfg.n_attention_heads * cfg.head_dim;
                    ne[1] = cp_hidden;
                    n_dims = 2;
                } else if (strstr(name, "ffn_norm.weight")) {
                    ne[0] = cp_hidden;
                    n_dims = 1;
                } else if (strstr(name, "ffn_gate.weight")) {
                    ne[0] = cp_hidden;
                    ne[1] = cp_intermediate;
                    n_dims = 2;
                } else if (strstr(name, "ffn_up.weight")) {
                    ne[0] = cp_hidden;
                    ne[1] = cp_intermediate;
                    n_dims = 2;
                } else if (strstr(name, "ffn_down.weight")) {
                    ne[0] = cp_intermediate;
                    ne[1] = cp_hidden;
                    n_dims = 2;
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.codec_embd.")) {
            int cb_idx = -1;
            if (sscanf(name, "code_pred.codec_embd.%d.weight", &cb_idx) == 1 &&
                cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                // codec_embd maps from vocab to the input space (talker hidden_size)
                ne[0] = cfg.hidden_size;
                ne[1] = cfg.code_pred_vocab_size;
                n_dims = 2;
            } else {
                continue;
            }
         } else if (strstr(name, "code_pred.lm_head.")) {
             if (skip_ggml_code_pred_layers_) {
                 continue;
             }
             int cb_idx = -1;
             if (sscanf(name, "code_pred.lm_head.%d.weight", &cb_idx) == 1 &&
                 cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                 ne[0] = cp_hidden;
                 ne[1] = cfg.code_pred_vocab_size;
                 n_dims = 2;
             } else {
                 continue;
             }
         } else if (strstr(name, "code_pred.output_norm.weight")) {
             if (skip_ggml_code_pred_layers_) {
                 continue;
             }
             ne[0] = cp_hidden;
             n_dims = 1;
         } else if (strstr(name, "code_pred.mtp_proj.weight")) {
             // Projects from talker hidden_size to code_pred hidden_size
             ne[0] = cfg.hidden_size;  // input: talker hidden
             ne[1] = cp_hidden;        // output: code_pred hidden
             n_dims = 2;
         } else if (strstr(name, "code_pred.mtp_proj.bias")) {
             ne[0] = cp_hidden;
             n_dims = 1;
         } else {
             continue;
         }
        
        // A member of a fused group is a window onto it, not a tensor of its
        // own. The loader still writes it by name, into its own rows.
        struct ggml_tensor * tensor = nullptr;
        auto slot = fused_slots.find(name);
        if (slot != fused_slots.end() && n_dims == 2 && ne[0] == slot->second.first->ne[0]) {
            tensor = ggml_view_2d(model_.ctx, slot->second.first, ne[0], ne[1],
                                  slot->second.first->nb[1], slot->second.second);
        } else {
            tensor = ggml_new_tensor(model_.ctx, type, n_dims, ne);
        }
        if (!tensor) {
            error_msg_ = "Failed to create tensor: " + std::string(name);
            return false;
        }
        ggml_set_name(tensor, name);
        model_.tensors[name] = tensor;
        
        if (strstr(name, "talker.text_embd.weight")) {
            model_.text_embd = tensor;
        } else if (strstr(name, "talker.text_proj.fc1.weight")) {
            model_.text_proj_fc1 = tensor;
        } else if (strstr(name, "talker.text_proj.fc1.bias")) {
            model_.text_proj_fc1_bias = tensor;
        } else if (strstr(name, "talker.text_proj.fc2.weight")) {
            model_.text_proj_fc2 = tensor;
        } else if (strstr(name, "talker.text_proj.fc2.bias")) {
            model_.text_proj_fc2_bias = tensor;
        } else if (strstr(name, "talker.codec_embd.weight")) {
            model_.codec_embd = tensor;
        } else if (strstr(name, "talker.codec_head.weight")) {
            model_.codec_head = tensor;
        } else if (strstr(name, "talker.output_norm.weight")) {
            model_.output_norm = tensor;
        } else if (strstr(name, "talker.blk.")) {
            int layer_idx = -1;
            sscanf(name, "talker.blk.%d.", &layer_idx);
            if (layer_idx >= 0 && layer_idx < cfg.n_layers) {
                auto & layer = model_.layers[layer_idx];
                if (strstr(name, "attn_norm.weight")) layer.attn_norm = tensor;
                else if (strstr(name, "attn_q_norm.weight")) layer.attn_q_norm = tensor;
                else if (strstr(name, "attn_k_norm.weight")) layer.attn_k_norm = tensor;
                else if (strstr(name, "attn_q.weight")) layer.attn_q = tensor;
                else if (strstr(name, "attn_k.weight")) layer.attn_k = tensor;
                else if (strstr(name, "attn_v.weight")) layer.attn_v = tensor;
                else if (strstr(name, "attn_output.weight")) layer.attn_output = tensor;
                else if (strstr(name, "ffn_norm.weight")) layer.ffn_norm = tensor;
                else if (strstr(name, "ffn_gate.weight")) layer.ffn_gate = tensor;
                else if (strstr(name, "ffn_up.weight")) layer.ffn_up = tensor;
                else if (strstr(name, "ffn_down.weight")) layer.ffn_down = tensor;
            }
        } else if (strstr(name, "code_pred.blk.")) {
            int layer_idx = -1;
            sscanf(name, "code_pred.blk.%d.", &layer_idx);
            if (layer_idx >= 0 && layer_idx < cfg.code_pred_layers) {
                auto & layer = model_.code_pred_layers[layer_idx];
                if (strstr(name, "attn_norm.weight")) layer.attn_norm = tensor;
                else if (strstr(name, "attn_q_norm.weight")) layer.attn_q_norm = tensor;
                else if (strstr(name, "attn_k_norm.weight")) layer.attn_k_norm = tensor;
                else if (strstr(name, "attn_q.weight")) layer.attn_q = tensor;
                else if (strstr(name, "attn_k.weight")) layer.attn_k = tensor;
                else if (strstr(name, "attn_v.weight")) layer.attn_v = tensor;
                else if (strstr(name, "attn_output.weight")) layer.attn_output = tensor;
                else if (strstr(name, "ffn_norm.weight")) layer.ffn_norm = tensor;
                else if (strstr(name, "ffn_gate.weight")) layer.ffn_gate = tensor;
                else if (strstr(name, "ffn_up.weight")) layer.ffn_up = tensor;
                else if (strstr(name, "ffn_down.weight")) layer.ffn_down = tensor;
            }
        } else if (strstr(name, "code_pred.codec_embd.")) {
            int cb_idx = -1;
            sscanf(name, "code_pred.codec_embd.%d.weight", &cb_idx);
            if (cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                model_.code_pred_embd[cb_idx] = tensor;
            }
         } else if (strstr(name, "code_pred.lm_head.")) {
             int cb_idx = -1;
             sscanf(name, "code_pred.lm_head.%d.weight", &cb_idx);
             if (cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                 model_.code_pred_head[cb_idx] = tensor;
             }
         } else if (strstr(name, "code_pred.output_norm.weight")) {
             model_.code_pred_output_norm = tensor;
         } else if (strstr(name, "code_pred.mtp_proj.weight")) {
             model_.mtp_proj_weight = tensor;
         } else if (strstr(name, "code_pred.mtp_proj.bias")) {
             model_.mtp_proj_bias = tensor;
         }
     }

     // This model does not fit in F16 and never has: the code predictor's SwiGLU
     // reaches ~185k, and F16 weights drag the activations through F16 too, so
     // the FFN below it returns inf on the first frame of every generation.
     // Warn rather than refuse - the check reads the weight type, which says
     // nothing about a future checkpoint's activations. The non-finite logit
     // guard in the decode loop is what actually stops a broken run.
     // See docs/known-issues.md #16.
     {
         int n_f16 = 0;
         for (const auto & kv : model_.tensors) {
             if (kv.second && kv.second->type == GGML_TYPE_F16 &&
                 (strncmp(kv.first.c_str(), "talker.", 7) == 0 ||
                  strncmp(kv.first.c_str(), "code_pred.", 10) == 0)) {
                 n_f16++;
             }
         }
         if (n_f16 > 0) {
             log_warn("%d talker/code_pred tensors are F16. This model overflows F16 and "
                      "generation is expected to fail on the first frame - reconvert with "
                      "--type bf16 (or q8_0). See docs/known-issues.md #16.", n_f16);
         }
     }

     // Validate MTP projection consistency
     const bool has_mtp_w = model_.mtp_proj_weight != nullptr;
     const bool has_mtp_b = model_.mtp_proj_bias != nullptr;
     if (has_mtp_w != has_mtp_b) {
         error_msg_ = "Invalid model: code_pred.mtp_proj weight/bias mismatch";
         return false;
     }
     if (cfg.code_pred_hidden_size != cfg.hidden_size && !has_mtp_w) {
         error_msg_ = "Invalid model: code_pred hidden_size differs from talker but mtp_proj is missing";
         return false;
     }

     return true;
 }

bool TTSTransformer::load_tensor_data(const std::string & path, struct gguf_context * ctx) {
    ggml_backend_t backend = init_preferred_backend("TTSTransformer", &error_msg_);
    if (!backend) {
        return false;
    }
    
    model_.buffer = ggml_backend_alloc_ctx_tensors(model_.ctx, backend);
    if (!model_.buffer) {
        error_msg_ = "Failed to allocate tensor buffer";
        release_preferred_backend(backend);
        return false;
    }
    
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        error_msg_ = "Failed to open file for reading: " + path;
        release_preferred_backend(backend);
        return false;
    }
    
    const size_t data_offset = gguf_get_data_offset(ctx);
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    std::vector<uint8_t> read_buf;
    
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        size_t offset = gguf_get_tensor_offset(ctx, i);
        
        auto it = model_.tensors.find(name);
        if (it == model_.tensors.end()) {
            continue;
        }
        
        struct ggml_tensor * tensor = it->second;
        size_t nbytes = ggml_nbytes(tensor);
        
        read_buf.resize(nbytes);
        
        if (fseek(f, (long)(data_offset + offset), SEEK_SET) != 0) {
            error_msg_ = "Failed to seek to tensor data: " + std::string(name);
            fclose(f);
            release_preferred_backend(backend);
            return false;
        }
        
        if (fread(read_buf.data(), 1, nbytes, f) != nbytes) {
            error_msg_ = "Failed to read tensor data: " + std::string(name);
            fclose(f);
            release_preferred_backend(backend);
            return false;
        }
        
        ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
    }
    
    fclose(f);
    release_preferred_backend(backend);
    
    return true;
}

struct ggml_cgraph * TTSTransformer::new_graph(struct ggml_context ** ctx0_out) {
    // While a cache is being filled the graph goes into that cache's own
    // buffer and has to survive the next build; otherwise it goes into the
    // shared scratch, which the next build overwrites.
    std::vector<uint8_t> & meta = active_meta_ ? *active_meta_ : state_.compute_meta;
    const int cap = active_meta_ ? QWEN3_TTS_STEP_MAX_NODES : QWEN3_TTS_MAX_NODES;

    struct ggml_init_params params = {
        /*.mem_size   =*/ meta.size(),
        /*.mem_buffer =*/ meta.data(),
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx0 = ggml_init(params);
    *ctx0_out = ctx0;
    return ggml_new_graph_custom(ctx0, cap, false);
}

void TTSTransformer::release_cached_graph(tts_cached_graph & cg) {
    if (cg.galloc) {
        ggml_gallocr_free(cg.galloc);
        cg.galloc = nullptr;
    }
    cg.gf  = nullptr;
    cg.key = -1;
    cg.meta.clear();
    cg.meta.shrink_to_fit();
}

void TTSTransformer::release_cached_graphs() {
    release_cached_graph(talker_graph_);
    release_cached_graph(code_pred_prefill_graph_);
    for (auto & cg : code_pred_step_graphs_) {
        release_cached_graph(cg);
    }
}

struct ggml_cgraph * TTSTransformer::cached_graph(tts_cached_graph & cg, int32_t key,
                                                  const std::function<struct ggml_cgraph *()> & build) {
    if (!graph_reuse_ || !state_.backend) {
        return nullptr;
    }
    if (cg.gf && cg.key == key) {
        return cg.gf;
    }

    // Build once into the shared scratch to learn how big it is and whether
    // the backend can run every node of it - the scheduler's whole job is the
    // fallback for a node it cannot, and bypassing the scheduler gives that
    // up. Both answers are properties of the model, so a refusal is permanent.
    struct ggml_cgraph * probe = build();
    if (!probe) {
        return nullptr;
    }
    const int n_nodes = ggml_graph_n_nodes(probe);
    if (n_nodes > QWEN3_TTS_STEP_MAX_NODES) {
        log_debug("graph reuse off: %d nodes exceeds the %d-node cap",
                  n_nodes, QWEN3_TTS_STEP_MAX_NODES);
        graph_reuse_ = false;
        return nullptr;
    }
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(probe, i);
        if (!ggml_backend_supports_op(state_.backend, node)) {
            log_debug("graph reuse off: %s does not support %s",
                      ggml_backend_name(state_.backend), ggml_op_name(node->op));
            graph_reuse_ = false;
            return nullptr;
        }
    }

    release_cached_graph(cg);
    cg.meta.resize(ggml_tensor_overhead() * QWEN3_TTS_STEP_MAX_NODES +
                   ggml_graph_overhead_custom(QWEN3_TTS_STEP_MAX_NODES, false));

    active_meta_ = &cg.meta;
    cg.gf = build();
    active_meta_ = nullptr;

    if (cg.gf) {
        cg.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(state_.backend));
    }
    // Allocated once, here. Nothing after this point moves a tensor, so every
    // later frame is a bare graph_compute - no splitting, no re-planning.
    if (!cg.galloc || !ggml_gallocr_alloc_graph(cg.galloc, cg.gf)) {
        log_debug("graph reuse off: could not allocate a %d-node graph", n_nodes);
        release_cached_graph(cg);
        graph_reuse_ = false;
        return nullptr;
    }

    cg.key = key;
    return cg.gf;
}

bool TTSTransformer::init_kv_cache(int32_t n_ctx) {
    const auto & cfg = model_.config;

    // The step graph views these tensors. New ones mean the cached graph
    // points at freed memory.
    release_cached_graph(talker_graph_);

    free_tts_kv_cache(state_.cache);
    
    state_.cache.n_ctx = n_ctx;
    state_.cache.n_used = 0;
    state_.cache.head_dim = cfg.head_dim;
    state_.cache.n_kv_heads = cfg.n_key_value_heads;
    state_.cache.n_layers = cfg.n_layers;
    
    const size_t n_tensors = cfg.n_layers * 2;
    const size_t ctx_size = n_tensors * ggml_tensor_overhead();
    
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    
    state_.cache.ctx = ggml_init(params);
    if (!state_.cache.ctx) {
        error_msg_ = "Failed to create KV cache context";
        return false;
    }
    
    state_.cache.k_cache.resize(cfg.n_layers);
    state_.cache.v_cache.resize(cfg.n_layers);
    
    for (int il = 0; il < cfg.n_layers; ++il) {
        state_.cache.k_cache[il] = ggml_new_tensor_3d(
            state_.cache.ctx, GGML_TYPE_F16,
            cfg.head_dim, cfg.n_key_value_heads, n_ctx);
        ggml_format_name(state_.cache.k_cache[il], "k_cache_%d", il);
        
        state_.cache.v_cache[il] = ggml_new_tensor_3d(
            state_.cache.ctx, GGML_TYPE_F16,
            cfg.head_dim, cfg.n_key_value_heads, n_ctx);
        ggml_format_name(state_.cache.v_cache[il], "v_cache_%d", il);
    }
    
    state_.cache.buffer = ggml_backend_alloc_ctx_tensors(state_.cache.ctx, state_.backend);
    if (!state_.cache.buffer) {
        // Or the next request takes n_ctx at its word and uses tensors with no memory.
        free_tts_kv_cache(state_.cache);
        error_msg_ = "Failed to allocate KV cache buffer";
        return false;
    }
    
    return true;
}

void TTSTransformer::clear_kv_cache() {
    state_.cache.n_used = 0;
    // zero backend memory so flash-attn cannot read stale bytes past n_used
    // through the full-n_ctx K/V views (mask should cover it, but be defensive)
    for (auto * t : state_.cache.k_cache) {
        if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
    for (auto * t : state_.cache.v_cache) {
        if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
}

bool TTSTransformer::init_code_pred_kv_cache(int32_t n_ctx) {
    // Same reason as init_kv_cache: the cached code predictor graphs view the
    // cache tensors that are about to be replaced.
    release_cached_graph(code_pred_prefill_graph_);
    for (auto & cg : code_pred_step_graphs_) {
        release_cached_graph(cg);
    }

    const auto & cfg = model_.config;
    
    free_tts_kv_cache(state_.code_pred_cache);
    
    state_.code_pred_cache.n_ctx = n_ctx;
    state_.code_pred_cache.n_used = 0;
    state_.code_pred_cache.head_dim = cfg.head_dim;
    state_.code_pred_cache.n_kv_heads = cfg.n_key_value_heads;
    state_.code_pred_cache.n_layers = cfg.code_pred_layers;
    
    const size_t n_tensors = cfg.code_pred_layers * 2;
    const size_t ctx_size = n_tensors * ggml_tensor_overhead();
    
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    
    state_.code_pred_cache.ctx = ggml_init(params);
    if (!state_.code_pred_cache.ctx) {
        error_msg_ = "Failed to create code predictor KV cache context";
        return false;
    }
    
    state_.code_pred_cache.k_cache.resize(cfg.code_pred_layers);
    state_.code_pred_cache.v_cache.resize(cfg.code_pred_layers);
    
    for (int il = 0; il < cfg.code_pred_layers; ++il) {
        state_.code_pred_cache.k_cache[il] = ggml_new_tensor_3d(
            state_.code_pred_cache.ctx, GGML_TYPE_F16,
            cfg.head_dim, cfg.n_key_value_heads, n_ctx);
        ggml_format_name(state_.code_pred_cache.k_cache[il], "code_pred_k_cache_%d", il);
        
        state_.code_pred_cache.v_cache[il] = ggml_new_tensor_3d(
            state_.code_pred_cache.ctx, GGML_TYPE_F16,
            cfg.head_dim, cfg.n_key_value_heads, n_ctx);
        ggml_format_name(state_.code_pred_cache.v_cache[il], "code_pred_v_cache_%d", il);
    }
    
    state_.code_pred_cache.buffer = ggml_backend_alloc_ctx_tensors(state_.code_pred_cache.ctx, state_.backend);
    if (!state_.code_pred_cache.buffer) {
        free_tts_kv_cache(state_.code_pred_cache);
        error_msg_ = "Failed to allocate code predictor KV cache buffer";
        return false;
    }

    // Once, here. A fresh buffer holds whatever was in that memory, and the
    // masked-out tail of the window is still read by flash attention.
    clear_code_pred_kv_cache();

    return true;
}

void TTSTransformer::clear_code_pred_kv_cache() {
    state_.code_pred_cache.n_used = 0;
    for (auto * t : state_.code_pred_cache.k_cache) {
        if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
    for (auto * t : state_.code_pred_cache.v_cache) {
        if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
}

bool TTSTransformer::lookup_embedding_rows(struct ggml_tensor * embedding, const int32_t * token_ids,
                                           int32_t n_tokens, const char * input_name,
                                           const char * output_name, std::vector<float> & output) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!embedding) {
        error_msg_ = "Embedding tensor not found";
        return false;
    }
    if (n_tokens <= 0) {
        output.clear();
        return true;
    }

    const int32_t embd_dim = (int32_t) embedding->ne[0];
    if (n_tokens <= 32 &&
        (embedding->type == GGML_TYPE_F16 || embedding->type == GGML_TYPE_F32 ||
         embedding->type == GGML_TYPE_BF16)) {
        output.resize((size_t) embd_dim * n_tokens);
        for (int32_t t = 0; t < n_tokens; ++t) {
            if (!lookup_single_embedding_row(embedding, token_ids[t],
                                             output.data() + (size_t) t * embd_dim)) {
                return false;
            }
        }
        return true;
    }

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    struct ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tokens, input_name);
    ggml_set_input(inp_tokens);

    struct ggml_tensor * rows = ggml_get_rows(ctx0, embedding, inp_tokens);
    rows = ggml_cast(ctx0, rows, GGML_TYPE_F32);
    ggml_set_name(rows, output_name);
    ggml_set_output(rows);

    ggml_build_forward_expand(gf, rows);

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate embedding lookup graph";
        ggml_free(ctx0);
        return false;
    }

    struct ggml_tensor * inp = ggml_graph_get_tensor(gf, input_name);
    ggml_backend_tensor_set(inp, token_ids, 0, n_tokens * sizeof(int32_t));

    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute embedding lookup graph";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    struct ggml_tensor * out = ggml_graph_get_tensor(gf, output_name);
    if (!out) {
        error_msg_ = "Failed to find embedding lookup output tensor";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    output.resize((size_t)embedding->ne[0] * n_tokens);
    ggml_backend_tensor_get(out, output.data(), 0, output.size() * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    ggml_free(ctx0);
    return true;
}

bool TTSTransformer::lookup_single_embedding_row(struct ggml_tensor * embedding, int32_t token_id,
                                                 float * out_row) {
    if (!embedding) {
        error_msg_ = "Embedding tensor not found";
        return false;
    }
    if (!out_row) {
        error_msg_ = "Embedding output row is null";
        return false;
    }

    const int64_t embd_dim = embedding->ne[0];
    const int64_t vocab_size = embedding->ne[1];
    if (token_id < 0 || token_id >= vocab_size) {
        error_msg_ = "Embedding token ID out of range";
        return false;
    }

    const size_t row_offset = (size_t) token_id * embedding->nb[1];
    if (embedding->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(embedding, out_row, row_offset, (size_t) embd_dim * sizeof(float));
        return true;
    }
    if (embedding->type == GGML_TYPE_F16) {
        embd_row_fp16_scratch_.resize((size_t) embd_dim);
        ggml_backend_tensor_get(embedding, embd_row_fp16_scratch_.data(),
                                row_offset, (size_t) embd_dim * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < embd_dim; ++i) {
            out_row[i] = ggml_fp16_to_fp32(embd_row_fp16_scratch_[i]);
        }
        return true;
    }
    if (embedding->type == GGML_TYPE_BF16) {
        // Same shape as the F16 path; bf16 is 2 bytes too, so the scratch
        // buffer is reused and only the widening differs.
        embd_row_fp16_scratch_.resize((size_t) embd_dim);
        ggml_backend_tensor_get(embedding, embd_row_fp16_scratch_.data(),
                                row_offset, (size_t) embd_dim * sizeof(ggml_bf16_t));
        const ggml_bf16_t * src = (const ggml_bf16_t *) embd_row_fp16_scratch_.data();
        for (int64_t i = 0; i < embd_dim; ++i) {
            out_row[i] = ggml_bf16_to_fp32(src[i]);
        }
        return true;
    }

    std::vector<int32_t> single_token = { token_id };
    std::vector<float> single_out;
    if (!lookup_embedding_rows(embedding, single_token.data(), 1,
                               "inp_compat_embed", "out_compat_embed", single_out)) {
        return false;
    }
    memcpy(out_row, single_out.data(), (size_t) embd_dim * sizeof(float));
    return true;
}

bool TTSTransformer::project_text_tokens(const int32_t * text_tokens, int32_t n_tokens,
                                         std::vector<float> & output) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (n_tokens <= 0) {
        output.clear();
        return true;
    }

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    struct ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tokens, "inp_text_tokens");
    ggml_set_input(inp_tokens);

    struct ggml_tensor * cur = ggml_get_rows(ctx0, model_.text_embd, inp_tokens);
    cur = ggml_mul_mat(ctx0, model_.text_proj_fc1, cur);
    cur = ggml_add(ctx0, cur, model_.text_proj_fc1_bias);
    cur = ggml_silu(ctx0, cur);
    cur = ggml_mul_mat(ctx0, model_.text_proj_fc2, cur);
    cur = ggml_add(ctx0, cur, model_.text_proj_fc2_bias);

    ggml_set_name(cur, "text_proj_out");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate text projection graph";
        ggml_free(ctx0);
        return false;
    }

    struct ggml_tensor * inp = ggml_graph_get_tensor(gf, "inp_text_tokens");
    ggml_backend_tensor_set(inp, text_tokens, 0, n_tokens * sizeof(int32_t));

    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute text projection graph";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    struct ggml_tensor * out = ggml_graph_get_tensor(gf, "text_proj_out");
    if (!out) {
        error_msg_ = "Failed to find text projection output tensor";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    output.resize((size_t)model_.config.hidden_size * n_tokens);
    ggml_backend_tensor_get(out, output.data(), 0, output.size() * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    ggml_free(ctx0);
    return true;
}

// FNV-1a over 64-bit words. Used only to find a cache candidate; every hit is
// confirmed by comparing the bytes themselves, so a collision costs a memcmp,
// never a wrong voice.
static uint64_t hash_bytes(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 0xcbf29ce484222325ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

int32_t TTSTransformer::prefix_cache_cap() const {
    if (prefix_cache_cap_ >= 0) {
        return prefix_cache_cap_;
    }
    // Eight voices is a few tens of megabytes of host memory on the 1.7B and
    // covers the "a handful of narrators" case the server is actually used
    // for. The whole library is deliberately not the default.
    const int32_t cap = (int32_t) qwen3_tts::env().prefix_cache;
    prefix_cache_cap_ = cap;
    return cap;
}

TTSTransformer::voice_prefix_entry * TTSTransformer::voice_prefix_find(
        uint64_t key,
        const int32_t * ref_codes, size_t n_ref_codes,
        const int32_t * ref_text,  size_t n_ref_text) {
    if (prefix_cache_cap() <= 0) {
        return nullptr;
    }
    for (size_t i = 0; i < voice_prefix_cache_.size(); ++i) {
        voice_prefix_entry & e = voice_prefix_cache_[i];
        if (e.key != key) continue;
        if (e.ref_codes.size() != n_ref_codes || e.ref_text.size() != n_ref_text) continue;
        if (n_ref_codes && memcmp(e.ref_codes.data(), ref_codes, n_ref_codes * sizeof(int32_t)) != 0) continue;
        if (n_ref_text  && memcmp(e.ref_text.data(),  ref_text,  n_ref_text  * sizeof(int32_t)) != 0) continue;
        if (i != 0) {
            std::rotate(voice_prefix_cache_.begin(), voice_prefix_cache_.begin() + i,
                        voice_prefix_cache_.begin() + i + 1);
        }
        return &voice_prefix_cache_[0];
    }
    return nullptr;
}

TTSTransformer::voice_prefix_entry * TTSTransformer::voice_prefix_insert(voice_prefix_entry entry) {
    const int32_t cap = prefix_cache_cap();
    if (cap <= 0) {
        return nullptr;
    }
    voice_prefix_cache_.insert(voice_prefix_cache_.begin(), std::move(entry));
    if ((int32_t) voice_prefix_cache_.size() > cap) {
        voice_prefix_cache_.resize(cap);
    }
    return &voice_prefix_cache_[0];
}

bool TTSTransformer::prefix_kv_save(uint64_t key, const float * embd, int32_t n_tokens) {
    const int32_t cap = prefix_cache_cap();
    if (cap <= 0 || n_tokens <= 0) {
        return false;
    }
    const auto & kv = state_.cache;
    if (kv.k_cache.empty() || n_tokens > kv.n_ctx) {
        return false;
    }

    const size_t row   = kv.k_cache[0]->nb[2];   // bytes per token, per layer
    const size_t bytes = row * (size_t) n_tokens;
    const size_t n_layers = kv.k_cache.size();

    prefix_kv_entry e;
    e.key      = key;
    e.n_tokens = n_tokens;
    e.embd.assign(embd, embd + (size_t) n_tokens * model_.config.hidden_size);
    e.k.resize(bytes * n_layers);
    e.v.resize(bytes * n_layers);

    for (size_t il = 0; il < n_layers; ++il) {
        ggml_backend_tensor_get(kv.k_cache[il], e.k.data() + il * bytes, 0, bytes);
        ggml_backend_tensor_get(kv.v_cache[il], e.v.data() + il * bytes, 0, bytes);
    }

    prefix_kv_cache_.insert(prefix_kv_cache_.begin(), std::move(e));
    if ((int32_t) prefix_kv_cache_.size() > cap) {
        prefix_kv_cache_.resize(cap);
    }
    return true;
}

bool TTSTransformer::prefix_kv_load(uint64_t key, const float * embd, int32_t n_tokens) {
    if (prefix_cache_cap() <= 0 || n_tokens <= 0) {
        return false;
    }
    const auto & kv = state_.cache;
    if (kv.k_cache.empty() || n_tokens > kv.n_ctx) {
        return false;
    }

    const size_t row      = kv.k_cache[0]->nb[2];
    const size_t bytes    = row * (size_t) n_tokens;
    const size_t n_layers = kv.k_cache.size();
    const size_t n_embd   = (size_t) n_tokens * model_.config.hidden_size;

    for (size_t i = 0; i < prefix_kv_cache_.size(); ++i) {
        prefix_kv_entry & e = prefix_kv_cache_[i];
        if (e.key != key || e.n_tokens != n_tokens) continue;
        if (e.embd.size() != n_embd) continue;
        if (memcmp(e.embd.data(), embd, n_embd * sizeof(float)) != 0) continue;
        // A cache built under a different model or head geometry cannot be
        // reinterpreted; sizes are the only thing that could still match.
        if (e.k.size() != bytes * n_layers || e.v.size() != bytes * n_layers) continue;

        for (size_t il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(kv.k_cache[il], e.k.data() + il * bytes, 0, bytes);
            ggml_backend_tensor_set(kv.v_cache[il], e.v.data() + il * bytes, 0, bytes);
        }
        if (i != 0) {
            std::rotate(prefix_kv_cache_.begin(), prefix_kv_cache_.begin() + i,
                        prefix_kv_cache_.begin() + i + 1);
        }
        return true;
    }
    return false;
}

bool TTSTransformer::build_prefill_graph(const int32_t * text_tokens, int32_t n_tokens,
                                         const float * speaker_embd, int32_t language_id,
                                         std::vector<float> & prefill_embd,
                                         std::vector<float> & trailing_text_hidden,
                                         std::vector<float> & tts_pad_embed,
                                         const int32_t * instruct_tokens,
                                         int32_t n_instruct_tokens,
                                         const int32_t * ref_text_tokens,
                                         int32_t n_ref_text_tokens,
                                         const int32_t * ref_codes,
                                         int32_t n_ref_frames,
                                         int32_t * reusable_prefix_len) {
    if (reusable_prefix_len) {
        *reusable_prefix_len = 0;
    }
    if (!text_tokens) {
        error_msg_ = "text_tokens is null";
        return false;
    }
    if (n_tokens < 4) {
        error_msg_ = "Need at least 4 text tokens for prefill";
        return false;
    }

    const auto & cfg = model_.config;
    const int32_t hidden_size = cfg.hidden_size;

    int32_t special_tokens[3] = {
        cfg.tts_bos_token_id,
        cfg.tts_eos_token_id,
        cfg.tts_pad_token_id,
    };

    std::vector<float> special_proj;
    if (!project_text_tokens(special_tokens, 3, special_proj)) {
        return false;
    }

    std::vector<float> tts_bos_embed(hidden_size);
    std::vector<float> tts_eos_embed(hidden_size);
    tts_pad_embed.resize(hidden_size);
    memcpy(tts_bos_embed.data(), special_proj.data() + 0 * hidden_size, hidden_size * sizeof(float));
    memcpy(tts_eos_embed.data(), special_proj.data() + 1 * hidden_size, hidden_size * sizeof(float));
    memcpy(tts_pad_embed.data(), special_proj.data() + 2 * hidden_size, hidden_size * sizeof(float));

    std::vector<float> role_embed;
    if (!project_text_tokens(text_tokens, 3, role_embed)) {
        return false;
    }

    std::vector<int32_t> codec_prefill_tokens;
    if (language_id < 0) {
        codec_prefill_tokens = {
            cfg.codec_nothink_id,
            cfg.codec_think_bos_id,
            cfg.codec_think_eos_id,
        };
    } else {
        codec_prefill_tokens = {
            cfg.codec_think_id,
            cfg.codec_think_bos_id,
            language_id,
            cfg.codec_think_eos_id,
        };
    }

    std::vector<float> codec_prefill_embed;
    if (!lookup_embedding_rows(model_.codec_embd, codec_prefill_tokens.data(),
                               (int32_t)codec_prefill_tokens.size(),
                               "inp_codec_prefill_tokens", "codec_prefill_rows",
                               codec_prefill_embed)) {
        return false;
    }

    int32_t codec_tail_tokens[2] = { cfg.codec_pad_id, cfg.codec_bos_id };
    std::vector<float> codec_tail_embed;
    if (!lookup_embedding_rows(model_.codec_embd, codec_tail_tokens, 2,
                               "inp_codec_tail_tokens", "codec_tail_rows",
                               codec_tail_embed)) {
        return false;
    }

    const bool has_speaker = (speaker_embd != nullptr);
    const int32_t codec_input_len = (int32_t)codec_prefill_tokens.size() + (has_speaker ? 1 : 0) + 2;
    std::vector<float> codec_input_embedding((size_t)codec_input_len * hidden_size);

    int32_t dst_token = 0;
    memcpy(codec_input_embedding.data(), codec_prefill_embed.data(), codec_prefill_embed.size() * sizeof(float));
    dst_token += (int32_t)codec_prefill_tokens.size();

    if (has_speaker) {
        memcpy(codec_input_embedding.data() + (size_t)dst_token * hidden_size,
               speaker_embd, hidden_size * sizeof(float));
        ++dst_token;
    }

    memcpy(codec_input_embedding.data() + (size_t)dst_token * hidden_size,
           codec_tail_embed.data(), codec_tail_embed.size() * sizeof(float));

    const int32_t codec_plus_overlay_len = codec_input_len - 1;
    std::vector<float> codec_plus_overlay((size_t)codec_plus_overlay_len * hidden_size);
    for (int32_t t = 0; t < codec_plus_overlay_len; ++t) {
        const float * overlay = (t == codec_plus_overlay_len - 1)
            ? tts_bos_embed.data()
            : tts_pad_embed.data();
        const float * codec_row = codec_input_embedding.data() + (size_t)t * hidden_size;
        float * out_row = codec_plus_overlay.data() + (size_t)t * hidden_size;
        for (int32_t h = 0; h < hidden_size; ++h) {
            out_row[h] = overlay[h] + codec_row[h];
        }
    }

    std::vector<float> first_text_embed;
    if (!project_text_tokens(text_tokens + 3, 1, first_text_embed)) {
        return false;
    }

    std::vector<float> first_text_plus_codec_bos(hidden_size);
    const float * codec_bos_embed = codec_input_embedding.data() + (size_t)(codec_input_len - 1) * hidden_size;
    for (int32_t h = 0; h < hidden_size; ++h) {
        first_text_plus_codec_bos[h] = first_text_embed[h] + codec_bos_embed[h];
    }

    // project instruction tokens if provided (prepended before role tokens)
    std::vector<float> instruct_proj;
    if (instruct_tokens && n_instruct_tokens > 0) {
        if (!project_text_tokens(instruct_tokens, n_instruct_tokens, instruct_proj)) {
            return false;
        }
    }

    const bool icl_mode = (ref_codes && n_ref_frames > 0 && ref_text_tokens && n_ref_text_tokens > 0);

    if (icl_mode) {
        // ── ICL prefill assembly ─────────────────────────────────────
        // matches Python generate_icl_prompt() (non-streaming mode)
        //
        // prefix: [instructions?, role(3), codec_overlay]
        // ICL text section: ref_text + new_text projected, overlaid with codec_pad_embed
        // ICL codec section: codec_bos + ref_code embeddings, overlaid with tts_pad_embed
        // trailing: just tts_pad_embed (1 token)
        //
        // Note the order: the reference *codes* come last, after the line
        // being spoken. Everything up to and including ref_text is the same
        // bytes for every request with this voice; nothing after it is.

        // extract new text content tokens (skip 3 role tokens, skip 5 suffix tokens)
        const int32_t new_text_content_count = std::max(0, n_tokens - 8);
        const int32_t * new_text_content = text_tokens + 3;

        const bool skip_ref_codes = qwen3_tts::env().skip_ref_codes;
        const size_t n_ref_codes  = (size_t) n_ref_frames * cfg.n_codebooks;

        uint64_t voice_key = hash_bytes(ref_codes, n_ref_codes * sizeof(int32_t));
        voice_key ^= hash_bytes(ref_text_tokens, (size_t) n_ref_text_tokens * sizeof(int32_t))
                     * 0x9e3779b97f4a7c15ull;

        voice_prefix_entry * cached = skip_ref_codes
            ? nullptr
            : voice_prefix_find(voice_key, ref_codes, n_ref_codes,
                                ref_text_tokens, (size_t) n_ref_text_tokens);

        // The reference transcript is projected on its own, not batched with
        // the line being spoken. Two reasons: it is identical every request so
        // it can be cached, and a projection whose batch size changes with the
        // line is not bit-stable, which would make the KV cache miss every
        // time on bytes that are mathematically the same.
        std::vector<float> ref_text_proj_own;
        const std::vector<float> * ref_text_proj = &ref_text_proj_own;
        if (cached) {
            ref_text_proj = &cached->ref_text_proj;
        } else if (n_ref_text_tokens > 0) {
            if (!project_text_tokens(ref_text_tokens, n_ref_text_tokens, ref_text_proj_own)) {
                return false;
            }
        }

        std::vector<float> new_text_proj;
        if (new_text_content_count > 0) {
            if (!project_text_tokens(new_text_content, new_text_content_count, new_text_proj)) {
                return false;
            }
        }

        const int32_t combined_count = n_ref_text_tokens + new_text_content_count;
        const int32_t text_len = combined_count + 1; // +1 for tts_eos
        std::vector<float> icl_text_section((size_t)text_len * hidden_size);

        // text tokens overlaid with codec_pad_embed
        std::vector<float> codec_pad_embed(hidden_size);
        {
            int32_t codec_pad_tok = cfg.codec_pad_id;
            std::vector<float> tmp;
            if (!lookup_embedding_rows(model_.codec_embd, &codec_pad_tok, 1,
                                       "inp_icl_codec_pad", "icl_codec_pad_emb", tmp)) {
                return false;
            }
            memcpy(codec_pad_embed.data(), tmp.data(), hidden_size * sizeof(float));
        }

        for (int32_t t = 0; t < combined_count; ++t) {
            float * dst = icl_text_section.data() + (size_t)t * hidden_size;
            const float * text_row = (t < n_ref_text_tokens)
                ? ref_text_proj->data() + (size_t)t * hidden_size
                : new_text_proj.data() + (size_t)(t - n_ref_text_tokens) * hidden_size;
            for (int32_t h = 0; h < hidden_size; ++h) {
                dst[h] = text_row[h] + codec_pad_embed[h];
            }
        }
        // tts_eos overlaid with codec_pad
        {
            float * dst = icl_text_section.data() + (size_t)(text_len - 1) * hidden_size;
            for (int32_t h = 0; h < hidden_size; ++h) {
                dst[h] = tts_eos_embed[h] + codec_pad_embed[h];
            }
        }

        // embed ref_codes: for each frame, sum codebook embeddings across all codebooks
        // codebook 0: model_.codec_embd
        // codebooks 1-15: model_.code_pred_embd[cb-1]
        //
        // n_ref_frames * n_codebooks single-row device reads - 1792 of them
        // for a 112-frame reference - and the answer only depends on the
        // voice, so it is cached whole.
        const int32_t codec_section_len = 1 + n_ref_frames; // codec_bos + ref_codes
        std::vector<float> icl_codec_section_own;
        const std::vector<float> * icl_codec_section = &icl_codec_section_own;

        if (cached) {
            icl_codec_section = &cached->codec_section;
        } else {
            icl_codec_section_own.assign((size_t)codec_section_len * hidden_size, 0.0f);

            // codec_bos overlaid with tts_pad
            {
                int32_t bos_tok = cfg.codec_bos_id;
                std::vector<float> bos_emb;
                if (!lookup_embedding_rows(model_.codec_embd, &bos_tok, 1,
                                           "inp_icl_codec_bos", "icl_codec_bos_emb", bos_emb)) {
                    return false;
                }
                float * dst = icl_codec_section_own.data();
                for (int32_t h = 0; h < hidden_size; ++h) {
                    dst[h] = bos_emb[h] + tts_pad_embed[h];
                }
            }

            // ref_code embeddings: sum across codebooks, overlay with tts_pad
            std::vector<float> embd_row(hidden_size);
            for (int32_t f = 0; f < n_ref_frames; ++f) {
                float * dst = icl_codec_section_own.data() + (size_t)(1 + f) * hidden_size;
                if (skip_ref_codes) {
                    for (int32_t h = 0; h < hidden_size; ++h) dst[h] = tts_pad_embed[h];
                    continue;
                }

                // sum codebook embeddings for this frame
                for (int cb = 0; cb < cfg.n_codebooks; ++cb) {
                    int32_t code = ref_codes[f * cfg.n_codebooks + cb];
                    if (cb == 0) {
                        if (!lookup_single_embedding_row(model_.codec_embd, code, embd_row.data())) {
                            return false;
                        }
                    } else {
                        if ((int)model_.code_pred_embd.size() < cb) continue;
                        if (!lookup_single_embedding_row(model_.code_pred_embd[cb - 1], code, embd_row.data())) {
                            return false;
                        }
                    }
                    for (int32_t h = 0; h < hidden_size; ++h) {
                        dst[h] += embd_row[h];
                    }
                }

                // overlay with tts_pad_embed
                for (int32_t h = 0; h < hidden_size; ++h) {
                    dst[h] += tts_pad_embed[h];
                }
            }
        }

        // assemble full prefill: [instructions?, role, codec_overlay, ICL_text, ICL_codec]
        const int32_t prefix_len = n_instruct_tokens + 3 + codec_plus_overlay_len;
        const int32_t prefill_len = prefix_len + text_len + codec_section_len;
        prefill_embd.resize((size_t)prefill_len * hidden_size);

        size_t offset = 0;
        if (!instruct_proj.empty()) {
            memcpy(prefill_embd.data(), instruct_proj.data(), instruct_proj.size() * sizeof(float));
            offset = (size_t)n_instruct_tokens * hidden_size;
        }
        memcpy(prefill_embd.data() + offset, role_embed.data(), role_embed.size() * sizeof(float));
        memcpy(prefill_embd.data() + offset + (size_t)3 * hidden_size,
               codec_plus_overlay.data(), codec_plus_overlay.size() * sizeof(float));
        memcpy(prefill_embd.data() + (size_t)prefix_len * hidden_size,
               icl_text_section.data(), icl_text_section.size() * sizeof(float));
        memcpy(prefill_embd.data() + (size_t)(prefix_len + text_len) * hidden_size,
               icl_codec_section->data(), icl_codec_section->size() * sizeof(float));

        // Everything up to and including the reference transcript is a
        // function of the voice alone: its KV can be reused across requests.
        if (reusable_prefix_len && !skip_ref_codes) {
            *reusable_prefix_len = prefix_len + n_ref_text_tokens;
        }

        if (!cached && !skip_ref_codes) {
            voice_prefix_entry e;
            e.key = voice_key;
            e.ref_codes.assign(ref_codes, ref_codes + n_ref_codes);
            e.ref_text.assign(ref_text_tokens, ref_text_tokens + n_ref_text_tokens);
            e.codec_section = std::move(icl_codec_section_own);
            e.ref_text_proj = std::move(ref_text_proj_own);
            voice_prefix_insert(std::move(e));
        }

        if (verbose_) {
            log_info("ICL layout: prefix=%d ref_text=%d new_text=%d eos=1 codec_bos=1 ref_frames=%d total=%d (voice cache %s)",
                     prefix_len, n_ref_text_tokens, new_text_content_count, n_ref_frames, prefill_len,
                     cached ? "hit" : "miss");
        }

        // in ICL mode, trailing is just tts_pad_embed (all text already in prefill)
        trailing_text_hidden.resize(hidden_size);
        memcpy(trailing_text_hidden.data(), tts_pad_embed.data(), hidden_size * sizeof(float));
    } else {
        // ── non-ICL prefill (existing path) ──────────────────────────
        const int32_t prefill_len = n_instruct_tokens + 3 + codec_plus_overlay_len + 1;
        prefill_embd.resize((size_t)prefill_len * hidden_size);
        size_t offset = 0;
        if (!instruct_proj.empty()) {
            memcpy(prefill_embd.data(), instruct_proj.data(), instruct_proj.size() * sizeof(float));
            offset = (size_t)n_instruct_tokens * hidden_size;
        }
        memcpy(prefill_embd.data() + offset, role_embed.data(), role_embed.size() * sizeof(float));
        memcpy(prefill_embd.data() + offset + (size_t)3 * hidden_size,
               codec_plus_overlay.data(), codec_plus_overlay.size() * sizeof(float));
        memcpy(prefill_embd.data() + (size_t)(prefill_len - 1) * hidden_size,
               first_text_plus_codec_bos.data(), hidden_size * sizeof(float));

        const int32_t trailing_token_count = std::max(0, n_tokens - 9);
        std::vector<float> trailing_text_proj;
        if (trailing_token_count > 0) {
            if (!project_text_tokens(text_tokens + 4, trailing_token_count, trailing_text_proj)) {
                return false;
            }
        }

        const int32_t trailing_len = trailing_token_count + 1;
        trailing_text_hidden.resize((size_t)trailing_len * hidden_size);
        if (trailing_token_count > 0) {
            memcpy(trailing_text_hidden.data(), trailing_text_proj.data(), trailing_text_proj.size() * sizeof(float));
        }
        memcpy(trailing_text_hidden.data() + (size_t)(trailing_len - 1) * hidden_size,
               tts_eos_embed.data(), hidden_size * sizeof(float));
    }

    return true;
}

struct ggml_cgraph * TTSTransformer::build_prefill_forward_graph(int32_t n_tokens, int32_t n_past) {
    const auto & cfg = model_.config;
    const int n_head = cfg.n_attention_heads;
    const int n_kv_head = cfg.n_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int hidden_size = cfg.hidden_size;
    const float eps = cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta;
    const int n_layer = cfg.n_layers;

    // Only the rows this prefill actually fills are attended to; the rest of
    // the cache is zeroed but still costs a full KQ product if left in view.
    const int n_kv = std::min<int>(state_.cache.n_ctx, n_past + n_tokens);

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    struct ggml_tensor * inp_prefill_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens);
    ggml_set_name(inp_prefill_embd, "inp_prefill_embd");
    ggml_set_input(inp_prefill_embd);
    
    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    struct ggml_tensor * cur = inp_prefill_embd;

    struct ggml_tensor * inpL = cur;
    
    const float KQscale = 1.0f / sqrtf(float(head_dim));
    
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.layers[il];
        
        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);
        
        struct ggml_tensor * Qcur;
        struct ggml_tensor * Kcur;
        struct ggml_tensor * Vcur;
        // Only for a single token. With more, Q, K and V are strided views of
        // the fused output rather than contiguous ones, and the matmul is a
        // different shape - on CUDA that picks a different kernel and the
        // result stops matching the unfused path bit for bit. A prefill runs
        // once a request; the step graphs are what needed this.
        if (layer.attn_qkv && n_tokens == 1) {
            // One matmul, then three views over its output. Q sits first, then
            // K, then V - the order fuse_layer_weights() concatenated them in.
            struct ggml_tensor * qkv = ggml_mul_mat(ctx0, layer.attn_qkv, cur);
            const size_t q_off = 0;
            const size_t k_off = (size_t) n_head    * head_dim * sizeof(float);
            const size_t v_off = k_off + (size_t) n_kv_head * head_dim * sizeof(float);
            const size_t row   = (size_t) head_dim * sizeof(float);
            Qcur = ggml_view_3d(ctx0, qkv, head_dim, n_head,    n_tokens, row, qkv->nb[1], q_off);
            Kcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], k_off);
            Vcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], v_off);
        } else {
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);
        }
        
        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }
        
        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }
        
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        struct ggml_tensor * k_cache = state_.cache.k_cache[il];
        struct ggml_tensor * v_cache = state_.cache.v_cache[il];

        struct ggml_tensor * k_cache_2d = ggml_view_2d(ctx0, k_cache, head_dim * n_kv_head, state_.cache.n_ctx, k_cache->nb[2], 0);
        struct ggml_tensor * v_cache_2d = ggml_view_2d(ctx0, v_cache, head_dim * n_kv_head, state_.cache.n_ctx, v_cache->nb[2], 0);
        // K and V are written into an F16 cache regardless of the weight type,
        // so they carry an F16 ceiling of their own - name them for the probe.
        ggml_format_name(Kcur, "prefill.blk.%d.Kcur", il);
        ggml_format_name(Vcur, "prefill.blk.%d.Vcur", il);
        struct ggml_tensor * Kcur_2d = ggml_view_2d(ctx0, Kcur, head_dim * n_kv_head, n_tokens, Kcur->nb[2], 0);
        struct ggml_tensor * Vcur_2d = ggml_view_2d(ctx0, Vcur, head_dim * n_kv_head, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_cache_2d, Kcur_2d, inp_pos));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, v_cache_2d, Vcur_2d, inp_pos));

        struct ggml_tensor * K = ggml_view_3d(ctx0, k_cache,
            head_dim, n_kv_head, n_kv,
            k_cache->nb[1], k_cache->nb[2], 0);

        struct ggml_tensor * V = ggml_view_3d(ctx0, v_cache,
            head_dim, n_kv_head, n_kv,
            v_cache->nb[1], v_cache->nb[2], 0);
        
        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        K = ggml_permute(ctx0, K, 0, 2, 1, 3);
        V = ggml_permute(ctx0, V, 0, 2, 1, 3);
        
        struct ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q);
        KQ = ggml_scale(ctx0, KQ, KQscale);
        KQ = ggml_diag_mask_inf(ctx0, KQ, n_past);
        KQ = ggml_soft_max(ctx0, KQ);

        V = ggml_cont(ctx0, ggml_transpose(ctx0, V));

        struct ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ);
        KQV = ggml_permute(ctx0, KQV, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, KQV, n_head * head_dim, n_tokens);
        
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;
        
        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);
        
        // One GLU node, not silu + mul, and where the weights are fused, one
        // matmul instead of two. Same arithmetic either way.
        if (layer.ffn_gate_up && n_tokens == 1) {
            cur = ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur));
        } else {
            struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            struct ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
            cur = ggml_swiglu_split(ctx0, gate, up);
        }
        // Named because this is where the model's largest activations live and
        // the numeric probe reports by name (docs/known-issues.md #16).
        ggml_format_name(cur, "talker.blk.%d.ffn_swiglu", il);

        const bool ffn_down_rescale = needs_q8_1_activation_sum(layer.ffn_down->type);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, 1.0f / QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, QWEN3_TTS_Q8_1_ACT_SCALE);
        }

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = inpL;

    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, model_.output_norm);
    ggml_set_name(cur, "hidden_states");
    ggml_set_output(cur);

    struct ggml_tensor * logits = ggml_mul_mat(ctx0, model_.codec_head, cur);
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);

    ggml_build_forward_expand(gf, logits);

    ggml_free(ctx0);

    return gf;
}

// Sixteen codebook indices go to the device as one tensor, and the graph reads
// each of them back as a one-element view. ggml-vulkan requires every operand
// of a GET_ROWS to sit on minStorageBufferOffsetAlignment and asserts if one
// does not, so packing the indices four bytes apart only works where that
// alignment IS four. It is on RADV; it is 16 on NVIDIA, which is how this shipped
// broken on one Vulkan device and fine on another (docs/known-issues.md #30).
// Space the slots by the backend's own alignment instead and every view lands
// on it by construction, on every backend.
int32_t TTSTransformer::code_index_stride() {
    if (code_index_stride_ > 0) return code_index_stride_;
    size_t align = sizeof(int32_t);
    if (state_.backend) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(state_.backend);
        if (buft) align = std::max(align, ggml_backend_buft_get_alignment(buft));
    }
    code_index_stride_ = (int32_t) ((align + sizeof(int32_t) - 1) / sizeof(int32_t));
    return code_index_stride_;
}

struct ggml_cgraph * TTSTransformer::build_step_graph(int32_t n_past, int32_t n_gather) {
    const auto & cfg = model_.config;
    const int n_head = cfg.n_attention_heads;
    const int n_kv_head = cfg.n_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int hidden_size = cfg.hidden_size;
    const float eps = cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta;
    const int n_layer = cfg.n_layers;
    const int n_tokens = 1;

    // Attention only has to look at the KV rows that are actually populated.
    // Rounding up to a multiple of KV_STEP keeps the graph shape stable for
    // long stretches (backends that capture graphs re-capture only when it
    // changes) while still throwing away the huge unused tail of the cache.
    const int n_kv = std::min<int>(state_.cache.n_ctx, GGML_PAD(n_past + 1, QWEN3_TTS_KV_STEP));

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    // Two ways in. n_gather == 0 takes the summed embedding ready-made, which
    // is what the unused legacy entry points pass. Generation passes the frame's
    // codes instead and the sum happens here: sixteen rows read on the device
    // beat sixteen single-row reads pulled back to the host, one sync each.
    struct ggml_tensor * inp_step_embd = nullptr;
    struct ggml_tensor * inp_codes     = nullptr;
    struct ggml_tensor * inp_trailing  = nullptr;
    if (n_gather > 0) {
        inp_codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) n_gather * code_index_stride());
        ggml_set_name(inp_codes, "inp_codes");
        ggml_set_input(inp_codes);

        // The trailing text row (or the pad embedding) that is added on top.
        inp_trailing = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, 1);
        ggml_set_name(inp_trailing, "inp_trailing");
        ggml_set_input(inp_trailing);
    } else {
        inp_step_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, 1);
        ggml_set_name(inp_step_embd, "inp_step_embd");
        ggml_set_input(inp_step_embd);
    }
    
    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    struct ggml_tensor * inp_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, 1);
    ggml_set_name(inp_mask, "inp_mask");
    ggml_set_input(inp_mask);

    struct ggml_tensor * cur = inp_step_embd;
    if (n_gather > 0) {
        // Codebook 0 comes from the talker's own table, 1..15 from the code
        // predictor's. Summed left to right and then the trailing row, which
        // is the order the host loop used, so the arithmetic is unchanged.
        const size_t idx_step = (size_t) code_index_stride() * ggml_element_size(inp_codes);
        struct ggml_tensor * idx0 = ggml_view_1d(ctx0, inp_codes, 1, 0);
        cur = ggml_get_rows(ctx0, model_.codec_embd, idx0);
        for (int cb = 1; cb < n_gather; ++cb) {
            struct ggml_tensor * idx = ggml_view_1d(ctx0, inp_codes, 1, cb * idx_step);
            cur = ggml_add(ctx0, cur, ggml_get_rows(ctx0, model_.code_pred_embd[cb - 1], idx));
        }
        cur = ggml_add(ctx0, cur, inp_trailing);
        cur = ggml_reshape_2d(ctx0, cur, hidden_size, 1);
    }

    struct ggml_tensor * inpL = cur;

    const float KQscale = 1.0f / sqrtf(float(head_dim));
    
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.layers[il];
        
        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);
        
        struct ggml_tensor * Qcur;
        struct ggml_tensor * Kcur;
        struct ggml_tensor * Vcur;
        // Only for a single token. With more, Q, K and V are strided views of
        // the fused output rather than contiguous ones, and the matmul is a
        // different shape - on CUDA that picks a different kernel and the
        // result stops matching the unfused path bit for bit. A prefill runs
        // once a request; the step graphs are what needed this.
        if (layer.attn_qkv && n_tokens == 1) {
            // One matmul, then three views over its output. Q sits first, then
            // K, then V - the order fuse_layer_weights() concatenated them in.
            struct ggml_tensor * qkv = ggml_mul_mat(ctx0, layer.attn_qkv, cur);
            const size_t q_off = 0;
            const size_t k_off = (size_t) n_head    * head_dim * sizeof(float);
            const size_t v_off = k_off + (size_t) n_kv_head * head_dim * sizeof(float);
            const size_t row   = (size_t) head_dim * sizeof(float);
            Qcur = ggml_view_3d(ctx0, qkv, head_dim, n_head,    n_tokens, row, qkv->nb[1], q_off);
            Kcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], k_off);
            Vcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], v_off);
        } else {
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);
        }
        
        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }
        
        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }
        
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        struct ggml_tensor * k_cache = state_.cache.k_cache[il];
        struct ggml_tensor * v_cache = state_.cache.v_cache[il];

        struct ggml_tensor * k_cache_2d = ggml_view_2d(ctx0, k_cache, head_dim * n_kv_head, state_.cache.n_ctx, k_cache->nb[2], 0);
        struct ggml_tensor * v_cache_2d = ggml_view_2d(ctx0, v_cache, head_dim * n_kv_head, state_.cache.n_ctx, v_cache->nb[2], 0);
        // K and V are written into an F16 cache regardless of the weight type,
        // so they carry an F16 ceiling of their own - name them for the probe.
        ggml_format_name(Kcur, "step.blk.%d.Kcur", il);
        ggml_format_name(Vcur, "step.blk.%d.Vcur", il);
        struct ggml_tensor * Kcur_2d = ggml_view_2d(ctx0, Kcur, head_dim * n_kv_head, n_tokens, Kcur->nb[2], 0);
        struct ggml_tensor * Vcur_2d = ggml_view_2d(ctx0, Vcur, head_dim * n_kv_head, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_cache_2d, Kcur_2d, inp_pos));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, v_cache_2d, Vcur_2d, inp_pos));

        struct ggml_tensor * K = ggml_view_3d(ctx0, k_cache,
            head_dim, n_kv_head, n_kv,
            k_cache->nb[1], k_cache->nb[2], 0);

        struct ggml_tensor * V = ggml_view_3d(ctx0, v_cache,
            head_dim, n_kv_head, n_kv,
            v_cache->nb[1], v_cache->nb[2], 0);
        
        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        K = ggml_permute(ctx0, K, 0, 2, 1, 3);
        V = ggml_permute(ctx0, V, 0, 2, 1, 3);
        
        struct ggml_tensor * KQ_mask = ggml_get_tensor(ctx0, "inp_mask");
        cur = ggml_flash_attn_ext(ctx0, Q, K, V, KQ_mask, KQscale, 0.0f, 0.0f);
        cur = ggml_cont_2d(ctx0, cur, n_head * head_dim, 1);
        
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;
        
        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);
        
        // One GLU node, not silu + mul, and where the weights are fused, one
        // matmul instead of two. Same arithmetic either way.
        if (layer.ffn_gate_up && n_tokens == 1) {
            cur = ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur));
        } else {
            struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            struct ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
            cur = ggml_swiglu_split(ctx0, gate, up);
        }
        // See the prefill path: this is the graph's largest activation.
        ggml_format_name(cur, "blk.%d.ffn_swiglu", il);
        
        const bool ffn_down_rescale = needs_q8_1_activation_sum(layer.ffn_down->type);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, 1.0f / QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, QWEN3_TTS_Q8_1_ACT_SCALE);
        }

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = inpL;

    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, model_.output_norm);
    ggml_set_name(cur, "hidden_states");
    ggml_set_output(cur);

    struct ggml_tensor * logits = ggml_mul_mat(ctx0, model_.codec_head, cur);
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);
    
    ggml_build_forward_expand(gf, logits);
    
    ggml_free(ctx0);
    
    return gf;
}

struct ggml_cgraph * TTSTransformer::build_code_pred_graph(int32_t n_prev_codes) {
    const auto & cfg = model_.config;

    // This legacy path does not support MTP projection (1.7B models)
    if (cfg.code_pred_hidden_size != cfg.hidden_size) {
        error_msg_ = "build_code_pred_graph() does not support separated code predictor hidden size; use autoregressive path";
        return nullptr;
    }

    const int n_head = cfg.n_attention_heads;
    const int n_kv_head = cfg.n_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int hidden_size = cfg.hidden_size;
    const float eps = cfg.rms_norm_eps;
    const int n_layer = cfg.code_pred_layers;
    const int n_codebooks = cfg.n_codebooks;
    
    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);
    
    struct ggml_tensor * inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hidden_size);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);
    
    struct ggml_tensor * inp_prev_codes = nullptr;
    if (n_prev_codes > 0) {
        inp_prev_codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32,
                                            (int64_t) n_prev_codes * code_index_stride());
        ggml_set_name(inp_prev_codes, "inp_prev_codes");
        ggml_set_input(inp_prev_codes);
    }
    
    struct ggml_tensor * cur = ggml_reshape_2d(ctx0, inp_hidden, hidden_size, 1);
    
    if (n_prev_codes > 0 && inp_prev_codes) {
        // Same alignment rule as build_step_graph() - see code_index_stride().
        const size_t idx_step = (size_t) code_index_stride() * sizeof(int32_t);
        for (int cb = 0; cb < n_prev_codes && cb < n_codebooks - 1; ++cb) {
            struct ggml_tensor * code_idx = ggml_view_1d(ctx0, inp_prev_codes, 1, cb * idx_step);
            struct ggml_tensor * code_embd = ggml_get_rows(ctx0, model_.code_pred_embd[cb], code_idx);
            cur = ggml_add(ctx0, cur, code_embd);
        }
    }
    
    struct ggml_tensor * inpL = cur;
    
    const float KQscale = 1.0f / sqrtf(float(head_dim));
    
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.code_pred_layers[il];
        
        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);
        
        struct ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
        struct ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
        struct ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);
        
        Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, 1);
        Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, 1);
        Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, 1);
        
        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }
        
        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }
        
        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        struct ggml_tensor * K = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
        struct ggml_tensor * V = ggml_permute(ctx0, Vcur, 0, 2, 1, 3);
        
        // unconditional flash attention (self-attn on single token, no KV cache)
        cur = ggml_flash_attn_ext(ctx0, Q, K, V, nullptr, KQscale, 0.0f, 0.0f);
        cur = ggml_cont_2d(ctx0, cur, n_head * head_dim, 1);
        
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;
        
        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);
        
        // One GLU node, not silu + mul, and where the weights are fused, one
        // matmul instead of two. Same arithmetic either way.
        if (layer.ffn_gate_up) {
            cur = ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur));
        } else {
            struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            struct ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
            cur = ggml_swiglu_split(ctx0, gate, up);
        }
        ggml_format_name(cur, "cp_dec.blk.%d.ffn_swiglu", il);
        
        const bool ffn_down_rescale = needs_q8_1_activation_sum(layer.ffn_down->type);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, 1.0f / QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        
        inpL = ggml_add(ctx0, cur, inpFF);
    }
    
    cur = inpL;
    
    std::vector<struct ggml_tensor *> all_logits;
    for (int cb = 0; cb < n_codebooks - 1; ++cb) {
        struct ggml_tensor * cb_logits = ggml_mul_mat(ctx0, model_.code_pred_head[cb], cur);
        ggml_format_name(cb_logits, "logits_cb%d", cb + 1);
        ggml_set_output(cb_logits);
        all_logits.push_back(cb_logits);
    }
    
    for (auto * logits : all_logits) {
        ggml_build_forward_expand(gf, logits);
    }
    
    ggml_free(ctx0);
    
    return gf;
}

struct ggml_cgraph * TTSTransformer::build_code_pred_prefill_graph() {
    const auto & cfg = model_.config;
    const int n_head = cfg.n_attention_heads;
    const int n_kv_head = cfg.n_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int hidden_size = cfg.hidden_size;
    const int cp_hidden = cfg.code_pred_hidden_size;
    const float eps = cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta;
    const int n_layer = cfg.code_pred_layers;
    const int n_tokens = 2;

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    // Input: past_hidden from talker [hidden_size]
    struct ggml_tensor * inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hidden_size);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);

    // Input: the codebook 0 token itself. Its row of the talker's codec_embd
    // used to be fetched to the host and pushed back in; the device can read
    // its own table.
    struct ggml_tensor * inp_cb0_token = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_cb0_token, "inp_cb0_token");
    ggml_set_input(inp_cb0_token);

    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    // Concatenate [past_hidden, cb0_embd] -> [hidden_size, 2]
    struct ggml_tensor * hidden_2d = ggml_reshape_2d(ctx0, inp_hidden, hidden_size, 1);
    struct ggml_tensor * cb0_2d = ggml_reshape_2d(
        ctx0, ggml_get_rows(ctx0, model_.codec_embd, inp_cb0_token), hidden_size, 1);
    struct ggml_tensor * cur = ggml_concat(ctx0, hidden_2d, cb0_2d, 1);

    // Apply MTP projection if needed (1.7B: hidden_size -> cp_hidden)
    if (model_.mtp_proj_weight) {
        cur = ggml_mul_mat(ctx0, model_.mtp_proj_weight, cur);  // [cp_hidden, 2]
        cur = ggml_add(ctx0, cur, model_.mtp_proj_bias);
    }

    struct ggml_tensor * inpL = cur;
    
    const float KQscale = 1.0f / sqrtf(float(head_dim));
    
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.code_pred_layers[il];
        
        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);
        
        struct ggml_tensor * Qcur;
        struct ggml_tensor * Kcur;
        struct ggml_tensor * Vcur;
        // Only for a single token. With more, Q, K and V are strided views of
        // the fused output rather than contiguous ones, and the matmul is a
        // different shape - on CUDA that picks a different kernel and the
        // result stops matching the unfused path bit for bit. A prefill runs
        // once a request; the step graphs are what needed this.
        if (layer.attn_qkv && n_tokens == 1) {
            // One matmul, then three views over its output. Q sits first, then
            // K, then V - the order fuse_layer_weights() concatenated them in.
            struct ggml_tensor * qkv = ggml_mul_mat(ctx0, layer.attn_qkv, cur);
            const size_t q_off = 0;
            const size_t k_off = (size_t) n_head    * head_dim * sizeof(float);
            const size_t v_off = k_off + (size_t) n_kv_head * head_dim * sizeof(float);
            const size_t row   = (size_t) head_dim * sizeof(float);
            Qcur = ggml_view_3d(ctx0, qkv, head_dim, n_head,    n_tokens, row, qkv->nb[1], q_off);
            Kcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], k_off);
            Vcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], v_off);
        } else {
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);
        }
        
        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }
        
        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }
        
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        struct ggml_tensor * k_cache = state_.code_pred_cache.k_cache[il];
        struct ggml_tensor * v_cache = state_.code_pred_cache.v_cache[il];

        struct ggml_tensor * k_cache_2d = ggml_view_2d(ctx0, k_cache, head_dim * n_kv_head, state_.code_pred_cache.n_ctx, k_cache->nb[2], 0);
        struct ggml_tensor * v_cache_2d = ggml_view_2d(ctx0, v_cache, head_dim * n_kv_head, state_.code_pred_cache.n_ctx, v_cache->nb[2], 0);
        // K and V are written into an F16 cache regardless of the weight type,
        // so they carry an F16 ceiling of their own - name them for the probe.
        ggml_format_name(Kcur, "cp_prefill.blk.%d.Kcur", il);
        ggml_format_name(Vcur, "cp_prefill.blk.%d.Vcur", il);
        struct ggml_tensor * Kcur_2d = ggml_view_2d(ctx0, Kcur, head_dim * n_kv_head, n_tokens, Kcur->nb[2], 0);
        struct ggml_tensor * Vcur_2d = ggml_view_2d(ctx0, Vcur, head_dim * n_kv_head, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_cache_2d, Kcur_2d, inp_pos));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, v_cache_2d, Vcur_2d, inp_pos));
        
        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        struct ggml_tensor * K = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
        struct ggml_tensor * V = ggml_permute(ctx0, Vcur, 0, 2, 1, 3);
        
        struct ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q);
        KQ = ggml_scale(ctx0, KQ, KQscale);
        KQ = ggml_diag_mask_inf(ctx0, KQ, 0);
        KQ = ggml_soft_max(ctx0, KQ);

        V = ggml_cont(ctx0, ggml_transpose(ctx0, V));

        struct ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ);
        KQV = ggml_permute(ctx0, KQV, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, KQV, n_head * head_dim, n_tokens);
        
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;
        
        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);
        
        // One GLU node, not silu + mul, and where the weights are fused, one
        // matmul instead of two. Same arithmetic either way.
        if (layer.ffn_gate_up && n_tokens == 1) {
            cur = ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur));
        } else {
            struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            struct ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
            cur = ggml_swiglu_split(ctx0, gate, up);
        }
        ggml_format_name(cur, "cp_prefill.blk.%d.ffn_swiglu", il);
        
        const bool ffn_down_rescale = needs_q8_1_activation_sum(layer.ffn_down->type);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, 1.0f / QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        
        inpL = ggml_add(ctx0, cur, inpFF);
    }
    
     cur = inpL;
     
     cur = ggml_rms_norm(ctx0, cur, eps);
     cur = ggml_mul(ctx0, cur, model_.code_pred_output_norm);
     
     // Extract last token's hidden state [cp_hidden]
     struct ggml_tensor * last_hidden = ggml_view_2d(ctx0, cur, cp_hidden, 1,
                                                      cur->nb[1], (int64_t)cp_hidden * sizeof(float));

     struct ggml_tensor * logits = ggml_mul_mat(ctx0, model_.code_pred_head[0], last_hidden);
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);

    ggml_build_forward_expand(gf, logits);

    ggml_free(ctx0);

    return gf;
}

struct ggml_cgraph * TTSTransformer::build_code_pred_step_graph(int32_t /*n_past*/, int32_t generation_step) {
    const auto & cfg = model_.config;
    const int n_head = cfg.n_attention_heads;
    const int n_kv_head = cfg.n_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int hidden_size = cfg.hidden_size;
    const float eps = cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta;
    const int n_layer = cfg.code_pred_layers;
    const int n_tokens = 1;

    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = new_graph(&ctx0);

    // inp_hidden is [hidden_size] (talker's dimension), used only for generation_step == 0
    struct ggml_tensor * inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hidden_size);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);

    struct ggml_tensor * inp_code = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_code, "inp_code");
    ggml_set_input(inp_code);

    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    struct ggml_tensor * inp_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, state_.code_pred_cache.n_ctx, 1);
    ggml_set_name(inp_mask, "inp_mask");
    ggml_set_input(inp_mask);

    struct ggml_tensor * cur;
    if (generation_step == 0) {
        cur = ggml_reshape_2d(ctx0, inp_hidden, hidden_size, 1);
    } else {
        cur = ggml_get_rows(ctx0, model_.code_pred_embd[generation_step - 1], inp_code);
        cur = ggml_reshape_2d(ctx0, cur, hidden_size, 1);
    }
    // Apply MTP projection if needed (1.7B: hidden_size -> cp_hidden)
    if (model_.mtp_proj_weight) {
        cur = ggml_mul_mat(ctx0, model_.mtp_proj_weight, cur);  // [cp_hidden, 1]
        cur = ggml_add(ctx0, cur, model_.mtp_proj_bias);
    }
    
    struct ggml_tensor * inpL = cur;
    
    const float KQscale = 1.0f / sqrtf(float(head_dim));
    
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.code_pred_layers[il];
        
        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);
        
        struct ggml_tensor * Qcur;
        struct ggml_tensor * Kcur;
        struct ggml_tensor * Vcur;
        // Only for a single token. With more, Q, K and V are strided views of
        // the fused output rather than contiguous ones, and the matmul is a
        // different shape - on CUDA that picks a different kernel and the
        // result stops matching the unfused path bit for bit. A prefill runs
        // once a request; the step graphs are what needed this.
        if (layer.attn_qkv && n_tokens == 1) {
            // One matmul, then three views over its output. Q sits first, then
            // K, then V - the order fuse_layer_weights() concatenated them in.
            struct ggml_tensor * qkv = ggml_mul_mat(ctx0, layer.attn_qkv, cur);
            const size_t q_off = 0;
            const size_t k_off = (size_t) n_head    * head_dim * sizeof(float);
            const size_t v_off = k_off + (size_t) n_kv_head * head_dim * sizeof(float);
            const size_t row   = (size_t) head_dim * sizeof(float);
            Qcur = ggml_view_3d(ctx0, qkv, head_dim, n_head,    n_tokens, row, qkv->nb[1], q_off);
            Kcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], k_off);
            Vcur = ggml_view_3d(ctx0, qkv, head_dim, n_kv_head, n_tokens, row, qkv->nb[1], v_off);
        } else {
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);
        }
        
        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }
        
        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }
        
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        
        struct ggml_tensor * k_cache = state_.code_pred_cache.k_cache[il];
        struct ggml_tensor * v_cache = state_.code_pred_cache.v_cache[il];

        struct ggml_tensor * k_cache_2d = ggml_view_2d(ctx0, k_cache, head_dim * n_kv_head, state_.code_pred_cache.n_ctx, k_cache->nb[2], 0);
        struct ggml_tensor * v_cache_2d = ggml_view_2d(ctx0, v_cache, head_dim * n_kv_head, state_.code_pred_cache.n_ctx, v_cache->nb[2], 0);
        // K and V are written into an F16 cache regardless of the weight type,
        // so they carry an F16 ceiling of their own - name them for the probe.
        ggml_format_name(Kcur, "cp_step.blk.%d.Kcur", il);
        ggml_format_name(Vcur, "cp_step.blk.%d.Vcur", il);
        struct ggml_tensor * Kcur_2d = ggml_view_2d(ctx0, Kcur, head_dim * n_kv_head, n_tokens, Kcur->nb[2], 0);
        struct ggml_tensor * Vcur_2d = ggml_view_2d(ctx0, Vcur, head_dim * n_kv_head, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_cache_2d, Kcur_2d, inp_pos));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, v_cache_2d, Vcur_2d, inp_pos));

        struct ggml_tensor * K = ggml_view_3d(ctx0, k_cache,
            head_dim, n_kv_head, state_.code_pred_cache.n_ctx,
            k_cache->nb[1], k_cache->nb[2], 0);

        struct ggml_tensor * V = ggml_view_3d(ctx0, v_cache,
            head_dim, n_kv_head, state_.code_pred_cache.n_ctx,
            v_cache->nb[1], v_cache->nb[2], 0);
        
        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        K = ggml_permute(ctx0, K, 0, 2, 1, 3);
        V = ggml_permute(ctx0, V, 0, 2, 1, 3);
        
        struct ggml_tensor * KQ_mask = ggml_get_tensor(ctx0, "inp_mask");
        cur = ggml_flash_attn_ext(ctx0, Q, K, V, KQ_mask, KQscale, 0.0f, 0.0f);
        cur = ggml_cont_2d(ctx0, cur, n_head * head_dim, 1);
        
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;
        
        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);
        
        // One GLU node, not silu + mul, and where the weights are fused, one
        // matmul instead of two. Same arithmetic either way.
        if (layer.ffn_gate_up && n_tokens == 1) {
            cur = ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur));
        } else {
            struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            struct ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
            cur = ggml_swiglu_split(ctx0, gate, up);
        }
        ggml_format_name(cur, "cp_step.blk.%d.ffn_swiglu", il);
        
        const bool ffn_down_rescale = needs_q8_1_activation_sum(layer.ffn_down->type);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, 1.0f / QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);
        if (ffn_down_rescale) {
            cur = ggml_scale(ctx0, cur, QWEN3_TTS_Q8_1_ACT_SCALE);
        }
        
        inpL = ggml_add(ctx0, cur, inpFF);
    }
    
     cur = inpL;
     
     cur = ggml_rms_norm(ctx0, cur, eps);
     cur = ggml_mul(ctx0, cur, model_.code_pred_output_norm);
     
     struct ggml_tensor * logits = ggml_mul_mat(ctx0, model_.code_pred_head[generation_step], cur);
     ggml_set_name(logits, "logits");
     ggml_set_output(logits);
     
     ggml_build_forward_expand(gf, logits);
    
    ggml_free(ctx0);
    
    return gf;
}

bool TTSTransformer::forward_prefill(const float * prefill_embd, int32_t n_tokens,
                                     int32_t n_past, std::vector<float> & output,
                                     std::vector<float> * logits_out) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!prefill_embd) {
        error_msg_ = "prefill_embd is null";
        return false;
    }
    if (n_tokens <= 0) {
        error_msg_ = "n_tokens must be > 0";
        return false;
    }
    
    if (state_.cache.n_ctx == 0) {
        const int32_t min_ctx = std::max<int32_t>(256, n_past + n_tokens + 16);
        if (!init_kv_cache(min_ctx)) {
            return false;
        }
    }
    
    if (n_past + n_tokens > state_.cache.n_ctx) {
        error_msg_ = "Context length exceeded";
        return false;
    }
    
#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    struct ggml_cgraph * gf = build_prefill_forward_graph(n_tokens, n_past);
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_prefill_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate graph";
        return false;
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_prefill_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    struct ggml_tensor * inp_prefill = ggml_graph_get_tensor(gf, "inp_prefill_embd");
    if (inp_prefill) {
        ggml_backend_tensor_set(inp_prefill, prefill_embd, 0,
                                (size_t)n_tokens * model_.config.hidden_size * sizeof(float));
    }
    
    struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
    if (inp_pos) {
        std::vector<int32_t> positions(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            positions[i] = n_past + i;
        }
        ggml_backend_tensor_set(inp_pos, positions.data(), 0, n_tokens * sizeof(int32_t));
    }

#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_prefill_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_prefill_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    
    struct ggml_tensor * hidden = ggml_graph_get_tensor(gf, "hidden_states");
    if (!hidden) {
        error_msg_ = "Failed to find hidden_states tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    output.resize(n_tokens * model_.config.hidden_size);
    ggml_backend_tensor_get(hidden, output.data(), 0, output.size() * sizeof(float));
    
    last_hidden_.resize(model_.config.hidden_size);
    ggml_backend_tensor_get(hidden, last_hidden_.data(), 
                           (n_tokens - 1) * model_.config.hidden_size * sizeof(float),
                           model_.config.hidden_size * sizeof(float));

    if (logits_out) {
        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor";
            ggml_backend_sched_reset(state_.sched);
            return false;
        }

        logits_out->resize(model_.config.codec_vocab_size);
        ggml_backend_tensor_get(logits, logits_out->data(),
                                (n_tokens - 1) * model_.config.codec_vocab_size * sizeof(float),
                                model_.config.codec_vocab_size * sizeof(float));
    }
    
    state_.cache.n_used = n_past + n_tokens;
    
    ggml_backend_sched_reset(state_.sched);
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_prefill_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    
    return true;
}

bool TTSTransformer::forward_text(const int32_t * text_tokens, int32_t n_tokens,
                                  const float * speaker_embd, int32_t n_past,
                                  std::vector<float> & output) {
    if (!text_tokens) {
        error_msg_ = "text_tokens is null";
        return false;
    }
    if (n_tokens <= 0) {
        error_msg_ = "n_tokens must be > 0";
        return false;
    }

    std::vector<float> projected;
    if (!project_text_tokens(text_tokens, n_tokens, projected)) {
        return false;
    }

    if (speaker_embd) {
        const int32_t hidden_size = model_.config.hidden_size;
        for (int32_t t = 0; t < n_tokens; ++t) {
            float * row = projected.data() + (size_t)t * hidden_size;
            for (int32_t h = 0; h < hidden_size; ++h) {
                row[h] += speaker_embd[h];
            }
        }
    }

    return forward_prefill(projected.data(), n_tokens, n_past, output, nullptr);
}

bool TTSTransformer::forward_step(const float * step_embd, int32_t n_past,
                                  std::vector<float> & output,
                                  std::vector<float> * hidden_out,
                                  const int32_t * codes, int32_t n_codes,
                                  const float * trailing) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    // Either the caller brings the summed embedding, or it brings the codes and
    // the graph sums them.
    const int32_t n_gather = (codes && trailing && n_codes > 0) ? n_codes : 0;
    if (n_gather == 0 && !step_embd) {
        error_msg_ = "step_embd is null";
        return false;
    }

    if (state_.cache.n_ctx == 0) {
        const int32_t min_ctx = std::max<int32_t>(256, n_past + 1 + 16);
        if (!init_kv_cache(min_ctx)) {
            return false;
        }
    }

    if (n_past + 1 > state_.cache.n_ctx) {
        error_msg_ = "Context length exceeded";
        return false;
    }
    
#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    // The graph's only shape is its KV window, which the builder pads, so one
    // build serves QWEN3_TTS_KV_STEP consecutive frames.
    const int32_t kv_key = std::min<int>(state_.cache.n_ctx,
                                         GGML_PAD(n_past + 1, QWEN3_TTS_KV_STEP));
    // Both halves of the shape go in the key: the KV window, and how many
    // codebooks the graph gathers (--codebooks changes that mid-life).
    const int32_t shape_key = kv_key * 32 + n_gather;
    struct ggml_cgraph * gf = cached_graph(talker_graph_, shape_key,
                                           [&] { return build_step_graph(n_past, n_gather); });
    const bool cached = gf != nullptr;
    if (!cached) {
        gf = build_step_graph(n_past, n_gather);
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_talker_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (!cached && !ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate graph";
        return false;
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_talker_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (n_gather > 0) {
        struct ggml_tensor * inp_codes = ggml_graph_get_tensor(gf, "inp_codes");
        const int32_t stride = code_index_stride();
        if (stride == 1) {
            ggml_backend_tensor_set(inp_codes, codes, 0, n_gather * sizeof(int32_t));
        } else {
            // Scatter into the padded layout and upload once. Sixteen small
            // uploads would be correct too and cost sixteen times the host
            // work, in the one loop where host work is what dominates.
            code_index_scratch_.assign((size_t) n_gather * stride, 0);
            for (int32_t cb = 0; cb < n_gather; ++cb) {
                code_index_scratch_[(size_t) cb * stride] = codes[cb];
            }
            ggml_backend_tensor_set(inp_codes, code_index_scratch_.data(), 0,
                                    code_index_scratch_.size() * sizeof(int32_t));
        }

        struct ggml_tensor * inp_trailing = ggml_graph_get_tensor(gf, "inp_trailing");
        ggml_backend_tensor_set(inp_trailing, trailing, 0,
                                model_.config.hidden_size * sizeof(float));
    } else {
        struct ggml_tensor * inp_step = ggml_graph_get_tensor(gf, "inp_step_embd");
        if (inp_step) {
            ggml_backend_tensor_set(inp_step, step_embd, 0,
                                    model_.config.hidden_size * sizeof(float));
        }
    }
    
    struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
    if (inp_pos) {
        int32_t pos = n_past;
        ggml_backend_tensor_set(inp_pos, &pos, 0, sizeof(int32_t));
    }

    struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
    const int64_t n_kv = inp_mask->ne[0];
    std::vector<ggml_fp16_t> mask(n_kv, ggml_fp32_to_fp16(-INFINITY));
    for (int64_t i = 0; i <= n_past && i < n_kv; i++) {
        mask[i] = ggml_fp32_to_fp16(0.0f);
    }
    ggml_backend_tensor_set(inp_mask, mask.data(), 0, n_kv * sizeof(ggml_fp16_t));

#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_talker_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    const enum ggml_status step_status =
        cached ? ggml_backend_graph_compute(state_.backend, gf)
               : ggml_backend_sched_graph_compute(state_.sched, gf);
    if (step_status != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute graph";
        if (!cached) ggml_backend_sched_reset(state_.sched);
        return false;
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_talker_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    
    struct ggml_tensor * hidden = ggml_graph_get_tensor(gf, "hidden_states");

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (hidden) {
        last_hidden_.resize(model_.config.hidden_size);
        ggml_backend_tensor_get(hidden, last_hidden_.data(), 0, 
                               model_.config.hidden_size * sizeof(float));
        if (hidden_out) {
            *hidden_out = last_hidden_;
        }
    }
    
    struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    if (!logits) {
        error_msg_ = "Failed to find logits tensor";
        if (!cached) ggml_backend_sched_reset(state_.sched);
        return false;
    }
    
    output.resize(model_.config.codec_vocab_size);
    ggml_backend_tensor_get(logits, output.data(), 0, output.size() * sizeof(float));
    
    state_.cache.n_used = n_past + 1;
    
    if (!cached) ggml_backend_sched_reset(state_.sched);
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_talker_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    
    return true;
}

bool TTSTransformer::forward_codec(int32_t codec_token, int32_t n_past,
                                   std::vector<float> & output) {
    std::vector<float> codec_row;
    if (!lookup_embedding_rows(model_.codec_embd, &codec_token, 1,
                               "inp_legacy_codec_token", "legacy_codec_row",
                               codec_row)) {
        return false;
    }

    return forward_step(codec_row.data(), n_past, output, nullptr);
}

bool TTSTransformer::get_hidden_states(std::vector<float> & hidden) const {
    if (last_hidden_.empty()) {
        return false;
    }
    hidden = last_hidden_;
    return true;
}

bool TTSTransformer::predict_codes(const float * hidden, const int32_t * prev_codes,
                                    std::vector<float> & output) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    
    const auto & cfg = model_.config;
    int n_prev = (prev_codes != nullptr) ? cfg.n_codebooks - 1 : 0;
    
    struct ggml_cgraph * gf = build_code_pred_graph(n_prev);
    
    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate code predictor graph";
        return false;
    }
    
    struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
    if (inp_hidden) {
        ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
    }
    
    if (n_prev > 0) {
        struct ggml_tensor * inp_prev = ggml_graph_get_tensor(gf, "inp_prev_codes");
        if (inp_prev) {
            const int32_t stride = code_index_stride();
            code_index_scratch_.assign((size_t) n_prev * stride, 0);
            for (int cb = 0; cb < n_prev; ++cb) {
                code_index_scratch_[(size_t) cb * stride] = prev_codes[cb];
            }
            ggml_backend_tensor_set(inp_prev, code_index_scratch_.data(), 0,
                                    code_index_scratch_.size() * sizeof(int32_t));
        }
    }
    
    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute code predictor graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }
    
    output.resize((cfg.n_codebooks - 1) * cfg.code_pred_vocab_size);
    
    for (int cb = 0; cb < cfg.n_codebooks - 1; ++cb) {
        char name[32];
        snprintf(name, sizeof(name), "logits_cb%d", cb + 1);
        struct ggml_tensor * cb_logits = ggml_graph_get_tensor(gf, name);
        if (cb_logits) {
            ggml_backend_tensor_get(cb_logits, output.data() + cb * cfg.code_pred_vocab_size,
                                   0, cfg.code_pred_vocab_size * sizeof(float));
        }
    }
    
    ggml_backend_sched_reset(state_.sched);
    
    return true;
}

// Index of the first non-finite logit, or -1 when they are all finite.
//
// One linear scan over a few thousand floats costs ~0.01% of a frame's ~35 ms,
// which buys the difference between failing in a second and generating minutes
// of noise. It is deliberately general: an F16 talker trips it on frame 0
// (known-issues.md #16), but so would a bad quantisation, a driver fault or a
// backend bug, and none of those should reach the user as audio.
static int32_t first_nonfinite(const float * data, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return i;
        }
    }
    return -1;
}

static int32_t argmax(const float * data, int32_t n) {
    int32_t max_idx = 0;
    float max_val = data[0];
    for (int32_t i = 1; i < n; ++i) {
        if (data[i] > max_val) {
            max_val = data[i];
            max_idx = i;
        }
    }
    return max_idx;
}

// Temperature -> top-k -> softmax -> multinomial draw. See the declaration in
// tts_transformer.h for what is deliberately not in here.
int32_t TTSTransformer::sample_token(float * logits, int32_t vocab_size,
                                     float temperature, int32_t top_k,
                                     std::vector<float> & probs) {
    if (temperature <= 0.0f) {
        return argmax(logits, vocab_size);
    }

    for (int32_t i = 0; i < vocab_size; ++i) {
        logits[i] /= temperature;
    }

    if (top_k > 0 && top_k < vocab_size) {
        std::vector<std::pair<float, int32_t>> scored(vocab_size);
        for (int32_t i = 0; i < vocab_size; ++i) {
            scored[i] = {logits[i], i};
        }
        std::partial_sort(scored.begin(), scored.begin() + top_k, scored.end(),
            [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                return a.first > b.first;
            });
        const float threshold = scored[top_k - 1].first;
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (logits[i] < threshold) {
                logits[i] = -INFINITY;
            }
        }
    }

    const float max_logit = *std::max_element(logits, logits + vocab_size);
    double sum = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    for (int32_t i = 0; i < vocab_size; ++i) {
        probs[i] = (float)(probs[i] / sum);
    }

    std::discrete_distribution<int32_t> dist(probs.begin(), probs.begin() + vocab_size);
    return dist(rng_);
}

bool TTSTransformer::predict_codes_autoregressive_coreml(const float * hidden,
                                                         int32_t codebook_0_token,
                                                         std::vector<int32_t> & output,
                                                         float temperature,
                                                         int32_t top_k) {
    if (!use_coreml_code_predictor_ || !coreml_code_predictor_.is_loaded()) {
        error_msg_ = "CoreML code predictor is not loaded";
        return false;
    }

    const auto & cfg = model_.config;
    const int32_t n_steps = cfg.n_codebooks - 1;

    output.resize(n_steps);
    std::vector<float> logits_data(cfg.code_pred_vocab_size);
    std::vector<float> code_probs(cfg.code_pred_vocab_size);
    std::vector<float> seq_embd((size_t)16 * cfg.hidden_size, 0.0f);

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

    // The code predictor samples with temperature and top-k only - no
    // suppression window, no repetition penalty. That matches the reference,
    // where those two are talker-only.

    memcpy(seq_embd.data(), hidden, (size_t)cfg.hidden_size * sizeof(float));
    if (!lookup_single_embedding_row(model_.codec_embd, codebook_0_token,
                                     seq_embd.data() + cfg.hidden_size)) {
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_code_pred_init_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    for (int32_t step = 0; step < n_steps; ++step) {
        if (step > 0) {
            float * dst = seq_embd.data() + (size_t)(step + 1) * cfg.hidden_size;
            if (!lookup_single_embedding_row(model_.code_pred_embd[step - 1], output[step - 1], dst)) {
                return false;
            }
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (!coreml_code_predictor_.predict_step(step, seq_embd.data(), step + 2, cfg.hidden_size, logits_data)) {
            error_msg_ = "CoreML predictor step failed: " + coreml_code_predictor_.get_error();
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (timing_) timing_->t_code_pred_compute_ms += dt_ms;
        if (timing_) timing_->t_code_pred_coreml_ms += dt_ms;
#endif

        if ((int32_t)logits_data.size() != cfg.code_pred_vocab_size) {
            error_msg_ = "CoreML predictor returned unexpected logits size";
            return false;
        }
        if (first_nonfinite(logits_data.data(), cfg.code_pred_vocab_size) >= 0) {
            error_msg_ = "code predictor logits are not finite at codebook " +
                         std::to_string(step + 1) + " - the model's numbers overflowed "
                         "(see docs/known-issues.md #16)";
            log_error("%s", error_msg_.c_str());
            return false;
        }
        output[step] = sample_token(logits_data.data(), cfg.code_pred_vocab_size,
                                    temperature, top_k, code_probs);

#ifdef QWEN3_TTS_TIMING
        if (timing_) {
            if (step == 0) {
                timing_->t_code_pred_prefill_ms += dt_ms;
            } else {
                timing_->t_code_pred_steps_ms += dt_ms;
            }
        }
#endif
    }

    return true;
}

bool TTSTransformer::predict_codes_autoregressive(const float * hidden, int32_t codebook_0_token,
                                                   std::vector<int32_t> & output,
                                                   float temperature, int32_t top_k) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    
    const auto & cfg = model_.config;

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

    if (use_coreml_code_predictor_ && coreml_code_predictor_.is_loaded()) {
        if (predict_codes_autoregressive_coreml(hidden, codebook_0_token, output, temperature, top_k)) {
            return true;
        }
        if (skip_ggml_code_pred_layers_) {
            return false;
        }
        log_warn("CoreML code predictor failed, falling back to GGML: %s", error_msg_.c_str());
        use_coreml_code_predictor_ = false;
    }
    
    if (state_.code_pred_cache.n_ctx < 16) {
        if (!init_code_pred_kv_cache(16)) {
            return false;
        }
    }
    // No wipe here. Every slot the mask lets this frame read - 0 through
    // n_past - is written by this frame before it is read: the prefill writes
    // 0 and 1, step s writes s + 1. What is left above that is last frame's
    // finite numbers, multiplied by a zero attention weight. The cache is
    // zeroed once, where it is created, so the very first frame does not read
    // whatever the allocator handed us.
    state_.code_pred_cache.n_used = 0;

    // Codebooks beyond the active count are left at 0 and ignored downstream;
    // the vocoder is told to drop the same tail from its VQ sum.
    const int n_predict = (active_codebooks_ > 0 && active_codebooks_ < cfg.n_codebooks)
                        ? active_codebooks_ - 1 : 15;

    output.assign(15, 0);
    if (n_predict <= 0) {
        return true;
    }
    std::vector<float> logits_data(cfg.code_pred_vocab_size);
    
    std::vector<float> code_probs(cfg.code_pred_vocab_size);
    
    // The code predictor samples with temperature and top-k only - no
    // suppression window, no repetition penalty. That matches the reference,
    // where those two are talker-only.
    
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (timing_) timing_->t_code_pred_init_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    
    // Prefill with 2 tokens [past_hidden, cb0_embd]
    {
#ifdef QWEN3_TTS_TIMING
        auto t_pf_start = clk::now();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        struct ggml_cgraph * gf = cached_graph(code_pred_prefill_graph_, 0,
                                              [&] { return build_code_pred_prefill_graph(); });
        const bool cached = gf != nullptr;
        if (!cached) {
            gf = build_code_pred_prefill_graph();
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (!cached && !ggml_backend_sched_alloc_graph(state_.sched, gf)) {
            error_msg_ = "Failed to allocate code predictor prefill graph";
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
        if (inp_hidden) {
            ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
        }
        
        struct ggml_tensor * inp_cb0_token = ggml_graph_get_tensor(gf, "inp_cb0_token");
        if (inp_cb0_token) {
            ggml_backend_tensor_set(inp_cb0_token, &codebook_0_token, 0, sizeof(int32_t));
        }
        
        struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
        if (inp_pos) {
            int32_t positions[2] = {0, 1};
            ggml_backend_tensor_set(inp_pos, positions, 0, 2 * sizeof(int32_t));
        }

#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        const enum ggml_status pf_status =
            cached ? ggml_backend_graph_compute(state_.backend, gf)
                   : ggml_backend_sched_graph_compute(state_.sched, gf);
        if (pf_status != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute code predictor prefill graph";
            if (!cached) ggml_backend_sched_reset(state_.sched);
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
        
        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor in prefill";
            if (!cached) ggml_backend_sched_reset(state_.sched);
            return false;
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        ggml_backend_tensor_get(logits, logits_data.data(), 0, 
                                 cfg.code_pred_vocab_size * sizeof(float));
        
        if (first_nonfinite(logits_data.data(), cfg.code_pred_vocab_size) >= 0) {
            error_msg_ = "code predictor logits are not finite at codebook 0 - the model's "
                         "numbers overflowed (see docs/known-issues.md #16)";
            log_error("%s", error_msg_.c_str());
            return false;
        }
        output[0] = sample_token(logits_data.data(), cfg.code_pred_vocab_size,
                                 temperature, top_k, code_probs);
        
        if (!cached) ggml_backend_sched_reset(state_.sched);
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (timing_) timing_->t_code_pred_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t_pf_start).count();
#endif
    }
    
    // Generate 14 more tokens autoregressively
#ifdef QWEN3_TTS_TIMING
    auto t_steps_start = clk::now();
#endif
    for (int step = 1; step < n_predict; ++step) {
        int32_t n_past = step + 1;

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        // One cached graph per codebook: the step index picks the embedding
        // and head tensors, and nothing else about the shape ever moves.
        struct ggml_cgraph * gf = cached_graph(code_pred_step_graphs_[step], step,
                                               [&] { return build_code_pred_step_graph(n_past, step); });
        const bool cached = gf != nullptr;
        if (!cached) {
            gf = build_code_pred_step_graph(n_past, step);
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (!cached && !ggml_backend_sched_alloc_graph(state_.sched, gf)) {
            error_msg_ = "Failed to allocate code predictor step graph";
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
        if (inp_hidden) {
            ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
        }
        
        struct ggml_tensor * inp_code = ggml_graph_get_tensor(gf, "inp_code");
        if (inp_code) {
            int32_t prev_code = output[step - 1];
            ggml_backend_tensor_set(inp_code, &prev_code, 0, sizeof(int32_t));
        }
        
        struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
        if (inp_pos) {
            int32_t pos = n_past;
            ggml_backend_tensor_set(inp_pos, &pos, 0, sizeof(int32_t));
        }

        struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
        std::vector<ggml_fp16_t> mask(state_.code_pred_cache.n_ctx, ggml_fp32_to_fp16(-INFINITY));
        for (int i = 0; i <= n_past; i++) {
            mask[i] = ggml_fp32_to_fp16(0.0f);
        }
        ggml_backend_tensor_set(inp_mask, mask.data(), 0, state_.code_pred_cache.n_ctx * sizeof(ggml_fp16_t));
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        const enum ggml_status cp_status =
            cached ? ggml_backend_graph_compute(state_.backend, gf)
                   : ggml_backend_sched_graph_compute(state_.sched, gf);
        if (cp_status != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute code predictor step graph";
            if (!cached) ggml_backend_sched_reset(state_.sched);
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
        
        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor";
            ggml_backend_sched_reset(state_.sched);
            return false;
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        ggml_backend_tensor_get(logits, logits_data.data(), 0, 
                                 cfg.code_pred_vocab_size * sizeof(float));
        
        if (first_nonfinite(logits_data.data(), cfg.code_pred_vocab_size) >= 0) {
            error_msg_ = "code predictor logits are not finite at codebook " +
                         std::to_string(step + 1) + " - the model's numbers overflowed "
                         "(see docs/known-issues.md #16)";
            log_error("%s", error_msg_.c_str());
            return false;
        }
        output[step] = sample_token(logits_data.data(), cfg.code_pred_vocab_size,
                                    temperature, top_k, code_probs);
        
        if (!cached) ggml_backend_sched_reset(state_.sched);
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (timing_) timing_->t_code_pred_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    }
#ifdef QWEN3_TTS_TIMING
    if (timing_) timing_->t_code_pred_steps_ms += std::chrono::duration<double, std::milli>(clk::now() - t_steps_start).count();
#endif
    
    return true;
}

bool TTSTransformer::generate(const int32_t * text_tokens, int32_t n_tokens,
                               const float * speaker_embd, int32_t max_len,
                               std::vector<int32_t> & output,
                               int32_t language_id,
                               float repetition_penalty,
                               float temperature,
                               int32_t top_k,
                               const int32_t * instruct_tokens,
                               int32_t n_instruct_tokens,
                               const int32_t * ref_text_tokens,
                               int32_t n_ref_text_tokens,
                               const int32_t * ref_codes,
                               int32_t n_ref_frames) {
#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    tts_timing timing = {};
    auto t_gen_start = clk::now();
    auto t0 = t_gen_start, t1 = t_gen_start;
    timing_ = &timing;
#endif

    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!text_tokens) {
        error_msg_ = "text_tokens is null";
        return false;
    }
    if (n_tokens < 4) {
        error_msg_ = "Need at least 4 text tokens for generation";
        return false;
    }
    if (max_len <= 0) {
        output.clear();
        return true;
    }
    
    const auto & cfg = model_.config;

    std::vector<float> prefill_embd;
    std::vector<float> trailing_text_hidden;
    std::vector<float> tts_pad_embed;

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    auto verbose_now_ms = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    // always-on stats: zero then capture start of generate (= start of prefill).
    last_n_prefill_tokens_ = 0;
    last_prefill_ms_ = 0;
    last_decode_ms_ = 0;
    const int64_t t_gen_start_ms = verbose_now_ms();
    int64_t t_prefill_end_ms = t_gen_start_ms;
    int64_t t_prefill_build_start = verbose_ ? verbose_now_ms() : 0;
    int32_t reusable_prefix = 0;
    if (!build_prefill_graph(text_tokens, n_tokens, speaker_embd, language_id,
                             prefill_embd, trailing_text_hidden, tts_pad_embed,
                             instruct_tokens, n_instruct_tokens,
                             ref_text_tokens, n_ref_text_tokens,
                             ref_codes, n_ref_frames, &reusable_prefix)) {
        return false;
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    timing.t_prefill_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    const int32_t prefill_len = (int32_t)(prefill_embd.size() / cfg.hidden_size);
    const int32_t trailing_len = (int32_t)(trailing_text_hidden.size() / cfg.hidden_size);

    if (verbose_) {
        log_info("prefill build: %lld ms (prefill_len=%d, trailing_len=%d)",
                 (long long)(verbose_now_ms() - t_prefill_build_start), prefill_len, trailing_len);
    }

    const int32_t required_ctx = prefill_len + max_len + 8;
    if (state_.cache.n_ctx < required_ctx || state_.cache.n_ctx > std::max<int32_t>(required_ctx * 2, 512)) {
        if (verbose_) {
            log_info("init kv cache: n_ctx=%d", required_ctx);
        }
        if (!init_kv_cache(required_ctx)) {
            return false;
        }
    }
    clear_kv_cache();

    std::vector<float> hidden_out;
    std::vector<float> logits;

    // The head of the prompt is prefilled as its own chunk whenever one is
    // reusable - on a cache miss too, not only on a hit. The split has to
    // happen either way: a head computed in a batch of 46 and the same head
    // computed inside a batch of 171 are the same mathematics but not the same
    // last bits, and the first request for a voice must not sound different
    // from the ones after it. The extra graph launch costs about a
    // millisecond.
    int32_t prefix_n = (reusable_prefix > 0 && reusable_prefix < prefill_len)
                     ? reusable_prefix : 0;
    uint64_t prefix_key = 0;
    bool     prefix_hit = false;
    if (prefix_n > 0) {
        prefix_key = hash_bytes(prefill_embd.data(),
                                (size_t) prefix_n * cfg.hidden_size * sizeof(float));
        prefix_hit = prefix_kv_load(prefix_key, prefill_embd.data(), prefix_n);
    }

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    int64_t t_prefill_fwd_start = verbose_ ? verbose_now_ms() : 0;
    if (prefix_n > 0 && !prefix_hit) {
        if (!forward_prefill(prefill_embd.data(), prefix_n, 0, hidden_out, nullptr)) {
            return false;
        }
        prefix_kv_save(prefix_key, prefill_embd.data(), prefix_n);
    }
    if (!forward_prefill(prefill_embd.data() + (size_t) prefix_n * cfg.hidden_size,
                         prefill_len - prefix_n, prefix_n, hidden_out, &logits)) {
        return false;
    }
    if (verbose_) {
        log_info("prefill forward: %lld ms (%d of %d tokens from cache)",
                 (long long)(verbose_now_ms() - t_prefill_fwd_start),
                 prefix_hit ? prefix_n : 0, prefill_len);
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    timing.t_prefill_forward_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
    // QWEN3_TTS_DUMP_PREFILL=<path> writes the prefill's two outputs as raw
    // f32: the last token's hidden state, then its logits. Everything after
    // this point is autoregressive and diverges on a changed last bit, so this
    // is the last place two builds can be compared number to number. It is how
    // "did this change the maths" gets answered without listening to anything.
    if (const std::string & dump_path = qwen3_tts::env().dump_prefill; !dump_path.empty()) {
        if (FILE * f = fopen(dump_path.c_str(), "wb")) {
            fwrite(last_hidden_.data(), sizeof(float), last_hidden_.size(), f);
            fwrite(logits.data(),       sizeof(float), logits.size(),       f);
            fclose(f);
            log_info("prefill dump: %zu hidden + %zu logits -> %s",
                     last_hidden_.size(), logits.size(), dump_path.c_str());
        } else {
            log_warn("prefill dump: cannot open %s", dump_path.c_str());
        }
    }

    // prefill is complete: build_prefill_graph + forward_prefill. decode loop
    // begins next.
    t_prefill_end_ms = verbose_now_ms();
    last_n_prefill_tokens_ = prefill_len;
    last_prefill_ms_ = t_prefill_end_ms - t_gen_start_ms;
    
    output.clear();
    output.reserve(max_len * cfg.n_codebooks);
    
    int32_t n_past = prefill_len;
    std::vector<int32_t> frame_codes(cfg.n_codebooks);
    std::unordered_set<int32_t> generated_cb0_tokens;
    const int32_t suppress_start = cfg.codec_vocab_size - 1024;

    std::vector<float> probs(cfg.codec_vocab_size);

    // Below this confidence an end-of-speech token is treated as a premature one.
    constexpr float MIN_STOP_PROB     = 0.9f;
    constexpr int   MAX_STOPS_REFUSED = 3;
    int n_stops_refused = 0;

    // Truncated RVQ: only the codebooks we predict feed back into the talker.
    const int n_active_cb = (active_codebooks_ > 0 && active_codebooks_ < cfg.n_codebooks)
                          ? active_codebooks_ : cfg.n_codebooks;
    if (n_active_cb != cfg.n_codebooks) {
        log_info("codebooks: predicting %d of %d (truncated RVQ)", n_active_cb, cfg.n_codebooks);
    }

    int64_t t_decode_start = verbose_ ? verbose_now_ms() : 0;
    int64_t t_decode_last = t_decode_start;

    for (int frame = 0; frame < max_len; ++frame) {
        if (verbose_ && frame > 0 && frame % 25 == 0) {
            int64_t now = verbose_now_ms();
            log_info("decode: frame %d/%d (last 25 frames in %lld ms, total %lld ms)",
                     frame, max_len, (long long)(now - t_decode_last), (long long)(now - t_decode_start));
            t_decode_last = now;
        }
        if (is_aborted()) {
            error_msg_ = "Aborted";
            return false;
        }
        // ICL diagnostic: log top-5 cb0 logits and last_hidden_ norm for first 5 frames
        if (frame < 5 && qwen3_tts::env().dump_logits) {
            double hnorm = 0.0;
            for (int h = 0; h < cfg.hidden_size; ++h) hnorm += (double)last_hidden_[h] * last_hidden_[h];
            hnorm = std::sqrt(hnorm);
            std::vector<std::pair<float, int32_t>> sc(cfg.codec_vocab_size);
            for (int32_t i = 0; i < cfg.codec_vocab_size; ++i) sc[i] = {logits[i], i};
            std::partial_sort(sc.begin(), sc.begin() + 5, sc.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });
            std::string top5;
            char buf[64];
            for (int i = 0; i < 5; ++i) {
                snprintf(buf, sizeof(buf), " %d(%.3f)", sc[i].second, sc[i].first);
                top5 += buf;
            }
            log_info("[diag f%d] n_past=%d hnorm=%.4f hidden[0..4]=%.4f,%.4f,%.4f,%.4f,%.4f top5_cb0=%s",
                     frame, n_past, hnorm,
                     last_hidden_[0], last_hidden_[1], last_hidden_[2], last_hidden_[3], last_hidden_[4],
                     top5.c_str());
        }
        const int32_t bad_logit = first_nonfinite(logits.data(), cfg.codec_vocab_size);
        if (bad_logit >= 0) {
            error_msg_ = "talker logits are not finite at frame " + std::to_string(frame) +
                         " (first at index " + std::to_string(bad_logit) +
                         ") - the model's numbers overflowed. If this talker was converted "
                         "with --type f16, that is expected and total: see docs/known-issues.md #16.";
            log_error("%s", error_msg_.c_str());
            return false;
        }

        // Suppress tokens in [codec_vocab_size - 1024, codec_vocab_size), except codec_eos_id
        for (int32_t i = suppress_start; i < cfg.codec_vocab_size; ++i) {
            if (i != cfg.codec_eos_id) {
                logits[i] = -INFINITY;
            }
        }

        // Repetition penalty (HuggingFace style) on previously generated CB0 tokens
        if (repetition_penalty != 1.0f) {
            for (int32_t tok : generated_cb0_tokens) {
                if (tok >= 0 && tok < cfg.codec_vocab_size) {
                    if (logits[tok] > 0.0f) {
                        logits[tok] /= repetition_penalty;
                    } else {
                        logits[tok] *= repetition_penalty;
                    }
                }
            }
        }

        // The two steps above are the talker's alone; the draw itself is the
        // same one the code predictor uses.
        int32_t next_token = sample_token(logits.data(), cfg.codec_vocab_size,
                                          temperature, top_k, probs);

        // An end-of-speech drawn as a long shot cuts the last sound off, so
        // draw again without it. Greedy decoding never gets here by luck.
        // The cap keeps this from ever feeding a runaway (known-issues #37).
        if (next_token == cfg.codec_eos_id && temperature > 0.0f &&
            probs[next_token] < MIN_STOP_PROB && n_stops_refused < MAX_STOPS_REFUSED &&
            qwen3_tts::env().stop_gate) {
            ++n_stops_refused;
            probs[next_token] = 0.0f;
            std::discrete_distribution<int32_t> dist(probs.begin(), probs.end());
            next_token = dist(rng_);
        }
        
        if (next_token == cfg.codec_eos_id) {
            break;
        }
        
        frame_codes[0] = next_token;
        generated_cb0_tokens.insert(next_token);
        
#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        std::vector<int32_t> codes_1_15(15, 0);
        if (n_active_cb > 1 &&
            !predict_codes_autoregressive(last_hidden_.data(), frame_codes[0], codes_1_15, temperature, top_k)) {
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        timing.t_code_pred_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
        
        for (int cb = 1; cb < cfg.n_codebooks; ++cb) {
            frame_codes[cb] = codes_1_15[cb - 1];
        }
        
        for (int cb = 0; cb < cfg.n_codebooks; ++cb) {
            output.push_back(frame_codes[cb]);
        }

        if (frame_cb_) {
            const int32_t * frame_ptr = output.data() + output.size() - cfg.n_codebooks;
            if (!frame_cb_(frame, frame_ptr)) {
                return false;
            }
        }

#ifdef QWEN3_TTS_TIMING
        timing.n_frames = frame + 1;
#endif

        if (frame + 1 >= max_len) {
            break;
        }

        // The next step's input is this frame's sixteen codebook rows summed,
        // plus the trailing text row. The rows are gathered inside the step
        // graph - see build_step_graph - so nothing is pulled back here.
        const float * trailing_row = (frame < trailing_len)
            ? trailing_text_hidden.data() + (size_t)frame * cfg.hidden_size
            : tts_pad_embed.data();

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (!forward_step(nullptr, n_past, logits, nullptr,
                          frame_codes.data(), n_active_cb, trailing_row)) {
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        timing.t_talker_forward_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
        
        n_past++;
    }

    last_decode_ms_ = verbose_now_ms() - t_prefill_end_ms;

#ifdef QWEN3_TTS_TIMING
    timing.t_generate_total_ms = std::chrono::duration<double, std::milli>(clk::now() - t_gen_start).count();
    timing_ = nullptr;
    const auto & t = timing;
    int nf = t.n_frames;
    log_info("=== detailed generation timing (%d frames) ===", nf);
    log_info("prefill: build=%.1f ms  forward=%.1f ms (graph_build=%.1f, alloc=%.1f, compute=%.1f, io=%.1f)",
             t.t_prefill_build_ms, t.t_prefill_forward_ms,
             t.t_prefill_graph_build_ms, t.t_prefill_graph_alloc_ms,
             t.t_prefill_compute_ms, t.t_prefill_data_ms);
    log_info("talker forward: total=%.1f ms (%.1f/frame)  build=%.1f  alloc=%.1f  compute=%.1f  io=%.1f",
             t.t_talker_forward_ms, nf > 0 ? t.t_talker_forward_ms / nf : 0.0,
             t.t_talker_graph_build_ms, t.t_talker_graph_alloc_ms,
             t.t_talker_compute_ms, t.t_talker_data_ms);
    log_info("code predictor backend: %s%s%s",
             use_coreml_code_predictor_ ? "CoreML (CPU+NE)" : "GGML",
             (use_coreml_code_predictor_ && !coreml_code_predictor_path_.empty()) ? " model=" : "",
             (use_coreml_code_predictor_ && !coreml_code_predictor_path_.empty()) ? coreml_code_predictor_path_.c_str() : "");
    log_info("code predictor: total=%.1f ms (%.1f/frame)  init=%.1f  prefill=%.1f  steps=%.1f",
             t.t_code_pred_ms, nf > 0 ? t.t_code_pred_ms / nf : 0.0,
             t.t_code_pred_init_ms, t.t_code_pred_prefill_ms, t.t_code_pred_steps_ms);
    log_info("code predictor inner: build=%.1f  alloc=%.1f  compute=%.1f  io=%.1f  coreml=%.1f",
             t.t_code_pred_graph_build_ms, t.t_code_pred_graph_alloc_ms,
             t.t_code_pred_compute_ms, t.t_code_pred_data_ms, t.t_code_pred_coreml_ms);
    double accounted = t.t_prefill_build_ms + t.t_prefill_forward_ms + t.t_talker_forward_ms + t.t_code_pred_ms + t.t_embed_lookup_ms;
    log_info("embed lookups=%.1f ms (%.1f/frame)  other/overhead=%.1f ms",
             t.t_embed_lookup_ms, nf > 0 ? t.t_embed_lookup_ms / nf : 0.0,
             t.t_generate_total_ms - accounted);
    if (nf > 0) {
        log_info("total generate=%.1f ms  throughput=%.1f ms/frame (%.1f frames/s)",
                 t.t_generate_total_ms, t.t_generate_total_ms / nf,
                 1000.0 * nf / t.t_generate_total_ms);
    } else {
        log_info("total generate=%.1f ms", t.t_generate_total_ms);
    }
#endif

    op_profiler_report("generate");

    return true;
}

bool TTSTransformer::forward(const int32_t * tokens, int32_t n_tokens, int32_t n_past,
                              std::vector<float> & output) {
    return forward_text(tokens, n_tokens, nullptr, n_past, output);
}

bool TTSTransformer::forward_with_audio(const int32_t * tokens, int32_t n_tokens,
                                         const float * audio_embd, int32_t n_audio,
                                         int32_t audio_start_pos, int32_t n_past,
                                         std::vector<float> & output) {
    (void)audio_embd;
    (void)n_audio;
    (void)audio_start_pos;
    return forward_text(tokens, n_tokens, nullptr, n_past, output);
}

void free_transformer_model(tts_transformer_model & model) {
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    model.tensors.clear();
    model.layers.clear();
    model.code_pred_layers.clear();
    model.code_pred_embd.clear();
    model.code_pred_head.clear();
    model.text_embd = nullptr;
    model.text_proj_fc1 = nullptr;
    model.text_proj_fc1_bias = nullptr;
    model.text_proj_fc2 = nullptr;
    model.text_proj_fc2_bias = nullptr;
    model.codec_embd = nullptr;
    model.output_norm = nullptr;
    model.codec_head = nullptr;
    model.code_pred_output_norm = nullptr;
    model.mtp_proj_weight = nullptr;
    model.mtp_proj_bias = nullptr;
}

void free_tts_kv_cache(tts_kv_cache & cache) {
    if (cache.buffer) {
        ggml_backend_buffer_free(cache.buffer);
        cache.buffer = nullptr;
    }
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    cache.k_cache.clear();
    cache.v_cache.clear();
    cache.n_ctx = 0;
    cache.n_used = 0;
}

void TTSTransformer::set_abort_callback(ggml_abort_callback callback, void * data) {
    abort_cb_ = callback;
    abort_data_ = data;
    if (state_.backend_cpu) {
        ggml_backend_cpu_set_abort_callback(state_.backend_cpu, callback, data);
    }
}

bool TTSTransformer::is_aborted() const {
    return abort_cb_ && abort_cb_(abort_data_);
}

bool TTSTransformer::get_codec_embedding(int32_t token_id, std::vector<float> & output) {
    if (!model_.codec_embd) {
        error_msg_ = "Model not loaded";
        return false;
    }
    output.resize(model_.config.hidden_size);
    return lookup_single_embedding_row(model_.codec_embd, token_id, output.data());
}

} // namespace qwen3_tts
