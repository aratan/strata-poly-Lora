// src/poly/lora.hpp - llama.cpp-format LoRA adapters (GGUF) for Qwen4 (strata-poly).
//
// An adapter GGUF (general.type = adapter, adapter.type = lora) holds, for each layer and target weight,
// two F16 (or F32) tensors blk.N.<target>.weight.lora_a [n_in, rank] and .lora_b [rank, n_out].  The product of a
// lin() call gets the delta scale * B (A x) added, with scale = adapter.lora.alpha / rank * the user's factor.
// Phase 1: dense targets (ssm_out, attn_output, ffn_down_shexp).  The routed experts' ffn_down_exps tensors are
// read past and reported, not applied yet.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

struct LoraSlotWeights {
    int n_in = 0, n_out = 0, rank = 0;
    float scale = 1.0f;     ///< alpha / rank * the user's factor
    std::vector<float> a;   ///< [rank][n_in], file order (i + r * n_in)
    std::vector<float> b;   ///< [n_out][rank], file order (r + o * rank)
};

struct LoraSet {
    enum Slot { kSsmOut = 0, kAttnOut = 1, kFfnDownShexp = 2, kSlots = 3 };
    /// layers[il][slot]: the deltas that apply to that layer's target (several adapters stack).
    std::vector<std::array<std::vector<LoraSlotWeights>, kSlots>> layers;
    int tensors = 0;        ///< target pairs applied (A and B both present)
    int exps_skipped = 0;   ///< ffn_down_exps pairs left for phase 2

    static float half_to_float(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31;
        const uint32_t e = (h >> 10) & 0x1fu;
        const uint32_t m = h & 0x3ffu;
        if (e == 0) {
            if (m == 0) {
                float f;
                const uint32_t bits = s;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            }
            const float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
        uint32_t bits;
        if (e == 31)
            bits = s | 0x7f800000u | (m << 13);
        else
            bits = s | ((e - 15 + 127) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    static void to_float(const uint8_t* src, uint64_t n, uint32_t type, const std::string& name, float* dst) {
        if (type == 0) {   // F32
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return;
        }
        if (type == 1) {   // F16
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + 2 * i, sizeof(h));
                dst[i] = half_to_float(h);
            }
            return;
        }
        if (type == 30) {   // BF16
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, src + 2 * i, sizeof(b));
                const uint32_t u = (uint32_t) b << 16;
                std::memcpy(&dst[i], &u, sizeof(float));
            }
            return;
        }
        throw std::runtime_error(name + ": unsupported LoRA tensor type " + std::to_string(type) + " (" +
                                 ggml_type_name(type) + "); expected F16 or F32");
    }

    static int slot_of(const std::string& target, bool& is_exps) {
        is_exps = false;
        if (target == "ssm_out") return kSsmOut;
        if (target == "attn_output") return kAttnOut;
        if (target == "ffn_down_shexp") return kFfnDownShexp;
        if (target == "ffn_down_exps") {
            is_exps = true;
            return -1;
        }
        return -1;
    }

    /// Loads one or more --lora FILE[:SCALE] adapters for a model of n_layer layers.  Throws std::runtime_error
    /// with the file and tensor name on any unsupported or malformed input.
    static LoraSet load(const std::vector<std::pair<std::string, float>>& files, int n_layer) {
        LoraSet set;
        if (n_layer <= 0) throw std::runtime_error("--lora: model layer count is not known");
        set.layers.resize((size_t) n_layer);
        for (const auto& [path, user_scale] : files) {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (!arch || arch->s != "qwen4exp")
                throw std::runtime_error(path + ": not a qwen4exp LoRA adapter (general.architecture is '" +
                                         (arch ? arch->s : std::string("missing")) + "')");
            const strata::MetaValue* at = f.get("adapter.type");
            if (at && at->s != "lora")
                throw std::runtime_error(path + ": adapter.type is '" + at->s + "', not 'lora'");
            const strata::MetaValue* av = f.get("adapter.lora.alpha");
            const double alpha = av ? av->num() : 0.0;
            if (av && alpha <= 0.0) throw std::runtime_error(path + ": adapter.lora.alpha must be positive");

            struct Tmp {
                LoraSlotWeights w;
                bool has_a = false, has_b = false;
            };
            std::vector<std::array<Tmp, kSlots>> tmp((size_t) n_layer);
            const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;

            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("blk.", 0) != 0) continue;
                const size_t dot = t.name.find('.', 4);
                if (dot == std::string::npos) continue;
                const long il = std::strtol(t.name.c_str() + 4, nullptr, 10);
                const std::string rest = t.name.substr(dot + 1);
                bool is_a = false;
                std::string base;
                if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_a") == 0) {
                    is_a = true;
                    base = rest.substr(0, rest.size() - 7);
                } else if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_b") == 0) {
                    base = rest.substr(0, rest.size() - 7);
                } else {
                    throw std::runtime_error(path + ": unexpected LoRA tensor name '" + t.name + "'");
                }
                if (base.size() <= 7 || base.compare(base.size() - 7, 7, ".weight") != 0)
                    throw std::runtime_error(path + ": unexpected LoRA tensor name '" + t.name + "'");
                const std::string target = base.substr(0, base.size() - 7);
                bool is_exps = false;
                const int slot = slot_of(target, is_exps);
                if (is_exps) {
                    if (is_a) ++set.exps_skipped;
                    continue;
                }
                if (slot < 0)
                    throw std::runtime_error(path + ": unsupported LoRA target '" + target + "' in '" + t.name +
                                             "' (supported: ssm_out, attn_output, ffn_down_shexp)");
                if (il < 0 || il >= n_layer) continue;   // past the trunk (e.g. a draft block): not attached

                const uint32_t etype = t.type;
                const uint64_t eb = etype == 0 ? 4 : (etype == 1 || etype == 30) ? 2 : 0;
                if (eb == 0)
                    throw std::runtime_error(t.name + ": unsupported LoRA tensor type " + std::to_string(etype) + " (" +
                                             t.type_name() + "); expected F16 or F32");
                const uint64_t need = t.elements() * eb;
                if (t.offset > payload || need > payload - t.offset)
                    throw std::runtime_error(path + ": " + t.name + " is truncated");
                if (t.shape.size() != 2)
                    throw std::runtime_error(t.name + ": expected a 2-D tensor, got " + std::to_string(t.shape.size()) +
                                             " dims");
                Tmp& q = tmp[(size_t) il][(size_t) slot];
                if (is_a) {
                    if (q.has_a) throw std::runtime_error(t.name + ": duplicate lora_a");
                    if (q.has_b && q.w.rank != (int) t.shape[1])
                        throw std::runtime_error(t.name + ": lora_a rank " + std::to_string(t.shape[1]) +
                                                 " does not match lora_b rank " + std::to_string(q.w.rank));
                    q.w.n_in = (int) t.shape[0];
                    q.w.rank = (int) t.shape[1];
                    q.w.a.resize((size_t) (t.elements()));
                    to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.a.data());
                    q.has_a = true;
                } else {
                    if (q.has_b) throw std::runtime_error(t.name + ": duplicate lora_b");
                    if (q.has_a && (int) t.shape[0] != q.w.rank)
                        throw std::runtime_error(t.name + ": lora_b rank " + std::to_string(t.shape[0]) +
                                                 " does not match lora_a rank " + std::to_string(q.w.rank));
                    q.w.rank = (int) t.shape[0];
                    q.w.n_out = (int) t.shape[1];
                    q.w.b.resize((size_t) (t.elements()));
                    to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.b.data());
                    q.has_b = true;
                }
            }
            (void) user_scale;
            for (int il = 0; il < n_layer; ++il) {
                for (int s = 0; s < kSlots; ++s) {
                    Tmp& q = tmp[(size_t) il][(size_t) s];
                    if (!q.has_a && !q.has_b) continue;
                    if (!q.has_a || !q.has_b)
                        throw std::runtime_error(path + ": layer " + std::to_string(il) +
                                                 ": LoRA target has only one of lora_a / lora_b");
                    if (q.w.n_in <= 0 || q.w.n_out <= 0 || q.w.rank <= 0)
                        throw std::runtime_error(path + ": layer " + std::to_string(il) + ": bad LoRA shape");
                    q.w.scale = (float) (((alpha > 0.0 ? alpha : (double) q.w.rank) / (double) q.w.rank) *
                                         (double) user_scale);
                    set.layers[(size_t) il][(size_t) s].push_back(std::move(q.w));
                    ++set.tensors;
                }
            }
        }
        return set;
    }
};

}  // namespace strata::poly
