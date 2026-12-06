// A tiny random Llama model, built in memory: the checkpoint-free model the
// model, speculative and paged-KV suites run their contracts on.
//
// Header-only, like random.h. Every generator takes an explicit seed.

#ifndef MINILLM_TESTS_COMMON_TINY_MODEL_H
#define MINILLM_TESTS_COMMON_TINY_MODEL_H

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/random.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/tensor.h"

namespace minillm::test {

/// Every dimension distinct, so a shape in an error message names one kind of
/// tensor; GQA (2 query heads per KV head) and head_dim * n_heads != hidden,
/// so neither can be assumed by accident.
inline ModelConfig tiny_config() {
  ModelConfig c;
  c.vocab_size = 40;
  c.hidden_size = 12;
  c.intermediate_size = 20;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 4;
  c.max_position_embeddings = 32;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = true;
  c.model_type = "llama";
  return c;
}

/// Every tensor loader.h lists for `c`, with its shape, in loader.h order.
inline std::vector<std::pair<std::string, Shape>> tensor_shapes(const ModelConfig& c) {
  const std::int64_t h = c.hidden_size;
  const std::int64_t inter = c.intermediate_size;
  std::vector<std::pair<std::string, Shape>> out;
  out.emplace_back("model.embed_tokens.weight", Shape{c.vocab_size, h});
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    out.emplace_back(p + "input_layernorm.weight", Shape{h});
    out.emplace_back(p + "self_attn.q_proj.weight", Shape{c.q_dim(), h});
    out.emplace_back(p + "self_attn.k_proj.weight", Shape{c.kv_dim(), h});
    out.emplace_back(p + "self_attn.v_proj.weight", Shape{c.kv_dim(), h});
    out.emplace_back(p + "self_attn.o_proj.weight", Shape{h, c.q_dim()});
    out.emplace_back(p + "post_attention_layernorm.weight", Shape{h});
    out.emplace_back(p + "mlp.gate_proj.weight", Shape{inter, h});
    out.emplace_back(p + "mlp.up_proj.weight", Shape{inter, h});
    out.emplace_back(p + "mlp.down_proj.weight", Shape{h, inter});
  }
  out.emplace_back("model.norm.weight", Shape{h});
  if (!c.tie_word_embeddings) out.emplace_back("lm_head.weight", Shape{c.vocab_size, h});
  return out;
}

/// Random weights for `c`: norm weights near 1 as in a real checkpoint, linear
/// weights scaled by 1/sqrt(fan_in) so activations stay O(1) through the layers.
inline Weights random_weights(const ModelConfig& c, std::uint64_t seed = 1) {
  Weights w;
  for (const auto& [name, shape] : tensor_shapes(c)) {
    ++seed;
    if (shape.ndim() == 1) {
      w.insert(name, random_tensor_uniform(shape, seed, 0.8f, 1.2f));
      continue;
    }
    Tensor t = random_tensor(shape, seed);
    if (name != "model.embed_tokens.weight") {
      const float scale = 1.0f / std::sqrt(static_cast<float>(shape[1]));
      for (std::int64_t i = 0; i < t.numel(); ++i) t.f32()[i] *= scale;
    }
    w.insert(name, std::move(t));
  }
  return w;
}

}  // namespace minillm::test

#endif  // MINILLM_TESTS_COMMON_TINY_MODEL_H
