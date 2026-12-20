// The tiny random model tests/parallel runs at several ranks, shared by
// test_parallel.cpp and test_pipeline.cpp.

#ifndef MINILLM_TESTS_PARALLEL_TINY_MODEL_H
#define MINILLM_TESTS_PARALLEL_TINY_MODEL_H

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

/// 4 query heads in 2 groups, every row a whole number of Q8_0 blocks so
/// that every format applies: hidden 64, intermediate 128, head_dim 32;
/// `layers` decoder layers (2 unless a pipeline test needs more stages).
inline ModelConfig tiny_config(bool tied = true, std::int64_t layers = 2) {
  ModelConfig c;
  c.vocab_size = 40;
  c.hidden_size = 64;
  c.intermediate_size = 128;
  c.num_hidden_layers = layers;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 32;
  c.max_position_embeddings = 32;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = tied;
  c.model_type = "llama";
  return c;
}

/// Random weights for `c`, rounded to bf16 so that every format can hold
/// them: norms near 1, linear weights scaled by 1/sqrt(fan_in).
inline Weights tiny_weights(const ModelConfig& c, std::uint64_t seed = 7) {
  const std::int64_t h = c.hidden_size;
  std::vector<std::pair<std::string, Shape>> shapes;
  shapes.emplace_back("model.embed_tokens.weight", Shape{c.vocab_size, h});
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    shapes.emplace_back(p + "input_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "self_attn.q_proj.weight", Shape{c.q_dim(), h});
    shapes.emplace_back(p + "self_attn.k_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.v_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.o_proj.weight", Shape{h, c.q_dim()});
    shapes.emplace_back(p + "post_attention_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "mlp.gate_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.up_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.down_proj.weight", Shape{h, c.intermediate_size});
  }
  shapes.emplace_back("model.norm.weight", Shape{h});
  if (!c.tie_word_embeddings) shapes.emplace_back("lm_head.weight", Shape{c.vocab_size, h});

  Weights w;
  for (const auto& [name, shape] : shapes) {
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
    w.insert(name, convert_to_f32(convert_to_bf16(t)));
  }
  return w;
}

}  // namespace minillm::test

#endif  // MINILLM_TESTS_PARALLEL_TINY_MODEL_H
