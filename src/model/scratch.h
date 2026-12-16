// Model scratch — the buffers one forward pass works in. Private to src/model/.
//
// Every buffer a pass needs comes from one Arena that the Model sizes once,
// in its constructor, for the worst case: a prefill of max_seq_len tokens.
// forward() rewinds the arena and carves these buffers again for its own n,
// so a pass never touches the heap and nothing is ever resized.
//
// scratch_bytes() and carve() must describe the same buffers in the same
// order. tests/model/test_model.cpp holds them to it: an arena of exactly
// scratch_bytes(cfg, n) bytes must fit carve(cfg, n) with Arena::peak() equal
// to its capacity, not a byte to spare and not a byte short.
//
// Header-only so the test can include it without a build-file change.

#ifndef MINILLM_SRC_MODEL_SCRATCH_H
#define MINILLM_SRC_MODEL_SCRATCH_H

#include <cstddef>
#include <cstdint>

#include "minillm/config.h"
#include "minillm/runtime.h"
#include "minillm/tensor.h"

namespace minillm::model_detail {

/// Alignment the arena gives every buffer below: allocate_array and tensor()
/// both ask for 64 bytes, and the arena's block is page-aligned, so the
/// padding before each buffer depends only on the sizes before it.
inline constexpr std::size_t kScratchAlign = 64;

/// The widths a pass works at. A single-process model's are the config's; a
/// tensor-parallel rank's are its shard's (src/model/model.cpp), except
/// `hidden` and `vocab`, which every rank holds in full.
struct ScratchDims {
  std::int64_t hidden = 0;
  std::int64_t q_heads = 0;      ///< query heads this rank computes
  std::int64_t head_dim = 0;
  std::int64_t ffn = 0;          ///< intermediate features this rank computes
  std::int64_t vocab = 0;        ///< the whole vocabulary
  std::int64_t vocab_shard = 0;  ///< LM head rows this rank computes; == vocab without TP

  static ScratchDims of(const ModelConfig& cfg) {
    return {cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim,
            cfg.intermediate_size, cfg.vocab_size, cfg.vocab_size};
  }
};

/// The per-pass buffers for n tokens. All are views into the arena, valid
/// until its next reset().
struct Scratch {
  std::int64_t* positions;  ///< [n] absolute positions start_pos + t
  Tensor h;                 ///< [n, hidden] the residual stream
  Tensor x;                 ///< [n, hidden] a block's normed input, then its output
  Tensor q;                 ///< [n, q_heads, head_dim] queries, RoPE'd in place
  Tensor attn;              ///< [n, q_heads, head_dim] attention output
  Tensor gate;              ///< [n, ffn] gate_proj, then silu(gate) * up
  Tensor up;                ///< [n, ffn] up_proj
  Tensor logits;            ///< [1, vocab] the last token's logits
  /// [1, vocab_shard] this rank's LM head rows' logits; the same view as
  /// `logits` when vocab_shard == vocab, so a single-process pass carves
  /// nothing extra.
  Tensor logits_shard;
};

/// Bytes an arena needs to carve() a Scratch for n tokens, padding included.
inline std::size_t scratch_bytes(const ScratchDims& d, std::int64_t n) {
  const auto floats = [](std::int64_t count) { return static_cast<std::size_t>(count) * sizeof(float); };
  const std::size_t sizes[] = {
      static_cast<std::size_t>(n) * sizeof(std::int64_t),     // positions
      floats(n * d.hidden),                                   // h
      floats(n * d.hidden),                                   // x
      floats(n * d.q_heads * d.head_dim),                     // q
      floats(n * d.q_heads * d.head_dim),                     // attn
      floats(n * d.ffn),                                      // gate
      floats(n * d.ffn),                                      // up
      floats(d.vocab),                                        // logits
      d.vocab_shard == d.vocab ? 0 : floats(d.vocab_shard),  // logits_shard
  };
  std::size_t used = 0;
  for (const std::size_t size : sizes) {
    if (size == 0) continue;
    used = (used + kScratchAlign - 1) / kScratchAlign * kScratchAlign + size;
  }
  return used;
}

/// Carves the buffers for n tokens out of `arena`, in scratch_bytes() order.
inline Scratch carve(Arena& arena, const ScratchDims& d, std::int64_t n) {
  Scratch s;
  s.positions = arena.allocate_array<std::int64_t>(static_cast<std::size_t>(n));
  s.h = arena.tensor(Shape{n, d.hidden});
  s.x = arena.tensor(Shape{n, d.hidden});
  s.q = arena.tensor(Shape{n, d.q_heads, d.head_dim});
  s.attn = arena.tensor(Shape{n, d.q_heads, d.head_dim});
  s.gate = arena.tensor(Shape{n, d.ffn});
  s.up = arena.tensor(Shape{n, d.ffn});
  s.logits = arena.tensor(Shape{1, d.vocab});
  s.logits_shard = d.vocab_shard == d.vocab ? s.logits : arena.tensor(Shape{1, d.vocab_shard});
  return s;
}

/// The single-process model's scratch.
inline std::size_t scratch_bytes(const ModelConfig& cfg, std::int64_t n) {
  return scratch_bytes(ScratchDims::of(cfg), n);
}
inline Scratch carve(Arena& arena, const ModelConfig& cfg, std::int64_t n) {
  return carve(arena, ScratchDims::of(cfg), n);
}

}  // namespace minillm::model_detail

#endif  // MINILLM_SRC_MODEL_SCRATCH_H
