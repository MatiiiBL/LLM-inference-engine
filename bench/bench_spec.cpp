// minillm speculative-decoding benchmark — owned by the speculative-decoding
// workflow.
//
// What it will measure (design/spec-decoding-and-paged-kv.md §5), on the
// release preset only, in short runs (the machine is shared: nice -n 19,
// --threads 1 or 2, interleaved min-of-N, ratios against plain decoding
// measured in the same rounds):
//   * decode tokens/s, plain vs speculative, for each drafter: a Q8_0 copy of
//     the target (DraftModel) and prompt lookup (NgramDraft)
//   * acceptance rate, tokens per target pass and the per-depth acceptance,
//     against the draft length k
//   * peak RSS with and without a draft model loaded
// and print one machine-readable line per measurement, as minillm_bench does:
//
//   BENCH {"name":"spec.decode.q8_0.k4","threads":1,"value":1.31,"unit":"x",...}

#include <cstdio>

int main() {
  std::fprintf(stderr, "minillm_bench_spec: not implemented yet (speculative workflow)\n");
  return 0;
}
