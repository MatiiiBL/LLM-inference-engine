// minillm paged-KV-cache benchmark — owned by the paged-KV workflow.
//
// What it will measure (design/spec-decoding-and-paged-kv.md §5), on the
// release preset only, in short runs (the machine is shared: nice -n 19,
// --threads 1 or 2, interleaved min-of-N, ratios measured in the same
// rounds):
//   * KV memory for a batch of sequences with a shared prompt: contiguous
//     KVCache preallocated at max_seq_len, contiguous at exact length, paged
//     without sharing, paged with fork() / prefix caching
//   * internal fragmentation against block_size, and the sharing factor
//   * decode tokens/s on the paged cache against the model's own cache
// and print one machine-readable line per measurement, as minillm_bench does:
//
//   BENCH {"name":"paged.kv_bytes.shared","threads":1,"value":12.5,"unit":"MiB",...}

#include <cstdio>

int main() {
  std::fprintf(stderr, "minillm_bench_paged: not implemented yet (paged KV workflow)\n");
  return 0;
}
