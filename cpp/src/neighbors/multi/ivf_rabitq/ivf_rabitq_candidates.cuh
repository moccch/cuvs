/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_rabitq_common.cuh"
#include "ivf_rabitq_index_access.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

namespace candidate_kernels {

/** Threads of a thread block of the union and the selection kernels. */
inline constexpr int kBlockThreads = 1024;
/** Warps of such a thread block. */
inline constexpr int kBlockWarps = kBlockThreads / 32;
/** Upper bound of the static shared memory of the union kernel, in bytes. */
inline constexpr size_t kUnionStaticBytes = size_t{1} << 10;
/** Upper bound of the static shared memory of the selection kernel, in bytes. */
inline constexpr size_t kSelectStaticBytes = size_t{16} << 10;
/** Scores of a query whose keys `select_candidates_kernel` keeps in shared memory. */
inline constexpr int64_t kMaxCachedKeys = int64_t{1} << 14;
static_assert(kMaxCachedKeys * sizeof(uint32_t) + kSelectStaticBytes <= kMinSharedMemoryPerBlock);

/**
 * Exclusive prefix sum of one value per thread over a thread block of `kBlockThreads` threads.
 * Returns the sum of the values of the threads before the caller and sets `total` to the sum of
 * all values. `scratch` is `2 * kBlockWarps + 1` words of shared memory.
 */
__device__ inline auto block_exclusive_scan(uint32_t value, uint32_t* scratch, uint32_t& total)
  -> uint32_t
{
  const int warp           = static_cast<int>(threadIdx.x) / 32;
  const int lane           = static_cast<int>(threadIdx.x) % 32;
  const uint32_t inclusive = warp_inclusive_scan(value, lane);
  if (lane == 31) { scratch[warp] = inclusive; }
  __syncthreads();
  if (warp == 0) {
    const uint32_t warp_total     = scratch[lane];
    const uint32_t warp_inclusive = warp_inclusive_scan(warp_total, lane);
    scratch[kBlockWarps + lane]   = warp_inclusive - warp_total;
    if (lane == 31) { scratch[2 * kBlockWarps] = warp_inclusive; }
  }
  __syncthreads();
  total = scratch[2 * kBlockWarps];
  return scratch[kBlockWarps + warp] + inclusive - value;
}

/**
 * The candidates of one query per thread block: the documents of the posting lists of the anchors
 * that the tokens of the query probe, each document once and in ascending order, cut after
 * `max_candidates`.
 *
 * The documents are the bits of a set, in shared memory when `doc_sets` is null and in row `query`
 * of `doc_sets` otherwise. The warps take the probed anchors in turn and set the bits of their
 * posting lists. Every thread then counts the bits of its share of the words, and after a prefix
 * sum of the counts writes its documents at their positions.
 */
RAFT_KERNEL __launch_bounds__(kBlockThreads)
  candidate_union_kernel(const uint32_t* __restrict__ probes,  // [n_blocks, block_slots]
                         int block_slots,
                         const int64_t* __restrict__ query_blocks,  // [n_queries + 1]
                         const int64_t* __restrict__ list_offsets,  // [n_lists + 1]
                         const uint32_t* __restrict__ list_docs,
                         int64_t n_doc_words,
                         uint32_t* doc_sets,  // [n_queries, n_doc_words] or null
                         int64_t max_candidates,
                         uint32_t* __restrict__ candidates,  // [n_queries, max_candidates]
                         uint32_t* __restrict__ counts,      // [n_queries]
                         uint32_t* n_cut_queries)            // one counter, or null
{
  extern __shared__ uint32_t shared_doc_bits[];
  __shared__ uint32_t scan_scratch[2 * kBlockWarps + 1];
  static_assert(sizeof(scan_scratch) <= kUnionStaticBytes);
  uint32_t* doc_bits  = doc_sets == nullptr ? shared_doc_bits : doc_sets + blockIdx.x * n_doc_words;
  const int tid       = static_cast<int>(threadIdx.x);
  const int warp      = tid / 32;
  const int lane      = tid % 32;
  const int64_t query = blockIdx.x;

  const uint32_t* query_probes = probes + query_blocks[query] * block_slots;
  const int n_slots = static_cast<int>(query_blocks[query + 1] - query_blocks[query]) * block_slots;

  for (int64_t word = tid; word < n_doc_words; word += kBlockThreads) {
    doc_bits[word] = 0;
  }
  __syncthreads();
  for (int slot = warp; slot < n_slots; slot += kBlockWarps) {
    const uint32_t anchor = query_probes[slot];
    if (anchor == kNoAnchor) { continue; }
    // An anchor that several tokens probe is taken at its first slot.
    bool repeated = false;
    for (int before = lane; before < slot; before += 32) {
      repeated = repeated || query_probes[before] == anchor;
    }
    if (__any_sync(0xffffffffu, repeated)) { continue; }
    const int64_t end = list_offsets[anchor + 1];
    for (int64_t i = list_offsets[anchor] + lane; i < end; i += 32) {
      const uint32_t doc = list_docs[i];
      atomicOr(&doc_bits[doc / 32], 1u << (doc % 32));
    }
  }
  __syncthreads();

  const int64_t words_per_thread =
    (n_doc_words + kBlockThreads - 1) / static_cast<int64_t>(kBlockThreads);
  const int64_t word_begin = min(n_doc_words, tid * words_per_thread);
  const int64_t word_end   = min(n_doc_words, word_begin + words_per_thread);
  uint32_t n_mine          = 0;
  for (int64_t word = word_begin; word < word_end; word++) {
    n_mine += __popc(doc_bits[word]);
  }
  uint32_t total      = 0;
  int64_t position    = block_exclusive_scan(n_mine, scan_scratch, total);
  uint32_t* query_out = candidates + query * max_candidates;
  for (int64_t word = word_begin; word < word_end && position < max_candidates; word++) {
    uint32_t bits = doc_bits[word];
    while (bits != 0 && position < max_candidates) {
      query_out[position++] = static_cast<uint32_t>(32 * word) + (__ffs(bits) - 1);
      bits &= bits - 1;
    }
  }
  if (tid == 0) {
    counts[query] = static_cast<uint32_t>(min(static_cast<int64_t>(total), max_candidates));
    if (static_cast<int64_t>(total) > max_candidates && n_cut_queries != nullptr) {
      atomicAdd(n_cut_queries, 1u);
    }
  }
}

/** Warps of a thread block of `candidate_scores_kernel`. */
inline constexpr int kScoreWarps = 32;
/** Anchors of one window of the anchors of a tile: 32 quads. */
inline constexpr int kWindowLabels = 128;
/** Hits a warp collects before it reads their score rows. */
inline constexpr int kHitCapacity = 768;
/** The same for a device whose thread blocks have too little shared memory for `kHitCapacity`. */
inline constexpr int kSmallHitCapacity = 448;
/** Queries the grid works on at a time, so that their score rows stay in the cache. */
inline constexpr int kScoreQueriesAtATime = 32;
/** Four scores of -128. */
inline constexpr uint32_t kLowestScores = 0x80808080u;
/** Words of the largest scores of the documents of every warp: `[kScoreWarps, 2, 32, 4]`. */
inline constexpr int kScoreMaximaWords = kScoreWarps * 2 * 32 * 4;
/**
 * Words of the state of the steps (see `candidate_scores_kernel`): the step taken, the step
 * ready, the query of each copy of the marks, and the step of every warp.
 */
inline constexpr int kScoreStepWords = 4 + kScoreWarps;
/**
 * Words of shared memory of a thread block next to its two copies of the marks: the largest
 * scores, the hit ranges `[kScoreWarps, 2, 32]`, the hits `[kScoreWarps, hit_capacity]` and the
 * state of the steps.
 */
constexpr auto score_shared_words(int hit_capacity) -> int
{
  return kScoreMaximaWords + kScoreWarps * (2 * 32 + hit_capacity) + kScoreStepWords;
}
// `score_candidates` gives the kernel the shared memory of a set of `max_shared_set_docs`.
static_assert(score_shared_words(kSmallHitCapacity) * sizeof(uint32_t) <=
              kMinSharedMemoryPerBlock - kUnionStaticBytes);

/**
 * Loads 16 bytes that the kernel reads only once, bypassing the first-level cache. That leaves
 * the cache to the score rows, which the warps of a multiprocessor read again and again.
 */
__device__ __forceinline__ auto load_stream_quad(const uint4* quad) -> uint4
{
#if CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  uint4 words;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w)
               : "l"(quad));
  return words;
#else
  return *quad;
#endif
}

/** Stores `value` to a word of shared memory if `condition` holds, without a branch. */
__device__ __forceinline__ void store_shared_if(uint32_t address, uint32_t value, bool condition)
{
  asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.shared.u32 [%0], %1;\n}"
               :
               : "r"(address), "r"(value), "r"(static_cast<uint32_t>(condition))
               : "memory");
}

/** The larger signed byte of two words at each of the four byte positions. */
__device__ __forceinline__ auto max_signed_bytes(uint32_t a, uint32_t b) -> uint32_t
{
  const uint32_t even = __vmaxs2(a << 8, b << 8);
  const uint32_t odd  = __vmaxs2(a, b);
  return ((even >> 8) & 0x00ff00ffu) | (odd & 0xff00ff00u);
}

/**
 * Anchor-level score of every candidate; one warp per tile of 32 candidates of a query.
 *
 * The score of a candidate is the sum over the query tokens of the largest score among the anchors
 * of the document that are marked for the query block, times the factor of the token. A token
 * whose largest score stays below its threshold counts as its floor instead: only the score rows
 * of marked anchors are read, so the true largest score may belong to an anchor that was skipped.
 *
 * Reading the anchors. The anchors of the 32 documents of a tile form one stream of quads of
 * `doc_labels`, the documents one after another. A warp reads the stream in windows of 32 quads,
 * two windows ahead, tests every anchor against the marks of the query block and appends the
 * marked ones to its hits, tagged with the rank of the document in the stream. An anchor that
 * pads a document repeats one of its anchors and changes nothing. When the hits fill up, and at
 * the end of the tile, lane pair `p` reads the score rows of the hits of the documents of ranks
 * `p` and `p + 16`, each lane one half of a row, and keeps the largest scores per document. A
 * query of several query blocks takes one pass over the tile per block.
 *
 * Sharing the work. A thread block goes through a sequence of queries, one per step. The first
 * `query_shares` thread blocks that ask get the same query, so that the score rows of few queries
 * are read at a time and stay in the cache; a thread block that finds all queries given out joins
 * one that has tiles left. The warps of a thread block take the tiles of the query of their step
 * one by one from its counter and move on to the next step on their own, without waiting for each
 * other. The marks of the query of step `s` are in copy `s % 2` in shared memory when they fit
 * `slot_words`; the first warp to reach a step loads them once no warp is two steps behind.
 *
 * `HitCapacity` is the number of hits a warp collects before it reads their score rows.
 */
template <int HitCapacity>
RAFT_KERNEL __launch_bounds__(kScoreWarps * 32, 1) candidate_scores_kernel(
  const uint32_t* __restrict__ candidates,  // [n_queries, max_candidates]
  const uint32_t* __restrict__ counts,      // [n_queries]
  int64_t max_candidates,
  const int64_t* __restrict__ doc_label_offsets,  // [n_docs + 1]
  const uint32_t* __restrict__ doc_labels,        // quads per document, aligned to 16 bytes
  const int64_t* __restrict__ query_blocks,       // [n_queries + 1]
  const int8_t* __restrict__ scores,              // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  const uint32_t* __restrict__ marks,             // [n_blocks, n_anchor_rows / 32]
  int64_t n_anchor_rows,
  const int8_t* __restrict__ thresholds,  // [n_blocks, kQueryBlockTokens]
  const int8_t* __restrict__ floors,      // [n_blocks, kQueryBlockTokens]
  const float* __restrict__ factors,      // [n_blocks, kQueryBlockTokens]
  int64_t slot_words,
  int64_t n_queries,
  int64_t query_shares,
  uint32_t* __restrict__ tile_counters,  // [n_queries + 1]; the last counts the queries given out
  float* __restrict__ candidate_scores)  // [n_queries, max_candidates]
{
#if !CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  return;
#else
  extern __shared__ __align__(16) uint32_t shared_words[];
  constexpr uint32_t kFull   = 0xffffffffu;
  constexpr int kSharedWords = score_shared_words(HitCapacity);
  const int tid              = static_cast<int>(threadIdx.x);
  const int warp             = tid / 32;
  const int lane             = tid % 32;
  const int pair             = lane / 2;
  const int half             = lane % 2;
  uint4* maxima              = reinterpret_cast<uint4*>(shared_words) + warp * 64;  // [2, 32]
  uint32_t* ranges           = shared_words + kScoreMaximaWords + warp * 64;        // begin, end
  uint32_t* hits   = shared_words + kScoreMaximaWords + kScoreWarps * 64 + warp * HitCapacity;
  auto* step_taken = reinterpret_cast<int*>(shared_words + kSharedWords - kScoreStepWords);
  volatile int* step_ready = step_taken + 1;
  volatile int* slot_query = step_taken + 2;               // [2]
  volatile int* warp_steps = step_taken + 4;               // [kScoreWarps]
  uint32_t* slots          = shared_words + kSharedWords;  // [2, slot_words]
  const auto* label_quads  = reinterpret_cast<const uint4*>(doc_labels);
  const auto hits_address  = static_cast<uint32_t>(__cvta_generic_to_shared(hits));

  const int64_t n_mark_words = n_anchor_rows / 32;
  const uint32_t lanes_up_to = kFull >> (31 - lane);
  const uint32_t lanes_below = lanes_up_to >> 1;
  const uint4 lowest      = make_uint4(kLowestScores, kLowestScores, kLowestScores, kLowestScores);
  uint32_t* query_counter = tile_counters + n_queries;
  auto n_query_tiles      = [&](int64_t query) {
    return static_cast<uint32_t>((min(static_cast<int64_t>(counts[query]), max_candidates) + 31) /
                                 32);
  };

  if (tid == 0) {
    *step_taken = -1;
    *step_ready = -1;
  }
  if (tid < kScoreWarps) { warp_steps[tid] = 0; }
  __syncthreads();

  for (int step = 0;; step++) {
    int first_at_step = 0;
    if (lane == 0) {
      warp_steps[warp] = step;
      first_at_step    = atomicCAS(step_taken, step - 1, step) == step - 1;
    }
    if (__shfl_sync(kFull, first_at_step, 0)) {
      // This step overwrites the copy of the marks of two steps ago: wait until no warp uses it.
      for (;;) {
        const int at = lane < kScoreWarps ? warp_steps[lane] : step;
        if (__reduce_min_sync(kFull, at) >= step - 1) { break; }
      }
      uint32_t ticket = 0;
      if (lane == 0) { ticket = atomicAdd(query_counter, 1u); }
      ticket       = __shfl_sync(kFull, ticket, 0);
      int64_t next = -1;
      if (ticket < n_queries * query_shares) {
        next = ticket / query_shares;
      } else {
        const int64_t start = (static_cast<int64_t>(blockIdx.x) * 32) % n_queries;
        for (int64_t i = 0; i < n_queries && next < 0; i += 32) {
          const int64_t query = (start + i + lane) % n_queries;
          const bool has_tiles =
            i + lane < n_queries && tile_counters[query] < n_query_tiles(query);
          const uint32_t votes = __ballot_sync(kFull, has_tiles);
          if (votes != 0) { next = (start + i + __ffs(votes) - 1) % n_queries; }
        }
      }
      if (next >= 0) {
        const int64_t n_words = (query_blocks[next + 1] - query_blocks[next]) * n_mark_words;
        if (n_words <= slot_words) {
          const uint32_t* from = marks + query_blocks[next] * n_mark_words;
          uint32_t* slot       = slots + (step % 2) * slot_words;
          for (int64_t i = lane; i < n_words; i += 32) {
            slot[i] = from[i];
          }
        }
      }
      if (lane == 0) {
        slot_query[step % 2] = static_cast<int>(next);
        __threadfence_block();
        *step_ready = step;
      }
    }
    while (*step_ready < step) {}
    const int64_t query = slot_query[step % 2];
    if (query < 0) { break; }

    const int64_t count              = min(static_cast<int64_t>(counts[query]), max_candidates);
    const uint32_t n_tiles           = n_query_tiles(query);
    const uint32_t* query_candidates = candidates + query * max_candidates;
    float* query_scores              = candidate_scores + query * max_candidates;
    const int64_t first_block        = query_blocks[query];
    const auto n_blocks              = static_cast<int>(query_blocks[query + 1] - first_block);
    const auto score_tiles           = [&](const uint32_t* query_marks) {
      for (;;) {
        uint32_t tile = 0;
        if (lane == 0) { tile = atomicAdd(tile_counters + query, 1u); }
        tile = __shfl_sync(kFull, tile, 0);
        if (tile >= n_tiles) { break; }

        const int64_t index = 32 * static_cast<int64_t>(tile) + lane;
        int64_t label_begin = 0;
        uint32_t n_labels   = 0;
        if (index < count) {
          const uint32_t doc = query_candidates[index];
          label_begin        = doc_label_offsets[doc];
          n_labels           = static_cast<uint32_t>(doc_label_offsets[doc + 1] - label_begin);
        }
        // Lane `l` owns the quads `[quad_begin, quad_end)` of the stream.
        const uint32_t n_quads      = n_labels / 4;
        const uint32_t quad_end     = warp_inclusive_scan(n_quads, lane);
        const uint32_t quad_begin   = quad_end - n_quads;
        const uint32_t total_quads  = __shfl_sync(kFull, quad_end, 31);
        const uint32_t stream_begin = n_quads > 0 ? quad_begin : kFull;
        // Quad `i` of the stream is quad `quad_origin + i` of `doc_labels`.
        const int64_t quad_origin = label_begin / 4 - quad_begin;
        // The documents with anchors have ranks in stream order, the others follow; lane `r` holds
        // the stream range of the document of rank `r`.
        const uint32_t in_stream = __ballot_sync(kFull, n_quads > 0);
        const int n_in_stream    = __popc(in_stream);
        const bool with_anchors  = lane < n_in_stream;
        const uint32_t ranked    = __fns(with_anchors ? in_stream : ~in_stream,
                                      0,
                                      with_anchors ? lane + 1 : lane - n_in_stream + 1);
        const int64_t rank_origin = __shfl_sync(kFull, quad_origin, ranked);

        uint32_t fill      = 0;
        uint32_t n_started = 0;
        float totals[2]    = {0.0f, 0.0f};

        // Lane `l` gets the quad `window_begin + l` of the stream and the rank of its document;
        // `valid` is all ones, or zero past the end of the stream.
        auto load_window =
          [&](uint32_t window_begin, uint32_t (&labels)[4], uint32_t& owner, uint32_t& valid) {
            const uint32_t offset = stream_begin - window_begin;
            const uint32_t starts = __reduce_or_sync(kFull, offset < 32 ? 1u << offset : 0u);
            owner                 = (n_started + __popc(starts & lanes_up_to) - 1) & 31u;
            n_started += __popc(starts);
            const int64_t origin = __shfl_sync(kFull, rank_origin, owner);
            const uint32_t quad  = window_begin + lane;
            uint4 words          = make_uint4(0, 0, 0, 0);
            valid                = 0;
            if (quad < total_quads) {
              words = load_stream_quad(label_quads + origin + quad);
              valid = kFull;
            }
            labels[0] = words.x;
            labels[1] = words.y;
            labels[2] = words.z;
            labels[3] = words.w;
          };
        // Reads the score rows of the hits and keeps the largest scores of every document.
        auto read_hit_rows = [&](const int8_t* block_scores) {
          ranges[lane]      = 0;
          ranges[32 + lane] = 0;
          __syncwarp();
          for (uint32_t i = lane; i < fill; i += 32) {
            // An owner is below 32: 255 stands for no hit before the first and after the last one.
            const uint32_t owner    = hits[i] >> 24;
            const uint32_t previous = i > 0 ? hits[i - 1] >> 24 : 255u;
            const uint32_t next     = i + 1 < fill ? hits[i + 1] >> 24 : 255u;
            if (previous != owner) { ranges[owner] = i; }
            if (next != owner) { ranges[32 + owner] = i + 1; }
          }
          __syncwarp();
#pragma unroll 1
          for (int r = 0; r < 2; r++) {
            const int owner        = pair + 16 * r;
            const uint32_t begin   = ranges[owner];
            const uint32_t n_hits  = ranges[32 + owner] - begin;
            const uint32_t n_steps = __reduce_max_sync(kFull, n_hits);
            // The even bytes of a word in the high bytes of the 16-bit lanes of `even`, the odd
            // bytes in the high bytes of the lanes of `odd`.
            uint32_t even[4] = {0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u};
            uint32_t odd[4]  = {0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u};
            for (uint32_t i = 0; i < n_steps; i += 2) {
              const uint32_t own = i + half < n_hits ? hits[begin + i + half] & 0x00ffffffu : kFull;
              const uint32_t anchors[2] = {__shfl_sync(kFull, own, lane & ~1),
                                           __shfl_sync(kFull, own, lane | 1)};
#pragma unroll
              for (int a = 0; a < 2; a++) {
                uint4 row = lowest;
                if (anchors[a] != kFull) {
                  row = reinterpret_cast<const uint4*>(
                    block_scores + static_cast<int64_t>(anchors[a]) * kQueryBlockTokens)[half];
                }
                const uint32_t words[4] = {row.x, row.y, row.z, row.w};
#pragma unroll
                for (int w = 0; w < 4; w++) {
                  even[w] = __vmaxs2(even[w], words[w] << 8);
                  odd[w]  = __vmaxs2(odd[w], words[w]);
                }
              }
            }
            uint32_t best[4];
#pragma unroll
            for (int w = 0; w < 4; w++) {
              best[w] = ((even[w] >> 8) & 0x00ff00ffu) | (odd[w] & 0xff00ff00u);
            }
            const uint4 kept      = maxima[32 * r + lane];
            maxima[32 * r + lane] = make_uint4(max_signed_bytes(kept.x, best[0]),
                                               max_signed_bytes(kept.y, best[1]),
                                               max_signed_bytes(kept.z, best[2]),
                                               max_signed_bytes(kept.w, best[3]));
          }
          fill = 0;
          __syncwarp();
        };

#pragma unroll 1
        for (int b = 0; b < n_blocks; b++) {
          const int64_t block         = first_block + b;
          const uint32_t* block_marks = query_marks + b * n_mark_words;
          const int8_t* block_scores  = scores + block * n_anchor_rows * kQueryBlockTokens;
          auto collect_hits = [&](const uint32_t (&labels)[4], uint32_t owner, uint32_t valid) {
            bool hit[4];
            uint32_t votes[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const uint32_t word = block_marks[labels[i] / 32] & valid;
              hit[i]              = (word >> (labels[i] % 32)) & 1u;
            }
            uint32_t position = fill;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              votes[i] = __ballot_sync(kFull, hit[i]);
              position += __popc(votes[i] & lanes_below);
              fill += __popc(votes[i]);
            }
            const uint32_t tag = owner << 24;
            uint32_t address   = hits_address + 4 * position;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              store_shared_if(address, tag | labels[i], hit[i]);
              address += hit[i] ? 4u : 0u;
            }
          };
          maxima[lane]      = lowest;
          maxima[32 + lane] = lowest;
          n_started         = 0;

          uint32_t labels[2][4];
          uint32_t owners[2] = {0, 0};
          uint32_t valid[2]  = {0, 0};
#pragma unroll
          for (int w = 0; w < 2; w++) {
            if (32u * w < total_quads) { load_window(32u * w, labels[w], owners[w], valid[w]); }
          }
          for (uint32_t window = 0; window < total_quads; window += 64) {
            if (fill > HitCapacity - 2 * kWindowLabels) { read_hit_rows(block_scores); }
            collect_hits(labels[0], owners[0], valid[0]);
            if (window + 64 < total_quads) {
              load_window(window + 64, labels[0], owners[0], valid[0]);
            }
            if (window + 32 < total_quads) {
              collect_hits(labels[1], owners[1], valid[1]);
              if (window + 96 < total_quads) {
                load_window(window + 96, labels[1], owners[1], valid[1]);
              }
            }
          }
          read_hit_rows(block_scores);

          // Lane `(pair, half)` holds the tokens `16 * half ..` of the ranks `pair`, `pair + 16`.
          const int64_t first_token = block * kQueryBlockTokens + 16 * half;
          const auto* token_thresholds =
            reinterpret_cast<const uint32_t*>(thresholds + first_token);
          const auto* token_floors   = reinterpret_cast<const uint32_t*>(floors + first_token);
          const float* token_factors = factors + first_token;
#pragma unroll
          for (int r = 0; r < 2; r++) {
            const uint4 kept        = maxima[32 * r + lane];
            const uint32_t words[4] = {kept.x, kept.y, kept.z, kept.w};
            float sum               = 0;
#pragma unroll
            for (int w = 0; w < 4; w++) {
              const uint32_t word_thresholds = token_thresholds[w];
              const uint32_t word_floors     = token_floors[w];
#pragma unroll
              for (int e = 0; e < 4; e++) {
                const int value     = static_cast<int8_t>(words[w] >> (8 * e));
                const int threshold = static_cast<int8_t>(word_thresholds >> (8 * e));
                const int floor     = static_cast<int8_t>(word_floors >> (8 * e));
                sum = __fmaf_rn(static_cast<float>(value >= threshold ? value : floor),
                                token_factors[4 * w + e],
                                sum);
              }
            }
            totals[r] += sum + __shfl_xor_sync(kFull, sum, 1);
          }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const int64_t slot =
            32 * static_cast<int64_t>(tile) + __shfl_sync(kFull, ranked, pair + 16 * r);
          if (half == 0 && slot < count) { query_scores[slot] = totals[r]; }
        }
      }
    };
    // One call per location of the marks, so that the loads from the copy compile to shared
    // memory loads.
    if (n_blocks * n_mark_words <= slot_words) {
      score_tiles(slots + (step % 2) * slot_words);
    } else {
      score_tiles(marks + first_block * n_mark_words);
    }
  }
#endif
}

/**
 * Selects the `n_selected` candidates of the largest scores of one query per thread block. The
 * selected documents keep the order of the candidates; among equal scores at the cut the first
 * candidates are taken. The rest of the row is `kNoDoc`.
 *
 * The thread block keeps the ordered keys of the first `n_cached` scores in shared memory and
 * narrows a range of keys around the cut. A histogram over the bins between the smallest and the
 * largest key of the range finds the bin of the cut, which becomes the new range, until the cut
 * takes the range whole or the range is a single key. A prefix sum of per-thread counts then
 * places the selected candidates.
 */
RAFT_KERNEL __launch_bounds__(kBlockThreads) select_candidates_kernel(
  const uint32_t* __restrict__ candidates,     // [n_queries, max_candidates]
  const float* __restrict__ candidate_scores,  // [n_queries, max_candidates]
  const uint32_t* __restrict__ counts,         // [n_queries]
  int64_t max_candidates,
  int64_t n_selected,
  int64_t n_cached,
  uint32_t* __restrict__ selected)  // [n_queries, n_selected]
{
  constexpr int kBins    = 2 * kBlockThreads;
  constexpr int kBinBits = 11;
  static_assert(kBins == 1 << kBinBits);
  extern __shared__ uint32_t cached_keys[];
  __shared__ uint32_t histogram[kBins];
  __shared__ uint32_t scan_scratch[2 * kBlockWarps + 1];
  __shared__ uint32_t range_min, range_max, cut_bin, cut_above, cut_count;
  static_assert(sizeof(histogram) + sizeof(scan_scratch) + 5 * sizeof(uint32_t) <=
                kSelectStaticBytes);
  const int tid        = static_cast<int>(threadIdx.x);
  const int64_t query  = blockIdx.x;
  const int64_t count  = min(static_cast<int64_t>(counts[query]), max_candidates);
  const float* scores  = candidate_scores + query * max_candidates;
  const uint32_t* docs = candidates + query * max_candidates;
  uint32_t* out        = selected + query * n_selected;
  const int64_t n_take = min(count, n_selected);
  for (int64_t i = n_take + tid; i < n_selected; i += kBlockThreads) {
    out[i] = kNoDoc;
  }
  if (n_take == 0) { return; }

  for (int64_t i = tid; i < min(count, n_cached); i += kBlockThreads) {
    cached_keys[i] = ordered_key(scores[i]);
  }
  auto key_at = [&](int64_t i) { return i < n_cached ? cached_keys[i] : ordered_key(scores[i]); };

  // The key at the cut lies in `[lo, hi]`: every key above the range is taken and `need` keys of
  // the range, all of them if `whole`.
  uint32_t lo   = 0;
  uint32_t hi   = 0xffffffffu;
  uint32_t need = static_cast<uint32_t>(n_take);
  bool whole    = false;
  for (;;) {
    if (tid == 0) {
      range_min = 0xffffffffu;
      range_max = 0;
    }
    histogram[2 * tid]     = 0;
    histogram[2 * tid + 1] = 0;
    __syncthreads();
    uint32_t smallest = 0xffffffffu;
    uint32_t largest  = 0;
    for (int64_t i = tid; i < count; i += kBlockThreads) {
      const uint32_t key = key_at(i);
      if (key >= lo && key <= hi) {
        smallest = min(smallest, key);
        largest  = max(largest, key);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      smallest = min(smallest, __shfl_xor_sync(0xffffffffu, smallest, offset));
      largest  = max(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    if (tid % 32 == 0) {
      atomicMin(&range_min, smallest);
      atomicMax(&range_max, largest);
    }
    __syncthreads();
    lo = range_min;
    hi = range_max;
    if (lo == hi) { break; }

    // Bins of `2^shift` keys from `lo` up; thread `t` holds the bins `kBins - 1 - 2 t` and
    // `kBins - 2 - 2 t`, so that the threads in order go down the bins.
    const int shift = max(0, 32 - __clz(hi - lo) - kBinBits);
    for (int64_t i = tid; i < count; i += kBlockThreads) {
      const uint32_t key = key_at(i);
      if (key >= lo && key <= hi) { atomicAdd(&histogram[(key - lo) >> shift], 1u); }
    }
    __syncthreads();
    const uint32_t upper = histogram[kBins - 1 - 2 * tid];
    const uint32_t lower = histogram[kBins - 2 - 2 * tid];
    uint32_t total       = 0;
    const uint32_t above = block_exclusive_scan(upper + lower, scan_scratch, total);
    if (above < need && above + upper >= need) {
      cut_bin   = kBins - 1 - 2 * tid;
      cut_above = above;
      cut_count = upper;
    } else if (above + upper < need && above + upper + lower >= need) {
      cut_bin   = kBins - 2 - 2 * tid;
      cut_above = above + upper;
      cut_count = lower;
    }
    __syncthreads();
    need -= cut_above;
    lo += cut_bin << shift;
    const uint32_t last = (1u << shift) - 1;
    if (hi - lo > last) { hi = lo + last; }
    if (cut_count == need) {
      whole = true;
      break;
    }
  }

  // Every key above `lo` is taken, and the keys equal to `lo`: all of them if `whole`, else the
  // first `need`.
  const int64_t per_thread = (count + kBlockThreads - 1) / static_cast<int64_t>(kBlockThreads);
  const int64_t begin      = min(count, tid * per_thread);
  const int64_t end        = min(count, begin + per_thread);
  uint32_t n_above         = 0;
  uint32_t n_equal         = 0;
  for (int64_t i = begin; i < end; i++) {
    const uint32_t key = key_at(i);
    n_above += whole ? key >= lo : key > lo;
    n_equal += !whole && key == lo;
  }
  uint32_t total        = 0;
  uint32_t above_before = block_exclusive_scan(n_above, scan_scratch, total);
  uint32_t equal_before = block_exclusive_scan(n_equal, scan_scratch, total);
  for (int64_t i = begin; i < end; i++) {
    const uint32_t key = key_at(i);
    if (whole ? key >= lo : key > lo) {
      out[above_before + min(equal_before, need)] = docs[i];
      above_before++;
    } else if (key == lo) {
      if (equal_before < need) { out[above_before + equal_before] = docs[i]; }
      equal_before++;
    }
  }
}

/** Largest number of documents whose set fits the shared memory of the union kernel. */
inline auto max_shared_set_docs() -> int64_t
{
  return static_cast<int64_t>(max_shared_memory_per_block() - kUnionStaticBytes) * 8;
}

}  // namespace candidate_kernels

/**
 * Words of temporary memory per query that `union_posting_lists` allocates for `n_docs`
 * documents: none when the set of documents fits the shared memory of a thread block.
 */
inline auto union_scratch_words(int64_t n_docs) -> int64_t
{
  return n_docs <= candidate_kernels::max_shared_set_docs()
           ? 0
           : raft::div_rounding_up_safe<int64_t>(n_docs, 32);
}

/**
 * Collects the candidates of every query (see `candidate_union_kernel`).
 *
 * @param[in] probes `[n_blocks, block_slots]` anchors or `kNoAnchor`
 * @param[in] query_blocks `[n_queries + 1]` block range of every query
 * @param[out] candidates `[n_queries, max_candidates]`; the first `counts[query]` of a row are set
 * @param[out] counts `[n_queries]`
 * @param[in,out] n_cut_queries if not null, a counter that grows by the number of queries with
 *   more than `max_candidates` candidates
 */
inline void union_posting_lists(raft::resources const& res,
                                const uint32_t* probes,
                                int block_slots,
                                const int64_t* query_blocks,
                                const int64_t* list_offsets,
                                const uint32_t* list_docs,
                                int64_t n_docs,
                                int64_t n_queries,
                                int64_t max_candidates,
                                uint32_t* candidates,
                                uint32_t* counts,
                                uint32_t* n_cut_queries)
{
  using namespace candidate_kernels;
  if (n_queries == 0) { return; }
  auto stream               = raft::resource::get_cuda_stream(res);
  const int64_t n_doc_words = raft::div_rounding_up_safe<int64_t>(n_docs, 32);
  const bool shared_set     = union_scratch_words(n_docs) == 0;
  const size_t shared_bytes = shared_set ? static_cast<size_t>(n_doc_words) * sizeof(uint32_t) : 0;
  rmm::device_uvector<uint32_t> doc_sets(n_queries * union_scratch_words(n_docs),
                                         stream,
                                         raft::resource::get_workspace_resource_ref(res));
  launch_with_shared_memory(candidate_union_kernel, shared_bytes, [&](auto kernel) {
    kernel<<<static_cast<uint32_t>(n_queries), kBlockThreads, shared_bytes, stream.get()>>>(
      probes,
      block_slots,
      query_blocks,
      list_offsets,
      list_docs,
      n_doc_words,
      shared_set ? nullptr : doc_sets.data(),
      max_candidates,
      candidates,
      counts,
      n_cut_queries);
  });
}

/**
 * Scores the candidates of every query (see `candidate_scores_kernel`).
 *
 * @param[in] candidates `[n_queries, max_candidates]`; the first `counts[query]` of a row are set
 * @param[in] doc_labels anchors of every document in quads, aligned to 16 bytes
 * @param[in] queries anchor scores, marks, thresholds, floors and factors of the query blocks
 * @param[in] max_query_blocks largest number of query blocks of a query
 * @param[out] candidate_scores `[n_queries, max_candidates]`
 */
inline void score_candidates(raft::resources const& res,
                             const uint32_t* candidates,
                             const uint32_t* counts,
                             int64_t max_candidates,
                             const int64_t* doc_label_offsets,
                             const uint32_t* doc_labels,
                             const query_block_view& queries,
                             int64_t max_query_blocks,
                             int64_t n_queries,
                             float* candidate_scores)
{
  using namespace candidate_kernels;
  if (n_queries == 0) { return; }
  RAFT_EXPECTS(queries.n_anchor_rows < (int64_t{1} << 24),
               "too many anchors for the candidate kernel");
  RAFT_EXPECTS(n_queries < (int64_t{1} << 28), "too many queries for the candidate kernel");
  static_assert(kDocLabelGroup == 4, "the candidate kernel reads the anchors in quads");
  RAFT_EXPECTS(reinterpret_cast<uintptr_t>(doc_labels) % 16 == 0,
               "the anchors of the documents must be aligned to 16 bytes");
  // One thread block per multiprocessor, which holds the marks of two queries when they fit.
  const int64_t n_mark_words = queries.n_anchor_rows / 32;
  const int64_t block_words  = max_shared_set_docs() / 32;
  // The kernel of the largest hit capacity that fits the shared memory of the device.
  const bool large_hits   = score_shared_words(kHitCapacity) <= block_words;
  const int64_t hit_words = score_shared_words(large_hits ? kHitCapacity : kSmallHitCapacity);
  RAFT_EXPECTS(hit_words <= block_words,
               "the device has too little shared memory per thread block for the candidate scores");
  const int64_t slot_words  = 2 * max_query_blocks * n_mark_words <= block_words - hit_words
                                ? max_query_blocks * n_mark_words
                                : 0;
  const size_t shared_bytes = (hit_words + 2 * slot_words) * sizeof(uint32_t);
  auto stream               = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<uint32_t> tile_counters(
    n_queries + 1, stream, raft::resource::get_workspace_resource_ref(res));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    tile_counters.data(), 0, tile_counters.size() * sizeof(uint32_t), stream.get()));
  const int64_t n_thread_blocks = raft::getMultiProcessorCount();
  const auto launch             = [&](auto kernel) {
    launch_with_shared_memory(kernel, shared_bytes, [&](auto launched) {
      const auto grid_size = static_cast<uint32_t>(n_thread_blocks);
      launched<<<grid_size, kScoreWarps * 32, shared_bytes, stream.get()>>>(
        candidates,
        counts,
        max_candidates,
        doc_label_offsets,
        doc_labels,
        queries.query_blocks,
        queries.scores,
        queries.marks,
        queries.n_anchor_rows,
        queries.thresholds,
        queries.floors,
        queries.factors,
        slot_words,
        n_queries,
        std::max<int64_t>(1, n_thread_blocks / kScoreQueriesAtATime),
        tile_counters.data(),
        candidate_scores);
    });
  };
  if (large_hits) {
    launch(candidate_scores_kernel<kHitCapacity>);
  } else {
    launch(candidate_scores_kernel<kSmallHitCapacity>);
  }
}

/**
 * Selects the best candidates of every query (see `select_candidates_kernel`).
 *
 * @param[out] selected `[n_queries, n_selected]` documents, `kNoDoc` after the last one
 */
inline void select_candidates(raft::resources const& res,
                              const uint32_t* candidates,
                              const float* candidate_scores,
                              const uint32_t* counts,
                              int64_t max_candidates,
                              int64_t n_queries,
                              int64_t n_selected,
                              uint32_t* selected)
{
  using namespace candidate_kernels;
  if (n_queries == 0 || n_selected == 0) { return; }
  auto stream               = raft::resource::get_cuda_stream(res);
  const int64_t n_cached    = std::min(max_candidates, kMaxCachedKeys);
  const size_t shared_bytes = n_cached * sizeof(uint32_t);
  launch_with_shared_memory(select_candidates_kernel, shared_bytes, [&](auto kernel) {
    kernel<<<static_cast<uint32_t>(n_queries), kBlockThreads, shared_bytes, stream.get()>>>(
      candidates, candidate_scores, counts, max_candidates, n_selected, n_cached, selected);
  });
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
