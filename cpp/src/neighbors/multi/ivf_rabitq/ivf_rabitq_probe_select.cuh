/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_rabitq_common.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * Rank of the threshold of a token among its scores with the sampled anchors; a search with more
 * probes uses `n_probes` (see `threshold_rank`).
 */
inline constexpr int kThresholdRank = 8;

/** Largest number of anchors probed per query token. */
inline constexpr int kMaxProbes = 256;

/** A threshold that no score reaches, for padding tokens. */
inline constexpr int8_t kUnreachableScore = 127;

/** Rank of the threshold of a token among its sampled scores for a search with `n_probes`. */
inline constexpr auto threshold_rank(int n_probes) -> int
{
  return n_probes > kThresholdRank ? n_probes : kThresholdRank;
}

/**
 * Thresholds of the tokens of one query block per thread block, from their scores with the
 * sampled anchors. The threads count the scores of every token into a histogram in shared memory;
 * one thread per token then walks its histogram down from the largest score.
 *
 * - The threshold of a token is its `rank`-th largest sampled score. With fewer samples than
 *   `rank`, every score reaches it.
 * - Its floor replaces a score below the threshold: the threshold itself, or 0 if that is
 *   negative.
 * - Its probe threshold is its `n_probes`-th largest sampled score, with `n_probes <= rank`. The
 *   `n_probes` best anchors of the token reach it, because that many sampled anchors do.
 *
 * A padding token (factor 0) gets thresholds that no score reaches and floor 0.
 */
RAFT_KERNEL __launch_bounds__(256) token_thresholds_kernel(
  const int8_t* __restrict__ sample_scores,  // [n_blocks, n_sample_rows, kQueryBlockTokens]
  int64_t n_samples,
  int64_t n_sample_rows,
  const float* __restrict__ factors,  // [n_blocks, kQueryBlockTokens]
  int rank,
  int n_probes,
  int8_t* __restrict__ thresholds,        // [n_blocks, kQueryBlockTokens]
  int8_t* __restrict__ floors,            // [n_blocks, kQueryBlockTokens]
  int8_t* __restrict__ probe_thresholds)  // [n_blocks, kQueryBlockTokens]
{
  constexpr int kBins = 256;
  __shared__ uint32_t histogram[kQueryBlockTokens][kBins];
  const int64_t block = blockIdx.x;
  const int tid       = static_cast<int>(threadIdx.x);
  for (int i = tid; i < kQueryBlockTokens * kBins; i += blockDim.x) {
    histogram[i / kBins][i % kBins] = 0;
  }
  __syncthreads();
  const int8_t* rows = sample_scores + block * n_sample_rows * kQueryBlockTokens;
  for (int64_t i = tid; i < n_samples * (kQueryBlockTokens / 4); i += blockDim.x) {
    const uint32_t word = *reinterpret_cast<const uint32_t*>(rows + 4 * i);
    const int token     = 4 * static_cast<int>(i % (kQueryBlockTokens / 4));
#pragma unroll
    for (int e = 0; e < 4; e++) {
      // A signed score `s` is counted in bin `s + 128`.
      atomicAdd(&histogram[token + e][((word >> (8 * e)) & 0xffu) ^ 0x80u], 1u);
    }
  }
  __syncthreads();
  if (tid >= kQueryBlockTokens) { return; }
  const int64_t slot = block * kQueryBlockTokens + tid;
  if (factors[slot] == 0.0f) {
    thresholds[slot]       = kUnreachableScore;
    floors[slot]           = 0;
    probe_thresholds[slot] = kUnreachableScore;
    return;
  }
  int threshold       = -128;
  int probe_threshold = -128;
  int count           = 0;
  for (int bin = kBins - 1; bin >= 0 && count < rank; bin--) {
    const auto here = static_cast<int>(histogram[tid][bin]);
    if (here == 0) { continue; }
    threshold = bin - 128;
    if (count < n_probes && count + here >= n_probes) { probe_threshold = threshold; }
    count += here;
  }
  if (count < rank) { threshold = -128; }
  thresholds[slot]       = static_cast<int8_t>(threshold);
  floors[slot]           = static_cast<int8_t>(max(0, threshold));
  probe_thresholds[slot] = static_cast<int8_t>(probe_threshold);
}

/**
 * Computes the thresholds of every token slot (see `token_thresholds_kernel`).
 *
 * @param[in] sample_scores `[n_blocks, n_sample_rows, kQueryBlockTokens]` scores with the sampled
 *   anchors, of which the first `n_samples` rows are anchors
 * @param[in] factors `[n_blocks, kQueryBlockTokens]`, 0 for a padding token
 * @param[out] thresholds `[n_blocks, kQueryBlockTokens]`
 * @param[out] floors `[n_blocks, kQueryBlockTokens]`
 * @param[out] probe_thresholds `[n_blocks, kQueryBlockTokens]`
 */
inline void compute_token_thresholds(raft::resources const& res,
                                     const int8_t* sample_scores,
                                     int64_t n_samples,
                                     int64_t n_sample_rows,
                                     const float* factors,
                                     int64_t n_blocks,
                                     int n_probes,
                                     int8_t* thresholds,
                                     int8_t* floors,
                                     int8_t* probe_thresholds)
{
  if (n_blocks == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  token_thresholds_kernel<<<static_cast<uint32_t>(n_blocks), 256, 0, stream.get()>>>(
    sample_scores,
    n_samples,
    n_sample_rows,
    factors,
    threshold_rank(n_probes),
    n_probes,
    thresholds,
    floors,
    probe_thresholds);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

namespace probe_select {

/** Warps of a thread block. */
inline constexpr int kWarps = 32;

/**
 * Shared memory of a thread block for `n_probes` probes, in bytes: the keys of every token, the
 * score a key of every token must reach, and the pending anchors of every warp.
 */
inline constexpr auto shared_bytes(int n_probes) -> size_t
{
  return sizeof(uint32_t) *
         (kQueryBlockTokens * static_cast<size_t>(n_probes) + kQueryBlockTokens / 4 + kWarps * 64);
}
static_assert(shared_bytes(kMaxProbes) <= kMinSharedMemoryPerBlock);

/** The anchor of a key. Keys order by score, then by smaller anchor id; 0 is no anchor. */
__device__ inline auto anchor_of_key(uint32_t key) -> uint32_t
{
  return key == 0 ? kNoAnchor : 0xffffffu - (key & 0xffffffu);
}

/** Number of keys above `key` in the descending `list`. */
__device__ inline auto count_above(const uint32_t* list, int size, uint32_t key) -> int
{
  int lo = 0;
  int hi = size;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (list[mid] > key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Inserts `key` into the descending `list` that the threads of a block share, dropping the
 * smallest key. The key enters below the keys above it, and every position passes the smaller of
 * its key and the new one on to the next. A position only ever grows, so the list ends as the
 * largest keys whatever the order in which the threads insert.
 */
__device__ inline void insert_key(uint32_t* list, int size, uint32_t key)
{
  for (int i = count_above(list, size, key); i < size && key != 0; i++) {
    const uint32_t old = atomicMax(list + i, key);
    key                = min(old, key);
  }
}

/** Sets bit 7 of every byte where the unsigned byte of `x` is at least the one of `y`. */
__device__ inline auto unsigned_bytes_ge(uint32_t x, uint32_t y) -> uint32_t
{
  constexpr uint32_t kHigh = 0x80808080u;
  // Bit 7 of every byte of `low` compares the low 7 bits; no borrow crosses a byte.
  const uint32_t low = (x | kHigh) - (y & ~kHigh);
  return (x & ~y) | (~(x ^ y) & low);
}

/** Collects bit 7 of the four bytes of `bytes` into the low four bits. */
__device__ inline auto high_bits(uint32_t bytes) -> uint32_t
{
  return (((bytes >> 7) & 0x01010101u) * 0x01020408u) >> 24;
}

/**
 * The probes of the tokens of one query block per thread block: for every token its `n_probes`
 * best anchors among those that reach its probe threshold, or fewer if fewer anchors do.
 *
 * Only marked anchors are read; an anchor that reaches the threshold of a token is marked. A warp
 * takes 32 words of the marks at a time, one word per lane, and collects their marked anchors. In
 * each step every lane compares the 32 scores of one anchor with the floors of the tokens. The
 * floor of a token is the score a new key must reach: its probe threshold until the token has
 * `n_probes` keys, and the score of its smallest key from then on. The thread block keeps one
 * descending list of keys per token in shared memory; few scores reach a floor, and only those
 * enter a list (see `insert_key`).
 */
RAFT_KERNEL __launch_bounds__(kWarps * 32)
  probe_select_kernel(const int8_t* __restrict__ scores,   // [n_blocks, n_anchor_rows, 32]
                      const uint32_t* __restrict__ marks,  // [n_blocks, n_anchor_rows / 32]
                      int64_t n_anchor_rows,
                      const int8_t* __restrict__ probe_thresholds,  // [n_blocks, 32]
                      const float* __restrict__ factors,            // [n_blocks, 32]
                      int n_probes,
                      uint32_t* __restrict__ probes)  // [n_blocks, 32, n_probes]
{
  constexpr int kRowWords  = kQueryBlockTokens / 4;
  constexpr uint32_t kFlip = 0x80808080u;  // signed scores become unsigned bytes of the same order
  extern __shared__ uint32_t shared[];
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  // Shared memory: keys [kQueryBlockTokens, n_probes], floors [kRowWords], pending [kWarps, 64].
  uint32_t* keys    = shared;
  uint32_t* floors  = keys + kQueryBlockTokens * n_probes;
  uint32_t* pending = floors + kRowWords + warp * 64;

  const int64_t block         = blockIdx.x;
  const int64_t n_words       = n_anchor_rows / 32;
  const uint32_t* block_marks = marks + block * n_words;
  const int8_t* block_scores  = scores + block * n_anchor_rows * kQueryBlockTokens;

  for (int i = static_cast<int>(threadIdx.x); i < kQueryBlockTokens * n_probes; i += kWarps * 32) {
    keys[i] = 0;
  }
  if (threadIdx.x < kRowWords) {
    const auto* thresholds =
      reinterpret_cast<const uint32_t*>(probe_thresholds + block * kQueryBlockTokens);
    floors[threadIdx.x] = thresholds[threadIdx.x] ^ kFlip;
  }
  __syncthreads();

  // Compares the score rows of the first `n` pending anchors with the floors, one row per lane.
  auto take_rows = [&](int n) {
    if (lane >= n) { return; }
    const uint32_t anchor  = pending[lane];
    const int8_t* row      = block_scores + static_cast<int64_t>(anchor) * kQueryBlockTokens;
    const uint4 low        = reinterpret_cast<const uint4*>(row)[0];
    const uint4 high       = reinterpret_cast<const uint4*>(row)[1];
    const uint4 floor_low  = reinterpret_cast<const uint4*>(floors)[0];
    const uint4 floor_high = reinterpret_cast<const uint4*>(floors)[1];
    const uint32_t reached[kRowWords] = {unsigned_bytes_ge(low.x ^ kFlip, floor_low.x) & kFlip,
                                         unsigned_bytes_ge(low.y ^ kFlip, floor_low.y) & kFlip,
                                         unsigned_bytes_ge(low.z ^ kFlip, floor_low.z) & kFlip,
                                         unsigned_bytes_ge(low.w ^ kFlip, floor_low.w) & kFlip,
                                         unsigned_bytes_ge(high.x ^ kFlip, floor_high.x) & kFlip,
                                         unsigned_bytes_ge(high.y ^ kFlip, floor_high.y) & kFlip,
                                         unsigned_bytes_ge(high.z ^ kFlip, floor_high.z) & kFlip,
                                         unsigned_bytes_ge(high.w ^ kFlip, floor_high.w) & kFlip};
    if ((reached[0] | reached[1] | reached[2] | reached[3] | reached[4] | reached[5] | reached[6] |
         reached[7]) == 0) {
      return;
    }
    uint32_t tokens = 0;
#pragma unroll
    for (int i = 0; i < kRowWords; i++) {
      tokens |= high_bits(reached[i]) << (4 * i);
    }
    while (tokens != 0) {
      const int token = __ffs(tokens) - 1;
      tokens &= tokens - 1;
      const uint32_t key = (static_cast<uint32_t>(static_cast<uint8_t>(row[token]) ^ 0x80u) << 24) |
                           (0xffffffu - anchor);
      uint32_t* list = keys + token * n_probes;
      if (key > list[n_probes - 1]) {
        insert_key(list, n_probes, key);
        // The smallest key of a full list is the new floor of the token. Threads may store it
        // out of order; an older key is a lower floor, which is still valid.
        const uint32_t smallest = list[n_probes - 1];
        if (smallest != 0) {
          reinterpret_cast<uint8_t*>(floors)[token] = static_cast<uint8_t>(smallest >> 24);
        }
      }
    }
  };
  // The marked anchors of the words of the warp collect in `pending`; 32 of them make a step.
  const uint32_t lanes_below = (1u << lane) - 1;
  int n_pending              = 0;
  for (int64_t word0 = 32 * warp; word0 < n_words; word0 += 32 * kWarps) {
    const int64_t word = word0 + lane;
    uint32_t left      = word < n_words ? block_marks[word] : 0u;
    while (__any_sync(0xffffffffu, left != 0)) {
      const bool emits     = left != 0;
      const uint32_t votes = __ballot_sync(0xffffffffu, emits);
      if (emits) {
        pending[n_pending + __popc(votes & lanes_below)] =
          static_cast<uint32_t>(32 * word) + (__ffs(left) - 1);
        left &= left - 1;
      }
      n_pending += __popc(votes);
      __syncwarp();
      if (n_pending >= 32) {
        take_rows(32);
        __syncwarp();
        if (lane < n_pending - 32) { pending[lane] = pending[32 + lane]; }
        n_pending -= 32;
        __syncwarp();
      }
    }
  }
  take_rows(n_pending);
  __syncthreads();

  for (int i = static_cast<int>(threadIdx.x); i < kQueryBlockTokens * n_probes; i += kWarps * 32) {
    const int64_t slot = block * kQueryBlockTokens + i / n_probes;
    probes[block * kQueryBlockTokens * n_probes + i] =
      factors[slot] == 0.0f ? kNoAnchor : anchor_of_key(keys[i]);
  }
}

}  // namespace probe_select

/**
 * Selects the probes of every token (see `probe_select_kernel`).
 *
 * @param[in] queries anchor scores, marks, probe thresholds and factors of the query blocks;
 *   `marks` must hold every anchor that reaches a probe threshold
 * @param[in] n_probes at most `kMaxProbes`
 * @param[out] probes `[n_blocks, kQueryBlockTokens, n_probes]` anchors, best first. A list ends
 *   with `kNoAnchor` when fewer anchors reach the threshold, and the lists of padding tokens hold
 *   only `kNoAnchor`.
 */
inline void select_probes(raft::resources const& res,
                          const query_block_view& queries,
                          int64_t n_blocks,
                          int n_probes,
                          uint32_t* probes)
{
  using namespace probe_select;
  if (n_blocks == 0) { return; }
  RAFT_EXPECTS(queries.n_anchor_rows < (int64_t{1} << 24),
               "too many anchors for the probe selection");
  RAFT_EXPECTS(n_probes >= 1 && n_probes <= kMaxProbes, "n_probes must be in [1, %d]", kMaxProbes);
  auto stream        = raft::resource::get_cuda_stream(res);
  const size_t bytes = shared_bytes(n_probes);
  launch_with_shared_memory(probe_select_kernel, bytes, [&](auto kernel) {
    kernel<<<static_cast<uint32_t>(n_blocks), kWarps * 32, bytes, stream.get()>>>(
      queries.scores,
      queries.marks,
      queries.n_anchor_rows,
      queries.probe_thresholds,
      queries.factors,
      n_probes,
      probes);
  });
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
