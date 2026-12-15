/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_rabitq_code_scores.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * Bands of the finalists: for a query token and a finalist, the tokens of the document that may
 * be the best match of the query token.
 *
 * `est(q, j)`, the estimate of the inner product of a query token `q` and a document token `j`
 * (see `code_scores_kernel`), has two error terms. The stored score of `q` with the anchor of `j`
 * is off by at most `delta`, half a unit of the scores of `q`. The estimate of the inner product
 * with the residual is unbiased, and its error stays within a multiple of the error bound `w_j`
 * of the code of `j` with high probability.
 *
 * The leader `l` of `q` in a document is the token of the largest estimate. The band of `q` holds
 * the tokens `j` of the document with
 *
 *   est(q, l) - est(q, j) <= epsilon * sqrt(w_l^2 + w_j^2) + delta_l + delta_j
 *
 * or, if these are more than `max_band_size`, those of the largest estimates among them. A token
 * outside of the band has a smaller inner product with `q` than the leader with high probability.
 */

/** Largest number of tokens of a band. */
inline constexpr int kMaxBandSize = 255;

/** Counters of `compute_bands`, in the order of `band_view::counters`. */
inline constexpr int kNextItemCounter  = 0;  // the next (query, finalist) item to claim
inline constexpr int kBandTokenCounter = 1;  // entries of `band_tokens` in use
inline constexpr int kCutBandCounter   = 2;  // bands queued for `cut_bands_kernel`
inline constexpr int kBandCounters     = 3;

/**
 * The bands of the finalists of one batch, as `compute_bands` writes them.
 *
 * The bands of finalist `f` of a query for its query block `b` are row `b * n_finalists + f`.
 * `band_sizes` holds the sizes of the bands of the 32 query tokens of the block. Their tokens, as
 * indices in the document, are consecutive in `band_tokens` from `band_begins[row]`: every band as
 * its leader followed by its other tokens in ascending order. The bands of a padding token, of a
 * document without tokens and of an empty slot are empty.
 */
struct band_view {
  int64_t* finalist_begins;  // [n_queries, n_finalists] first token of every finalist
  uint64_t* band_begins;     // [n_blocks, n_finalists]
  uint8_t* band_sizes;       // [n_blocks, n_finalists, kQueryBlockTokens]
  uint32_t* band_tokens;     // [n_blocks * n_finalists * kQueryBlockTokens * max_band_size]
  uint64_t* counters;        // [kBandCounters]
};

namespace code_scores {

/** Largest number of warps of a thread block of `bands_kernel`. */
inline constexpr int kMaxBandWarps = 12;

/**
 * Layout of a slot of the ring of `bands_kernel`: a slot of `code_scores_kernel` followed by the
 * error bounds of the tokens of the tile.
 */
inline constexpr int kErrorsOffset  = kSlotBytes;
inline constexpr int kBandSlotBytes = kErrorsOffset + kTileTokens * 4;

/** Shared memory of one warp of `bands_kernel`, in bytes. */
inline constexpr size_t kBandWarpBytes = kStages * kBandSlotBytes + kTableTiles * sizeof(tile);
static_assert(kBandWarpBytes <= kMinSharedMemoryPerBlock);

/** Flag of `tile::info` in `bands_kernel`: the tile belongs to the second pass over a document. */
inline constexpr uint32_t kMemberPass = 64;

/** Stands for the leader of a query token that has none. */
inline constexpr uint32_t kNoToken = 0xffffffffu;

/**
 * Buckets of the finalists by their number of tiles; the last bucket also takes longer documents.
 * The warps take the buckets of the long documents first, so that they finish together.
 */
inline constexpr int kBandBuckets = 32;

/** Tiles of a document of `max_doc_tokens` tokens. */
__host__ __device__ constexpr auto band_tile_capacity(int64_t max_doc_tokens) -> int64_t
{
  return max_doc_tokens > kTileTokens ? (max_doc_tokens + kTileTokens - 1) / kTileTokens : 1;
}

/** A band of more tokens than `max_band_size`, queued for `cut_bands_kernel`. */
struct cut_band {
  uint64_t begin;     // first entry of the band in `band_tokens`
  int64_t doc_first;  // first token of the document
  uint32_t mask_row;  // `(block * n_finalists + finalist) * kQueryBlockTokens + query token`
  uint32_t n_tiles;   // tiles of the document
};

/** Warps of a thread block of `cut_bands_kernel`. */
inline constexpr int kCutWarps = 8;

/**
 * Words of temporary memory of one warp of `cut_bands_kernel`: the tokens of a band and their
 * keys.
 */
__host__ __device__ constexpr auto cut_scratch_words(int64_t max_doc_tokens) -> int64_t
{
  return 2 * band_tile_capacity(max_doc_tokens) * kTileTokens;
}

/**
 * Puts every (query, finalist) item into the bucket for the number of tiles of its document, and
 * writes the first token of the document; one thread per item.
 */
RAFT_KERNEL bucket_finalists_kernel(
  const int64_t* __restrict__ finalists,  // [n_items]
  int64_t n_items,
  const int64_t* __restrict__ doc_offsets,  // [n_docs + 1]
  uint32_t* __restrict__ bucket_sizes,      // [kBandBuckets], zeros on entry
  uint64_t* __restrict__ buckets,           // [kBandBuckets, n_items]: item and number of tokens
  int64_t* __restrict__ finalist_begins)    // [n_items]
{
  const int64_t item = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (item >= n_items) { return; }
  const int64_t doc      = finalists[item];
  const int64_t begin    = doc >= 0 ? doc_offsets[doc] : 0;
  const int64_t n_tokens = doc >= 0 ? doc_offsets[doc + 1] - begin : 0;
  const auto bucket      = static_cast<int>(
    min(max((n_tokens + kTileTokens - 1) / kTileTokens, int64_t{1}), int64_t{kBandBuckets}) - 1);
  finalist_begins[item] = begin;
  buckets[bucket * n_items + atomicAdd(bucket_sizes + bucket, 1u)] =
    (static_cast<uint64_t>(n_tokens) << 32) | static_cast<uint64_t>(item);
}

/**
 * Finds the bands of the finalists; every warp is an independent unit of work.
 *
 * A warp takes (query, finalist) items one at a time, those of the longest documents first (see
 * `bucket_finalists_kernel`). It works like a warp of `code_scores_kernel`, with the same tiles
 * and products, but passes twice over the document for every query block of the query:
 *
 * - The first pass finds the leader of every query token.
 * - The second pass computes the estimates again and tests every token against the leader. The
 *   lane of a query token keeps one bit per token of the tile in its row of `masks`.
 *
 * After the second pass the lane counts the bits of its row, and the warp reserves consecutive
 * entries of `band_tokens` for the bands of the document with one atomic addition, in the order
 * of the query tokens. A band of more than `max_band_size` tokens gets only its leader here; it
 * goes to the queue of `cut_bands_kernel`, which writes its other tokens.
 */
RAFT_KERNEL __launch_bounds__(kMaxBandWarps * 32, 1) bands_kernel(
  const uint32_t* __restrict__ bucket_sizes,  // [kBandBuckets]
  const uint64_t* __restrict__ buckets,       // [kBandBuckets, n_queries * n_finalists]
  int64_t n_queries,
  int64_t n_finalists,
  const int64_t* __restrict__ finalist_begins,  // [n_queries, n_finalists]
  const uint32_t* __restrict__ token_labels,    // [n_tokens]
  const uint32_t* __restrict__ token_codes,     // [n_tokens, n_words]
  int n_words,
  const float* __restrict__ token_scales,        // [n_tokens]
  const float* __restrict__ token_error_bounds,  // [n_tokens]
  const int64_t* __restrict__ query_blocks,      // [n_queries + 1]
  const int8_t* __restrict__ scores,             // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  int64_t n_anchor_rows,
  const uint32_t* __restrict__ query_operands,  // [n_blocks, 32, n_operand_words, kCodeClasses]
  const float* __restrict__ query_factors,      // [n_blocks, 32, kCodeFactors]
  float epsilon,
  int max_band_size,
  int64_t tile_capacity,                 // tiles of the longest document
  uint16_t* __restrict__ masks,          // [n_blocks, n_finalists, tile_capacity, 32]
  cut_band* __restrict__ cut_queue,      // [n_blocks * n_finalists * kQueryBlockTokens]
  uint64_t* __restrict__ band_counters,  // [kBandCounters]
  uint64_t* __restrict__ band_begins,    // [n_blocks, n_finalists]
  uint8_t* __restrict__ band_sizes,      // [n_blocks, n_finalists, kQueryBlockTokens]
  uint32_t* __restrict__ band_tokens)    // [n_blocks * n_finalists * 32 * max_band_size]
{
#if !CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  return;
#else
  static_assert(sizeof(unsigned long long) == sizeof(uint64_t));
  auto* counters      = reinterpret_cast<unsigned long long*>(band_counters);
  auto* next_claim    = counters + kNextItemCounter;
  auto* n_band_tokens = counters + kBandTokenCounter;
  auto* n_cut_bands   = counters + kCutBandCounter;
  const int warp      = static_cast<int>(threadIdx.x) / 32;
  const int lane      = static_cast<int>(threadIdx.x) % 32;
  const int group     = lane / 4;
  const int quad      = lane % 4;

  extern __shared__ __align__(16) uint8_t shared_memory[];
  uint8_t* ring = shared_memory + keep_in_register(static_cast<uint32_t>(warp * kBandWarpBytes));
  auto* table   = reinterpret_cast<tile*>(ring + kStages * kBandSlotBytes);
  const auto ring_address = static_cast<uint32_t>(__cvta_generic_to_shared(ring));
  const tile_copies copies(lane, token_labels, n_words, token_scales);
  tile_estimates scorer(lane, n_words, query_operands, query_factors);
  const auto* codes     = reinterpret_cast<const uint8_t*>(token_codes);
  const auto code_bytes = 4 * static_cast<uint32_t>(n_words);
  // The claims are numbered across the buckets, the bucket of the longest documents first. Lane
  // `l` stands for bucket `kBandBuckets - 1 - l` and holds the first claim of its bucket.
  static_assert(kBandBuckets == 32);
  const uint32_t bucket_size  = bucket_sizes[kBandBuckets - 1 - lane];
  const uint32_t bucket_begin = warp_inclusive_scan(bucket_size, lane) - bucket_size;

  // The cursor over the tiles of the warp: per item and query block of its query, the tiles of
  // the document twice.
  const auto n_items = static_cast<uint32_t>(n_queries * n_finalists);
  int item           = -1;
  int64_t doc_begin  = 0;
  int doc_tokens     = 0;
  int token          = 0;
  int block          = 0;
  int block_end      = 0;
  bool member        = false;
  // Moves the cursor to the next item that has tiles; `item` is -1 when no items are left.
  auto next_item = [&]() {
    while (true) {
      uint32_t claim = 0;
      if (lane == 0) {
        claim = static_cast<uint32_t>(
          min(atomicAdd(next_claim, 1ull), static_cast<unsigned long long>(n_items)));
      }
      claim = __shfl_sync(0xffffffffu, claim, 0);
      if (claim >= n_items) {
        item = -1;
        return;
      }
      // The last of the lanes whose bucket begins at or before the claim holds it.
      const int owner =
        31 - __clz(__ballot_sync(0xffffffffu, bucket_size > 0 && bucket_begin <= claim));
      const uint64_t entry = buckets[static_cast<int64_t>(kBandBuckets - 1 - owner) * n_items +
                                     claim - __shfl_sync(0xffffffffu, bucket_begin, owner)];
      item                 = static_cast<int>(static_cast<uint32_t>(entry));
      doc_tokens           = static_cast<int>(entry >> 32);
      doc_begin            = finalist_begins[item];
      const int64_t query  = item / n_finalists;
      block                = static_cast<int>(query_blocks[query]);
      block_end            = static_cast<int>(query_blocks[query + 1]);
      token                = 0;
      member               = false;
      if (doc_tokens > 0 && block < block_end) { return; }
      // An empty slot and a document without tokens have empty bands; a query without tokens
      // has no query blocks.
      for (; block < block_end; block++) {
        const int64_t row = static_cast<int64_t>(block) * n_finalists + item % n_finalists;
        band_sizes[row * kQueryBlockTokens + lane] = 0;
        if (lane == 0) { band_begins[row] = 0; }
      }
    }
  };
  // Keeps the tiles that the copies of a step need in the table. `refill_from` is the first step
  // that needs more tiles; no step does once the last tile is in the table.
  uint32_t n_table_tiles = 0;
  uint32_t refill_from   = 0;
  auto refill            = [&](uint32_t scored) {
    if (scored < refill_from) { return; }
    while (item >= 0 && n_table_tiles <= scored + 2 * kTilesAhead) {
      const int n_tiles =
        append_tiles(table,
                     n_table_tiles,
                     lane,
                     doc_begin,
                     doc_tokens,
                     token,
                     item,
                     (static_cast<uint32_t>(block) << kBlockShift) | (member ? kMemberPass : 0u),
                     reinterpret_cast<const uint8_t*>(scores) +
                       static_cast<int64_t>(block) * n_anchor_rows * kQueryBlockTokens,
                     codes + doc_begin * code_bytes,
                     code_bytes);
      n_table_tiles += n_tiles;
      token += n_tiles * kTileTokens;
      if (token < doc_tokens) { continue; }
      token = 0;
      if (!member) {
        member = true;
        continue;
      }
      member = false;
      block++;
      if (block == block_end) { next_item(); }
    }
    if (item >= 0) {
      refill_from = n_table_tiles - 2 * kTilesAhead;
      return;
    }
    if (n_table_tiles > 0) { repeat_last_tile(table, n_table_tiles, lane); }
    refill_from = std::numeric_limits<uint32_t>::max();
  };

  next_item();
  refill(0);
  if (n_table_tiles == 0) { return; }

  // The second pass also copies the error bounds of the tokens of the tile.
  auto start_copies = [&](uint32_t slot_offset, uint32_t index, uint32_t label) {
    const uint32_t slot = ring_address + slot_offset;
    const tile t        = tile_at(table, index);
    copies.start(slot, table, index, label);
    if ((t.info & kMemberPass) && lane >= 16) {
      cp_async_4(slot + kErrorsOffset + 4 * (lane - 16),
                 token_error_bounds + t.first_token +
                   min(static_cast<uint32_t>(lane - 16), t.info & kLastTokenMask));
    }
    asm volatile("cp.async.commit_group;\n");
  };
  uint32_t first_labels[kTilesAhead];
#pragma unroll
  for (int i = 0; i < kTilesAhead; i++) {
    first_labels[i] = copies.label(tile_at(table, i));
  }
#pragma unroll
  for (int i = 0; i < kTilesAhead; i++) {
    start_copies(i * kBandSlotBytes, i, first_labels[i]);
  }

  // In the first pass, `lead` and `lead_state` are the largest estimate of the lane and its
  // token. In the second pass they are the estimate of the leader less `delta_l + delta_j`, and
  // the bits of `epsilon^2 * w_l^2`.
  float lead[4]               = {};
  uint32_t lead_state[4]      = {};
  uint32_t own_leader         = kNoToken;  // leader of query token `lane`
  int64_t doc_first           = 0;         // first token of the document of the tile
  int64_t row                 = 0;         // of the document and the query block in the outputs
  uint16_t* row_masks         = masks;
  const float squared_epsilon = epsilon * epsilon;

  // The loop over the tiles is the one of `code_scores_kernel`.
  uint32_t slot_offset = 0;
  uint32_t free_offset = kTilesAhead * kBandSlotBytes;
  for (uint32_t scored = 0; scored < n_table_tiles; scored++) {
    asm volatile("cp.async.wait_group 2;\n");
    static_assert(kTilesAhead == 3, "the wait leaves the copies of two tiles in flight");
    __syncwarp();
    const uint8_t* slot = ring + slot_offset;
    refill(scored);
    start_copies(free_offset, scored + kTilesAhead, copies.label_ahead(slot));
    free_offset = slot_offset;
    slot_offset = slot_offset == kTilesAhead * kBandSlotBytes ? 0u : slot_offset + kBandSlotBytes;

    const tile current       = tile_at(table, scored);
    const int current_item   = current.item;
    const auto current_block = static_cast<int>(current.info >> kBlockShift);
    const auto last_column   = static_cast<int>(current.info & kLastTokenMask);
    const bool member_pass   = (current.info & kMemberPass) != 0;
    if (current.info & kBeginsPass) {
      doc_first = current.first_token;
      row       = static_cast<int64_t>(current_block) * n_finalists + current_item % n_finalists;
      row_masks = masks + row * tile_capacity * kQueryBlockTokens;
      if (!member_pass) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          lead[e]       = kNoScore;
          lead_state[e] = kNoToken;
        }
      }
    }
    const auto tile_token = static_cast<int>(current.first_token - doc_first);
    float estimates[2][2][4];
    scorer.compute(slot, current, estimates);
#pragma unroll
    for (int half = 0; half < 2; half++) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          estimates[half][i][e] *= scorer.score_unit[e];
        }
      }
    }

    const auto* errors = reinterpret_cast<const float*>(slot + kErrorsOffset);
    // Second pass: bit `4 * e + 2 * half + i` is set when token `8 * half + 2 * quad + i` of the
    // tile is in the band of query token `4 * group + e`.
    uint32_t members = 0;
#pragma unroll
    for (int half = 0; half < 2; half++) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int column = 8 * half + 2 * quad + i;
        if (!member_pass) {
          // The tokens come in ascending order, so the first token of the largest estimate stays.
          const int doc_token = tile_token + min(column, last_column);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            if (estimates[half][i][e] > lead[e]) {
              lead[e]       = estimates[half][i][e];
              lead_state[e] = static_cast<uint32_t>(doc_token);
            }
          }
        } else if (column <= last_column) {
          // The gap is compared with `epsilon * sqrt(w_l^2 + w_j^2)` on the squares.
          const float reach = squared_epsilon * errors[column] * errors[column];
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const float gap = lead[e] - estimates[half][i][e];
            if (gap <= 0.0f || gap * gap <= reach + __uint_as_float(lead_state[e])) {
              members |= 1u << (4 * e + 2 * half + i);
            }
          }
        }
      }
    }
    if (member_pass) {
      // The lane of a query token collects its bits of the tile from the lanes of its group.
      const auto token_mask = [&](int e) -> uint32_t {
        const uint32_t bits = members >> (4 * e);
        return ((bits & 3u) | ((bits & 12u) << 6)) << (2 * quad);
      };
      uint32_t mask = token_mask(quad);
#pragma unroll
      for (int offset = 1; offset < 4; offset++) {
        mask |= __shfl_xor_sync(0xffffffffu, token_mask(quad ^ offset), offset);
      }
      row_masks[(tile_token / kTileTokens) * 32 + lane] = static_cast<uint16_t>(mask);
    }
    if (!(current.info & kEndsPass)) { continue; }

    if (!member_pass) {
      // The leader of a query token over the four lanes of its group; among equal estimates the
      // first token.
#pragma unroll
      for (int e = 0; e < 4; e++) {
#pragma unroll
        for (int offset = 1; offset <= 2; offset *= 2) {
          const float other          = __shfl_xor_sync(0xffffffffu, lead[e], offset);
          const uint32_t other_token = __shfl_xor_sync(0xffffffffu, lead_state[e], offset);
          if (other > lead[e] || (other == lead[e] && other_token < lead_state[e])) {
            lead[e]       = other;
            lead_state[e] = other_token;
          }
        }
      }
      // Lane `l` loads the error bound of the leader of query token `l`. A padding token has no
      // leader.
      const bool padding = (quad == 0   ? scorer.score_unit[0]
                            : quad == 1 ? scorer.score_unit[1]
                            : quad == 2 ? scorer.score_unit[2]
                                        : scorer.score_unit[3]) == 0.0f;
      own_leader         = quad == 0   ? lead_state[0]
                           : quad == 1 ? lead_state[1]
                           : quad == 2 ? lead_state[2]
                                       : lead_state[3];
      if (padding) { own_leader = kNoToken; }
      float own_reach = 0.0f;
      if (own_leader != kNoToken) { own_reach = token_error_bounds[doc_first + own_leader]; }
      own_reach *= squared_epsilon * own_reach;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        lead_state[e] = __float_as_uint(__shfl_sync(0xffffffffu, own_reach, 4 * group + e));
        // `delta_l + delta_j` is one unit of the scores of the query token. A padding token gets
        // a leader that no estimate comes near, so that its band stays empty.
        lead[e] = scorer.score_unit[e] == 0.0f ? INFINITY : lead[e] - scorer.score_unit[e];
      }
      continue;
    }

    // Lane `l` now stands for query token `l`. It finds the size of its band, takes the leader
    // out of its row of masks, and finds the place of the band among those of the document.
    const int n_tiles = tile_token / kTileTokens + 1;
    if (own_leader != kNoToken) {
      row_masks[(own_leader / kTileTokens) * 32 + lane] &=
        static_cast<uint16_t>(~(1u << (own_leader % kTileTokens)));
    }
    int n_others = 0;
    for (int tile = 0; tile < n_tiles; tile++) {
      n_others += __popc(row_masks[tile * 32 + lane]);
    }
    // A band of one token is its leader. A band that is cut gets its other tokens later.
    const bool full         = n_others > max_band_size - 1;
    const bool cut          = full && max_band_size > 1;
    const int own_size      = own_leader != kNoToken ? min(n_others + 1, max_band_size) : 0;
    const int band_end      = warp_inclusive_scan(own_size, lane);
    const int n_entries     = __shfl_sync(0xffffffffu, band_end, 31);
    unsigned long long base = 0;
    if (lane == 0) { base = atomicAdd(n_band_tokens, static_cast<unsigned long long>(n_entries)); }
    base                                       = __shfl_sync(0xffffffffu, base, 0);
    band_sizes[row * kQueryBlockTokens + lane] = static_cast<uint8_t>(own_size);
    if (lane == 0) { band_begins[row] = base; }
    const int own_begin = band_end - own_size;
    if (own_size > 0) {
      uint32_t* band = band_tokens + base + own_begin;
      band[0]        = own_leader;
      if (!full) {
        int position = 1;
        for (int tile = 0; tile < n_tiles; tile++) {
          for (uint32_t bits = row_masks[tile * 32 + lane]; bits != 0; bits &= bits - 1) {
            band[position++] = static_cast<uint32_t>(tile * kTileTokens + __ffs(bits) - 1);
          }
        }
      }
    }
    // Queues the bands that are cut.
    const uint32_t cut_lanes = __ballot_sync(0xffffffffu, cut);
    if (cut_lanes != 0) {
      unsigned long long first = 0;
      if (lane == 0) {
        first = atomicAdd(n_cut_bands, static_cast<unsigned long long>(__popc(cut_lanes)));
      }
      first = __shfl_sync(0xffffffffu, first, 0);
      if (cut) {
        cut_band entry;
        entry.begin     = base + own_begin;
        entry.doc_first = doc_first;
        entry.mask_row  = static_cast<uint32_t>(row * kQueryBlockTokens + lane);
        entry.n_tiles   = static_cast<uint32_t>(n_tiles);
        cut_queue[first + __popc(cut_lanes & ((1u << lane) - 1u))] = entry;
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");
#endif
}

/**
 * The estimate of query token `query_token` of a query block with document token `token`, equal
 * to what the tiles compute. `block_scores` are the score rows of the block, and `operands` and
 * `factors` those of the query token.
 */
__device__ inline auto token_estimate(int64_t token,
                                      const uint32_t* __restrict__ token_labels,
                                      const uint32_t* __restrict__ token_codes,
                                      int n_words,
                                      const float* __restrict__ token_scales,
                                      const int8_t* __restrict__ block_scores,
                                      int query_token,
                                      const uint32_t* __restrict__ operands,
                                      const float* __restrict__ factors) -> float
{
  uint32_t sum = 0;
  int n_ones   = 0;
  for (int word = 0; word < n_words; word++) {
    const uint32_t code = token_codes[token * n_words + word];
    n_ones += __popc(code);
#pragma unroll
    for (int cls = 0; cls < kCodeClasses; cls++) {
      uint32_t levels = operands[word * kCodeClasses + cls] & (code_class_bytes(code, cls) * 255u);
      levels          = (levels & 0x00ff00ffu) + ((levels >> 8) & 0x00ff00ffu);
      sum += (levels & 0xffffu) + (levels >> 16);
    }
  }
  const float inside = __fmaf_rn(factors[1],
                                 static_cast<float>(sum),
                                 __fmaf_rn(factors[0], static_cast<float>(n_ones), -factors[2]));
  const auto anchor  = static_cast<float>(
    block_scores[static_cast<int64_t>(token_labels[token]) * kQueryBlockTokens + query_token]);
  return factors[3] * __fmaf_rn(token_scales[token], inside, anchor);
}

/**
 * Cuts the bands that `bands_kernel` queued to `max_band_size` tokens; one warp per band.
 *
 * Of the tokens in the row of masks of a band, the warp keeps those of the largest estimates,
 * the earlier token among equal estimates, and writes them in ascending order after the leader.
 * It computes the estimates again, one token per lane, as keys of the same order, and finds the
 * key of the last token to keep byte by byte from the top: a histogram counts the values of the
 * current byte among the keys that match the bytes found so far.
 */
RAFT_KERNEL __launch_bounds__(kCutWarps * 32, 4) cut_bands_kernel(
  const cut_band* __restrict__ cut_queue,
  const uint16_t* __restrict__ masks,  // [n_blocks, n_finalists, tile_capacity, kQueryBlockTokens]
  int64_t tile_capacity,
  int64_t n_finalists,
  const uint32_t* __restrict__ token_labels,  // [n_tokens]
  const uint32_t* __restrict__ token_codes,   // [n_tokens, n_words]
  int n_words,
  const float* __restrict__ token_scales,  // [n_tokens]
  const int8_t* __restrict__ scores,       // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  int64_t n_anchor_rows,
  const uint32_t* __restrict__ query_operands,  // [n_blocks, 32, n_operand_words, kCodeClasses]
  const float* __restrict__ query_factors,      // [n_blocks, 32, kCodeFactors]
  int max_band_size,
  const uint64_t* __restrict__ band_counters,  // [kBandCounters]
  uint32_t* __restrict__ scratch,              // [n_warps, cut_scratch_words]
  uint32_t* __restrict__ band_tokens)          // [n_blocks * n_finalists * 32 * max_band_size]
{
#if !CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  return;
#else
  __shared__ uint32_t histograms[kCutWarps][256];
  const int warp             = static_cast<int>(threadIdx.x) / 32;
  const int lane             = static_cast<int>(threadIdx.x) % 32;
  const uint32_t lanes_below = (1u << lane) - 1u;
  uint32_t* histogram        = histograms[warp];
  const int n_operand_words  = (n_words + kCodeWords - 1) / kCodeWords * kCodeWords;
  const int64_t n_warps      = static_cast<int64_t>(gridDim.x) * kCutWarps;
  const int64_t unit         = static_cast<int64_t>(blockIdx.x) * kCutWarps + warp;
  uint32_t* row_tokens       = scratch + unit * 2 * tile_capacity * kTileTokens;
  uint32_t* keys             = row_tokens + tile_capacity * kTileTokens;
  const int n_wanted         = max_band_size - 1;
  const auto n_cut_bands     = static_cast<int64_t>(band_counters[kCutBandCounter]);
  for (int64_t index = unit; index < n_cut_bands; index += n_warps) {
    const cut_band entry      = cut_queue[index];
    const int query_token     = static_cast<int>(entry.mask_row % kQueryBlockTokens);
    const int64_t row         = entry.mask_row / kQueryBlockTokens;
    const int64_t block       = row / n_finalists;
    const uint16_t* row_masks = masks + row * tile_capacity * kQueryBlockTokens;
    const auto n_tiles        = static_cast<int>(entry.n_tiles);

    // Lists the tokens of the row of masks in ascending order; a lane takes one tile in 32.
    int n_row = 0;
    for (int first = 0; first < n_tiles; first += 32) {
      const int tile    = first + lane;
      uint32_t bits     = tile < n_tiles ? row_masks[tile * 32 + query_token] : 0u;
      const int row_end = warp_inclusive_scan(__popc(bits), lane);
      int position      = n_row + row_end - __popc(bits);
      for (; bits != 0; bits &= bits - 1) {
        row_tokens[position++] = static_cast<uint32_t>(tile * kTileTokens + __ffs(bits) - 1);
      }
      n_row += __shfl_sync(0xffffffffu, row_end, 31);
    }
    __syncwarp();

    const int64_t factor_slot  = block * kQueryBlockTokens + query_token;
    const uint32_t* operands   = query_operands + factor_slot * n_operand_words * kCodeClasses;
    const float* factors       = query_factors + factor_slot * kCodeFactors;
    const int8_t* block_scores = scores + block * n_anchor_rows * kQueryBlockTokens;
    for (int i = lane; i < n_row; i += 32) {
      keys[i] = ordered_key(token_estimate(entry.doc_first + row_tokens[i],
                                           token_labels,
                                           token_codes,
                                           n_words,
                                           token_scales,
                                           block_scores,
                                           query_token,
                                           operands,
                                           factors));
    }
    __syncwarp();

    // Finds the key of the last token to keep: `n_wanted` keys are at least as large.
    uint32_t last_key = 0;
    uint32_t found    = 0;  // the bytes of `last_key` found so far
    int n_needed      = n_wanted;
    int n_larger      = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = lane; i < 256; i += 32) {
        histogram[i] = 0;
      }
      __syncwarp();
      for (int first = 0; first < n_row; first += 32) {
        const int i          = first + lane;
        const uint32_t key   = i < n_row ? keys[i] : 0u;
        const bool counted   = i < n_row && (key & found) == last_key;
        const uint32_t value = (key >> shift) & 255u;
        // The first of the lanes of a value adds for all of them.
        const uint32_t counted_lanes = __ballot_sync(0xffffffffu, counted);
        if (counted) {
          const uint32_t same = __match_any_sync(counted_lanes, value);
          if (lane == __ffs(same) - 1) { histogram[value] += __popc(same); }
        }
        __syncwarp();
      }
      // Lane `l` holds the values `255 - 8 * l` down to `248 - 8 * l`.
      int counts[8];
      int lane_count = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        counts[i] = static_cast<int>(histogram[255 - 8 * lane - i]);
        lane_count += counts[i];
      }
      const int count_end = warp_inclusive_scan(lane_count, lane);
      int n_above         = count_end - lane_count;
      const int holder =
        __ffs(__ballot_sync(0xffffffffu, n_above < n_needed && count_end >= n_needed)) - 1;
      uint32_t value = 0;
      if (lane == holder) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          if (n_above + counts[i] >= n_needed) {
            value = 255 - 8 * lane - i;
            break;
          }
          n_above += counts[i];
        }
      }
      value   = __shfl_sync(0xffffffffu, value, holder);
      n_above = __shfl_sync(0xffffffffu, n_above, holder);
      n_needed -= n_above;
      n_larger += n_above;
      last_key |= value << shift;
      found |= 255u << shift;
    }

    // Keeps the tokens of larger keys, and the first ones of the key itself.
    uint32_t* band = band_tokens + entry.begin;
    int n_equal    = n_wanted - n_larger;
    int n_kept     = 1;
    for (int first = 0; first < n_row; first += 32) {
      const int i                = first + lane;
      const uint32_t key         = i < n_row ? keys[i] : 0u;
      const bool equal           = i < n_row && key == last_key;
      const uint32_t equal_lanes = __ballot_sync(0xffffffffu, equal);
      const bool keep =
        i < n_row && (key > last_key || (equal && __popc(equal_lanes & lanes_below) < n_equal));
      n_equal -= __popc(equal_lanes);
      const uint32_t kept = __ballot_sync(0xffffffffu, keep);
      if (keep) { band[n_kept + __popc(kept & lanes_below)] = row_tokens[i]; }
      n_kept += __popc(kept);
    }
    __syncwarp();
  }
#endif
}

}  // namespace code_scores

/** Warps of a thread block of `bands_kernel` on the current device. */
inline auto band_kernel_warps() -> int
{
  return warps_per_block(code_scores::kBandWarpBytes, code_scores::kMaxBandWarps);
}

/** Thread blocks of `bands_kernel` for `n_items` (query, finalist) items. */
inline auto band_kernel_blocks(int64_t n_items) -> int64_t
{
  return std::min<int64_t>(raft::getMultiProcessorCount(),
                           raft::div_rounding_up_safe<int64_t>(n_items, band_kernel_warps()));
}

/** Thread blocks of `cut_bands_kernel`: four per multiprocessor. */
inline auto cut_kernel_blocks() -> int64_t { return 4 * int64_t{raft::getMultiProcessorCount()}; }

/**
 * Finds the bands of the finalists of every query (see `bands_kernel` and `band_view`).
 *
 * @param[in] finalists `[n_queries, n_finalists]` documents, or -1 for an empty slot
 * @param[in] queries block ranges, anchor scores, code operands and code factors of the queries
 * @param[in] epsilon multiple of the error bounds that a band covers
 * @param[in] max_doc_tokens no finalist has more tokens
 * @param[out] bands the bands; `counters[kBandTokenCounter]` receives the number of entries of
 *   `band_tokens` in use
 */
inline void compute_bands(raft::resources const& res,
                          const int64_t* finalists,
                          int64_t n_queries,
                          int64_t n_blocks,
                          int64_t n_finalists,
                          const token_view& tokens,
                          const query_block_view& queries,
                          float epsilon,
                          int max_band_size,
                          int64_t max_doc_tokens,
                          const band_view& bands)
{
  using namespace code_scores;
  auto stream           = raft::resource::get_cuda_stream(res);
  auto mr               = raft::resource::get_workspace_resource_ref(res);
  const int64_t n_items = n_queries * n_finalists;
  RAFT_CUDA_TRY(cudaMemsetAsync(bands.counters, 0, kBandCounters * sizeof(uint64_t), stream.get()));
  if (n_items == 0) { return; }
  check_code_kernel_inputs(tokens, queries, n_items);
  RAFT_EXPECTS(max_band_size >= 1 && max_band_size <= kMaxBandSize,
               "the largest band size must be in [1, %d]",
               kMaxBandSize);
  const int64_t n_rows = n_blocks * n_finalists;
  RAFT_EXPECTS(n_rows * kQueryBlockTokens <= std::numeric_limits<uint32_t>::max(),
               "too many finalists in a batch");

  // Bucket the items by the length of their documents.
  rmm::device_uvector<uint32_t> bucket_sizes(kBandBuckets, stream, mr);
  rmm::device_uvector<uint64_t> buckets(kBandBuckets * n_items, stream, mr);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(bucket_sizes.data(), 0, kBandBuckets * sizeof(uint32_t), stream.get()));
  constexpr int kThreads = 256;
  bucket_finalists_kernel<<<static_cast<uint32_t>(
                              raft::div_rounding_up_safe<int64_t>(n_items, kThreads)),
                            kThreads,
                            0,
                            stream.get()>>>(finalists,
                                            n_items,
                                            tokens.doc_offsets,
                                            bucket_sizes.data(),
                                            buckets.data(),
                                            bands.finalist_begins);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // Find the bands, queueing those of more than `max_band_size` tokens.
  const int64_t tile_capacity = band_tile_capacity(max_doc_tokens);
  rmm::device_uvector<uint16_t> masks(n_rows * tile_capacity * kQueryBlockTokens, stream, mr);
  rmm::device_uvector<cut_band> cut_queue(n_rows * kQueryBlockTokens, stream, mr);
  const int n_warps         = band_kernel_warps();
  const size_t shared_bytes = n_warps * kBandWarpBytes;
  launch_with_shared_memory(bands_kernel, shared_bytes, [&](auto kernel) {
    const auto grid_size = static_cast<uint32_t>(band_kernel_blocks(n_items));
    kernel<<<grid_size, n_warps * 32, shared_bytes, stream.get()>>>(bucket_sizes.data(),
                                                                    buckets.data(),
                                                                    n_queries,
                                                                    n_finalists,
                                                                    bands.finalist_begins,
                                                                    tokens.labels,
                                                                    tokens.codes,
                                                                    tokens.n_words,
                                                                    tokens.scales,
                                                                    tokens.error_bounds,
                                                                    queries.query_blocks,
                                                                    queries.scores,
                                                                    queries.n_anchor_rows,
                                                                    queries.code_operands,
                                                                    queries.code_factors,
                                                                    epsilon,
                                                                    max_band_size,
                                                                    tile_capacity,
                                                                    masks.data(),
                                                                    cut_queue.data(),
                                                                    bands.counters,
                                                                    bands.band_begins,
                                                                    bands.band_sizes,
                                                                    bands.band_tokens);
  });

  // Cut the queued bands.
  rmm::device_uvector<uint32_t> cut_scratch(
    cut_kernel_blocks() * kCutWarps * cut_scratch_words(max_doc_tokens), stream, mr);
  cut_bands_kernel<<<static_cast<uint32_t>(cut_kernel_blocks()), kCutWarps * 32, 0, stream.get()>>>(
    cut_queue.data(),
    masks.data(),
    tile_capacity,
    n_finalists,
    tokens.labels,
    tokens.codes,
    tokens.n_words,
    tokens.scales,
    queries.scores,
    queries.n_anchor_rows,
    queries.code_operands,
    queries.code_factors,
    max_band_size,
    bands.counters,
    cut_scratch.data(),
    bands.band_tokens);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
