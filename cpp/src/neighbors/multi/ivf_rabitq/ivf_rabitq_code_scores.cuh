/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/chamfer_common.hpp"
#include "ivf_rabitq_common.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

using cuvs::neighbors::multi::detail::kNoScore;

/**
 * Chamfer scores of the shortlisted documents from their 1-bit token codes, on the tensor cores.
 *
 * The score of a query token `q` and a document token `t` is the score of `q` with the anchor of
 * `t` plus an estimate of its inner product with the residual of `t`,
 *
 *   scale_t * (lo * popcount(code_t) + width * sum_j bit_j * level_j - half_sum)
 *
 * where coordinate `j` of the rotated query token is quantized to `lo + width * level_j` with an
 * integer level of at most `kCodeQueryBits` bits. The sums over `j` for 16 document tokens and 32
 * query tokens are one product of two 8-bit matrices: the levels of the query tokens, and the
 * bits of the codes as bytes.
 *
 * Operand layout: coordinate `32 * word + 8 * byte + cls` of a token is byte `byte` of the operand
 * register of class `cls` of word `word`. The four bytes of a class of a code word then take one
 * shift and one AND to extract.
 */

/** Largest number of bits of a query level. */
inline constexpr int kCodeQueryBits = 8;

/** Words of a token code that one pass of the tensor-core product takes. */
inline constexpr int kCodeWords = 4;

/** Operand classes of a code word. */
inline constexpr int kCodeClasses = 8;

/**
 * Factors of a query token: `lo`, `width` and `half_sum` in units of its anchor scores, and the
 * inner product of such a unit.
 */
inline constexpr int kCodeFactors = 4;

/**
 * Quantizes the rotated tokens of the query blocks to levels and writes them as the operands of
 * the code kernels, with the factors of every token; one warp per token slot.
 */
RAFT_KERNEL query_code_operands_kernel(
  const float* __restrict__ rotated,  // [n_tokens, padded_dim]
  int64_t padded_dim,
  const int64_t* __restrict__ block_offsets,  // [n_blocks + 1]
  int64_t n_blocks,
  int query_bits,
  const float* __restrict__ score_factors,  // [n_blocks, kQueryBlockTokens]
  float score_unit,
  uint32_t* __restrict__ operands,  // [n_blocks, kQueryBlockTokens, n_operand_words, kCodeClasses]
  float* __restrict__ factors)      // [n_blocks, kQueryBlockTokens, kCodeFactors]
{
  constexpr int kWarpsPerBlock = 4;
  const int lane               = static_cast<int>(threadIdx.x) % 32;
  const int64_t slot =
    static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + static_cast<int>(threadIdx.x) / 32;
  if (slot >= n_blocks * kQueryBlockTokens) { return; }
  const int64_t n_operand_words =
    raft::round_up_safe<int64_t>(raft::div_rounding_up_safe<int64_t>(padded_dim, 32), kCodeWords);
  uint32_t* slot_operands = operands + slot * n_operand_words * kCodeClasses;
  if (score_factors[slot] == 0.0f) {
    for (int64_t i = lane; i < n_operand_words * kCodeClasses; i += 32) {
      slot_operands[i] = 0;
    }
    if (lane < kCodeFactors) { factors[slot * kCodeFactors + lane] = 0.0f; }
    return;
  }
  const int64_t token = block_offsets[slot / kQueryBlockTokens] + slot % kQueryBlockTokens;
  const float* values = rotated + token * padded_dim;

  // A lane holds the coordinates `4 * lane` to `4 * lane + 3` of every 128.
  float lo  = FLT_MAX;
  float hi  = -FLT_MAX;
  float sum = 0;
  for (int64_t first = 4 * lane; first < padded_dim; first += 32 * kCodeWords) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if (first + i < padded_dim) {
        lo = fminf(lo, values[first + i]);
        hi = fmaxf(hi, values[first + i]);
        sum += values[first + i];
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, offset));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, offset));
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  const auto max_level = static_cast<float>((1 << query_bits) - 1);
  const float width    = (hi - lo) / max_level;
  const float inverse  = width > 0.0f ? 1.0f / width : 0.0f;
  auto* bytes          = reinterpret_cast<uint8_t*>(slot_operands);
  const int byte       = (lane % 8) / 2;
  for (int64_t first = 4 * lane; first < 32 * n_operand_words; first += 32 * kCodeWords) {
    const int64_t word = first / 32;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int cls  = 4 * (lane % 2) + i;
      uint32_t level = 0;
      if (first + i < padded_dim) {
        level = static_cast<uint32_t>(
          fminf(max_level, floorf((values[first + i] - lo) * inverse + 0.5f)));
      }
      bytes[(word * kCodeClasses + cls) * 4 + byte] = static_cast<uint8_t>(level);
    }
  }
  if (lane == 0) {
    const float unit                 = score_factors[slot] * score_unit;
    factors[slot * kCodeFactors]     = lo / unit;
    factors[slot * kCodeFactors + 1] = width / unit;
    factors[slot * kCodeFactors + 2] = 0.5f * sum / unit;
    factors[slot * kCodeFactors + 3] = unit;
  }
}

namespace code_scores {

/** Largest number of warps of a thread block; a device with less shared memory gets fewer. */
inline constexpr int kMaxWarps = 12;

/** Document tokens of one tile: two column tiles of the product. */
inline constexpr int kTileTokens = 16;

/** Items that a warp claims at a time. */
inline constexpr int kClaimItems = 2;

/** Tiles after the one being scored whose data a warp is already copying to shared memory. */
inline constexpr int kTilesAhead = 3;

/** Slots of the ring of a warp: the tile being scored and the ones being copied. */
inline constexpr int kStages = kTilesAhead + 1;

/**
 * Layout of a slot, in bytes: the score rows of the anchors of the tokens of the tile
 * `[kTileTokens, kQueryBlockTokens]`, the first `kCodeWords` words of their codes, their scales,
 * and the labels of the tokens of the tile that comes `kTilesAhead` tiles later.
 */
inline constexpr int kCodesOffset  = kTileTokens * kQueryBlockTokens;
inline constexpr int kScalesOffset = kCodesOffset + kTileTokens * kCodeWords * 4;
inline constexpr int kLabelsOffset = kScalesOffset + kTileTokens * 4;
inline constexpr int kSlotBytes    = kLabelsOffset + kTileTokens * 4;

/** Up to `kTileTokens` consecutive tokens of the document of an item, for one query block. */
struct tile {
  const uint8_t* rows;   // score rows of the query block
  const uint8_t* codes;  // code of the first token
  int64_t first_token;
  int32_t item;
  uint32_t info;  // index of the last token in the tile, flags, and the query block
};

/** Fields of `tile::info`. */
inline constexpr uint32_t kLastTokenMask = kTileTokens - 1;
inline constexpr uint32_t kBeginsPass    = 16;  // first tile of a pass over a document
inline constexpr uint32_t kEndsPass      = 32;  // last tile of a pass over a document
inline constexpr uint32_t kLastBlock     = 64;  // `code_scores_kernel`: last block of the query
inline constexpr int kBlockShift         = 8;

/** Largest number of query blocks of a batch: the query block of a tile is 24 bits of its info. */
inline constexpr int64_t kMaxBlocks = int64_t{1} << (32 - kBlockShift);

/**
 * Tiles of the table of a warp. The table is a ring in shared memory, after the slots, that lists
 * the next tiles of the warp from the one being scored on: the tiles whose copies the next step
 * starts, and those of one more refill.
 */
inline constexpr int kTableTiles = 32;

/** Tiles that a refill appends to the table at most, one per lane of half a warp. */
inline constexpr int kRefillTiles = kTableTiles / 2;
static_assert(2 * kTilesAhead + 1 + kRefillTiles + 2 * kTilesAhead <= kTableTiles);

/** Shared memory of one warp, in bytes. */
inline constexpr size_t kWarpBytes = kStages * kSlotBytes + kTableTiles * sizeof(tile);
static_assert(kWarpBytes <= kMinSharedMemoryPerBlock);

/**
 * Position of the score row of token `column` in a slot. The four lanes of a group read the same
 * word of the rows of four tokens at once; these positions keep the four loads in different banks.
 */
__device__ constexpr auto row_position(int column) -> int
{
  return (column / 2) % 4 + 4 * (2 * (column / 8) + column % 2);
}

/** The token whose score row is at `position` of a slot. */
__device__ constexpr auto row_token(int position) -> int
{
  return 8 * (position / 8) + (position / 4) % 2 + 2 * (position % 4);
}

/** The bytes of class `cls` of a code word. */
__device__ inline auto code_class_bytes(uint32_t word, int cls) -> uint32_t
{
  return (word >> cls) & 0x01010101u;
}

#if CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE

/** 4-byte async copy from global memory to an address of shared memory. */
__device__ inline void cp_async_4(uint32_t address, const void* src)
{
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(address), "l"(src));
}

/** 8-byte async copy from global memory to an address of shared memory. */
__device__ inline void cp_async_8(uint32_t address, const void* src)
{
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(address), "l"(src));
}

/** 16-byte async copy from global memory to an address of shared memory. */
__device__ inline void cp_async_16(uint32_t address, const void* src)
{
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(src));
}

/** `base + a * b` as one multiply-add of 32-bit factors. */
__device__ inline auto mad_wide(uint32_t a, uint32_t b, const uint8_t* base) -> const uint8_t*
{
  uint64_t address;
  asm("mad.wide.u32 %0, %1, %2, %3;\n"
      : "=l"(address)
      : "r"(a), "r"(b), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(address);
}

/**
 * Returns `value` through an opaque move, so that a value that depends on the lane only is
 * computed once and not derived from the lane again at every use in the loop over the tiles.
 */
__device__ inline auto keep_in_register(uint32_t value) -> uint32_t
{
  uint32_t kept;
  asm volatile("mov.u32 %0, %1;\n" : "=r"(kept) : "r"(value));
  return kept;
}

/** @copydoc keep_in_register */
__device__ inline auto keep_in_register(const uint8_t* value) -> const uint8_t*
{
  uint64_t kept;
  asm volatile("mov.u64 %0, %1;\n" : "=l"(kept) : "l"(reinterpret_cast<uint64_t>(value)));
  return reinterpret_cast<const uint8_t*>(kept);
}

/** `mma.sync.m16n8k32` on unsigned bytes with 32-bit accumulation. */
__device__ inline void mma_m16n8k32_u8(int32_t (&d)[4],
                                       const uint32_t (&a)[4],
                                       uint32_t b0,
                                       uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/**
 * `mma.sync.m16n8k128` on bits: adds to `d` the number of bits that are set in both a row and a
 * column of 128 bits.
 */
__device__ inline void mma_m16n8k128_and_popc(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b)
{
  asm volatile(
    "mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc "
    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a0), "r"(a1), "r"(b));
}

/**
 * Appends tiles for the tokens of a document from `token` on to the table of a warp, one tile per
 * lane of the first `kRefillTiles` lanes, and returns their number. `rows` are the score rows of
 * the query block and `codes` the codes of the document; `info` holds the query block and the
 * flags of the pass.
 */
__device__ inline auto append_tiles(tile* table,
                                    uint32_t n_table_tiles,
                                    int lane,
                                    int64_t doc_begin,
                                    int doc_tokens,
                                    int token,
                                    int item,
                                    uint32_t info,
                                    const uint8_t* rows,
                                    const uint8_t* codes,
                                    uint32_t code_bytes) -> int
{
  const int tile_token = token + kTileTokens * lane;
  if (lane < kRefillTiles && tile_token < doc_tokens) {
    tile entry;
    entry.rows        = rows;
    entry.codes       = mad_wide(static_cast<uint32_t>(tile_token), code_bytes, codes);
    entry.first_token = doc_begin + tile_token;
    entry.item        = item;
    entry.info = info | static_cast<uint32_t>(min(kTileTokens, doc_tokens - tile_token) - 1) |
                 (tile_token == 0 ? kBeginsPass : 0u) |
                 (tile_token + kTileTokens >= doc_tokens ? kEndsPass : 0u);
    table[(n_table_tiles + lane) % kTableTiles] = entry;
  }
  __syncwarp();
  return min(kRefillTiles, (doc_tokens - token + kTileTokens - 1) / kTileTokens);
}

/** Tile `index` of the table of a warp. */
__device__ inline auto tile_at(const tile* table, uint32_t index) -> tile
{
  static_assert(sizeof(tile) == 2 * sizeof(uint4));
  const auto* words  = reinterpret_cast<const uint4*>(table + index % kTableTiles);
  const uint4 first  = words[0];
  const uint4 second = words[1];
  tile entry;
  entry.rows  = reinterpret_cast<const uint8_t*>(first.x | (static_cast<uint64_t>(first.y) << 32));
  entry.codes = reinterpret_cast<const uint8_t*>(first.z | (static_cast<uint64_t>(first.w) << 32));
  entry.first_token = static_cast<int64_t>(second.x | (static_cast<uint64_t>(second.y) << 32));
  entry.item        = static_cast<int32_t>(second.z);
  entry.info        = second.w;
  return entry;
}

/**
 * Repeats the last tile of a warp after the end of its table. The copies run up to
 * `2 * kTilesAhead` tiles ahead of the tile being scored; past the last tile they copy it again,
 * so that the loop needs no special case for its last steps.
 */
__device__ inline void repeat_last_tile(tile* table, uint32_t n_table_tiles, int lane)
{
  if (lane < 2 * kTilesAhead) {
    table[(n_table_tiles + lane) % kTableTiles] = table[(n_table_tiles - 1) % kTableTiles];
  }
  __syncwarp();
}

/**
 * The copies of one lane into the slots of the ring of its warp.
 *
 * Lanes `2 * p` and `2 * p + 1` copy the two halves of the score row at position `p` of the slot
 * and of the first code words of token `p`. A lane of the first 16 also copies the scale of a
 * token; a lane of the other 16 copies the label of a token of the tile that comes `kTilesAhead`
 * tiles later, so that the warp knows which score rows to copy when that tile gets its slot.
 *
 * A token past the end of a short tile stands for its last token, so that no copy depends on the
 * number of tokens of the tile: a slot always holds 16 tokens, the last one possibly repeated.
 */
struct tile_copies {
  __device__ tile_copies(int lane,
                         const uint32_t* token_labels,
                         int n_words,
                         const float* token_scales)
    : lane(lane),
      n_words(static_cast<uint32_t>(n_words)),
      // A code of an even number of words is aligned for 8-byte copies: the second lane of a
      // token copies the last two words of a code of two. Otherwise the lanes copy single words.
      wide_codes(n_words % 2 == 0),
      code_word(wide_codes ? min(2 * (lane % 2), n_words - 2) : 2 * (lane % 2)),
      n_code_copies(wide_codes ? 1 : min(max(n_words - code_word, 0), 2)),
      code_position(keep_in_register(
        static_cast<uint32_t>(kCodesOffset + 4 * ((lane / 2) * kCodeWords + code_word)))),
      label_position(
        keep_in_register(static_cast<uint32_t>(kLabelsOffset + 4 * row_token(lane / 2)))),
      tiles_ahead(keep_in_register(static_cast<uint32_t>(lane < 16 ? 0 : kTilesAhead))),
      labels(token_labels),
      scales_or_labels(keep_in_register(lane < 16 ? reinterpret_cast<const uint8_t*>(token_scales)
                                                  : reinterpret_cast<const uint8_t*>(token_labels)))
  {
  }

  /** The label of the token whose score row the lane copies. */
  __device__ auto label(const tile& t) const -> uint32_t
  {
    return labels[t.first_token +
                  min(static_cast<uint32_t>(row_token(lane / 2)), t.info & kLastTokenMask)];
  }

  /**
   * The label of the token of the lane in the tile that comes `kTilesAhead` tiles after the one
   * in `slot`. The copies into `slot` must have arrived.
   */
  __device__ auto label_ahead(const uint8_t* slot) const -> uint32_t
  {
    return *reinterpret_cast<const uint32_t*>(slot + label_position);
  }

  /**
   * Starts the copies of tile `index` of `table` into the slot at shared-memory address `slot`:
   * its score rows, codes and scales, and the labels of the tile `kTilesAhead` later. `label` is
   * the label of the token whose score row the lane copies.
   */
  __device__ void start(uint32_t slot, const tile* table, uint32_t index, uint32_t label) const
  {
    const tile t        = tile_at(table, index);
    const uint32_t last = t.info & kLastTokenMask;
    // The lane's half of score row `label`.
    cp_async_16(slot + 16 * lane, mad_wide(2 * label + lane % 2, kQueryBlockTokens / 2, t.rows));
    const uint8_t* code =
      mad_wide(min(static_cast<uint32_t>(lane / 2), last) * n_words + code_word, 4, t.codes);
    if (wide_codes) {
      cp_async_8(slot + code_position, code);
    } else {
      if (n_code_copies > 0) { cp_async_4(slot + code_position, code); }
      if (n_code_copies > 1) { cp_async_4(slot + code_position + 4, code + 4); }
    }
    const tile source = tile_at(table, index + tiles_ahead);
    static_assert(kLabelsOffset == kScalesOffset + 4 * 16);
    cp_async_4(
      slot + kScalesOffset + 4 * lane,
      mad_wide(
        min(static_cast<uint32_t>(lane % 16), source.info & kLastTokenMask), 4, scales_or_labels) +
        4 * source.first_token);
  }

  int lane;
  uint32_t n_words;
  bool wide_codes;
  int code_word;  // first of the code words that the lane copies
  int n_code_copies;
  uint32_t code_position;   // of the code words of the lane in a slot
  uint32_t label_position;  // of the label of the token of the lane in a slot
  uint32_t tiles_ahead;     // of the tile whose scales or labels the lane copies
  const uint32_t* labels;
  const uint8_t* scales_or_labels;  // scale or label of token 0
};

/**
 * The estimates that one lane computes for the tiles of its warp (see `code_scores_kernel`).
 *
 * Codes of up to `kCodeWords` words take one pass of products per tile, and the operands of the
 * query tokens stay in registers for as long as the query block does not change. Longer codes
 * take one pass per `kCodeWords` words; the code words after the first pass and the operands of
 * every pass are then read from global memory.
 */
struct tile_estimates {
  __device__ tile_estimates(int lane,
                            int n_words,
                            const uint32_t* query_operands,
                            const float* query_factors)
    : group(lane / 4),
      quad(lane % 4),
      n_words(n_words),
      n_operand_words((n_words + kCodeWords - 1) / kCodeWords * kCodeWords),
      query_operands(query_operands),
      query_factors(query_factors)
  {
  }

  /**
   * Computes `estimates[half][i][e]`: the estimate of token `8 * half + 2 * quad + i` of the tile
   * in `slot` with query token `4 * group + e` of its query block, in units of the anchor scores
   * of the query token (`score_unit[e]`).
   */
  __device__ void compute(const uint8_t* slot, const tile& t, float (&estimates)[2][2][4])
  {
    const auto tile_block = static_cast<int>(t.info >> kBlockShift);
    const bool new_block  = tile_block != block;
    if (new_block) {
      block = tile_block;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float* factors =
          query_factors +
          (static_cast<int64_t>(block) * kQueryBlockTokens + 4 * group + e) * kCodeFactors;
        lo[e]         = factors[0];
        width[e]      = factors[1];
        half_sum[e]   = factors[2];
        score_unit[e] = factors[3];
      }
    }

    // One pass of products. `words` are the lane's words of the codes of its two tokens, which
    // are its column operands. The set bits of the tokens are counted on the way, starting from
    // 2^23: such a count has the bit pattern of the float of the same value.
    constexpr int32_t kFloatBits = 0x4b000000;
    constexpr float kFloatBase   = 8388608.0f;
    int32_t sums[2][2][4]        = {};
    int32_t ones[2][4]           = {{kFloatBits, kFloatBits, kFloatBits, kFloatBits},
                                    {kFloatBits, kFloatBits, kFloatBits, kFloatBits}};
    const auto multiply          = [&](int word, const uint32_t (&words)[2]) {
      if (new_block || n_operand_words > kCodeWords) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const uint32_t* first =
            query_operands +
            ((static_cast<int64_t>(block) * kQueryBlockTokens + 4 * group + 2 * r) *
               n_operand_words +
             word) *
              kCodeClasses;
          const uint32_t* second = first + n_operand_words * kCodeClasses;
#pragma unroll
          for (int s = 0; s < kCodeClasses / 2; s++) {
            operands[r][s][0] = first[2 * s];
            operands[r][s][1] = second[2 * s];
            operands[r][s][2] = first[2 * s + 1];
            operands[r][s][3] = second[2 * s + 1];
          }
        }
      }
      // A word past the end of the code counts no bits; its operands are zero.
      const uint32_t counted = word < n_words ? 0xffffffffu : 0u;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        mma_m16n8k128_and_popc(ones[half], counted, counted, words[half]);
      }
#pragma unroll
      for (int s = 0; s < kCodeClasses / 2; s++) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const uint32_t b0 = code_class_bytes(words[half], 2 * s);
          const uint32_t b1 = code_class_bytes(words[half], 2 * s + 1);
          mma_m16n8k32_u8(sums[0][half], operands[0][s], b0, b1);
          mma_m16n8k32_u8(sums[1][half], operands[1][s], b0, b1);
        }
      }
    };

    const auto* codes = reinterpret_cast<const uint32_t*>(slot + kCodesOffset);
    uint32_t words[2] = {codes[group * kCodeWords + quad], codes[(8 + group) * kCodeWords + quad]};
    multiply(quad, words);
    for (int word = kCodeWords + quad; word < n_operand_words; word += kCodeWords) {
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const uint32_t column =
          min(static_cast<uint32_t>(8 * half + group), t.info & kLastTokenMask);
        words[half] = word < n_words ? reinterpret_cast<const uint32_t*>(
                                         t.codes)[column * static_cast<uint32_t>(n_words) + word]
                                     : 0u;
      }
      multiply(word, words);
    }

#pragma unroll
    for (int half = 0; half < 2; half++) {
      const float2 scales = reinterpret_cast<const float2*>(slot + kScalesOffset)[4 * half + quad];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int column        = 8 * half + 2 * quad + i;
        const float scale       = i == 0 ? scales.x : scales.y;
        const float n_ones      = __int_as_float(ones[half][i]) - kFloatBase;
        const uint32_t row_word = *reinterpret_cast<const uint32_t*>(
          slot + row_position(column) * kQueryBlockTokens + 4 * group);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const auto sum        = static_cast<float>(sums[e / 2][half][2 * (e % 2) + i]);
          const float inside    = __fmaf_rn(width[e], sum, __fmaf_rn(lo[e], n_ones, -half_sum[e]));
          const auto anchor     = static_cast<float>(static_cast<int8_t>(row_word >> (8 * e)));
          estimates[half][i][e] = __fmaf_rn(scale, inside, anchor);
        }
      }
    }
  }

  int group;
  int quad;
  int n_words;
  int n_operand_words;
  const uint32_t* query_operands;
  const float* query_factors;
  // The query block whose factors, and for short codes also operands, are in the registers.
  int block{-1};
  uint32_t operands[2][kCodeClasses / 2][4]{};
  float lo[4]{};
  float width[4]{};
  float half_sum[4]{};
  float score_unit[4]{};
};

#endif  // CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE

/**
 * Scores the shortlisted documents of every query; every warp is an independent unit of work.
 *
 * A warp claims (query, shortlist slot) items from a counter, `kClaimItems` at a time. It scores
 * one document against one query block of the query at a time, the document in tiles of
 * `kTileTokens` tokens. The warp lists its next tiles in a table, across documents, and copies
 * the codes, scales and score rows of a tile to shared memory `kTilesAhead` tiles before it
 * scores the tile, so that the products never wait for a load.
 *
 * The query tokens are the rows of the product: token `4 * group + i` is row
 * `group + 8 * (i % 2)` of row block `i / 2`. Lane `(group, quad)` thus holds the tokens
 * `4 * group .. 4 * group + 3`, whose anchor scores with a document token are one word of the
 * score row of its anchor. The document tokens are the columns. A lane loads word `quad` of the
 * codes of the tokens `group` and `group + 8` of the tile as its column operands, and receives
 * the sums of the tokens `2 * quad` and `2 * quad + 1` of both column tiles. It keeps the largest
 * score per query token.
 */
RAFT_KERNEL __launch_bounds__(kMaxWarps * 32, 1) code_scores_kernel(
  const uint32_t* __restrict__ shortlist,  // [n_queries, n_shortlist]
  int64_t n_queries,
  int64_t n_shortlist,
  const int64_t* __restrict__ doc_offsets,    // [n_docs + 1]
  const uint32_t* __restrict__ token_labels,  // [n_tokens]
  const uint32_t* __restrict__ token_codes,   // [n_tokens, n_words]
  int n_words,
  const float* __restrict__ token_scales,    // [n_tokens]
  const int64_t* __restrict__ query_blocks,  // [n_queries + 1]
  const int8_t* __restrict__ scores,         // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  int64_t n_anchor_rows,
  const uint32_t* __restrict__ query_operands,  // [n_blocks, 32, n_operand_words, kCodeClasses]
  const float* __restrict__ query_factors,      // [n_blocks, 32, kCodeFactors]
  uint32_t* __restrict__ item_counter,          // the next item to claim
  float* __restrict__ out)                      // [n_queries, n_shortlist]
{
#if !CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  return;
#else
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int quad = lane % 4;

  extern __shared__ __align__(16) uint8_t shared_memory[];
  uint8_t* ring =
    shared_memory + keep_in_register((threadIdx.x / 32) * static_cast<uint32_t>(kWarpBytes));
  auto* table             = reinterpret_cast<tile*>(ring + kStages * kSlotBytes);
  const auto ring_address = static_cast<uint32_t>(__cvta_generic_to_shared(ring));
  const tile_copies copies(lane, token_labels, n_words, token_scales);
  tile_estimates scorer(lane, n_words, query_operands, query_factors);
  const auto* codes     = reinterpret_cast<const uint8_t*>(token_codes);
  const auto code_bytes = 4 * static_cast<uint32_t>(n_words);

  // The cursor over the tiles of the warp: per item, one pass over the document for every query
  // block of its query. The token range of an item is loaded one item ahead.
  const auto n_items   = static_cast<int>(n_queries * n_shortlist);
  int item             = -1;
  int claim_end        = 0;
  int64_t doc_begin    = 0;
  int doc_tokens       = 0;
  int token            = 0;
  int block            = 0;
  int block_end        = 0;
  int64_t cursor_query = -1;
  int64_t next_begin   = 0;
  int next_tokens      = 0;
  auto load_next_range = [&](int next) {
    const uint32_t doc = next < claim_end ? shortlist[next] : kNoDoc;
    next_begin         = doc != kNoDoc ? doc_offsets[doc] : 0;
    next_tokens        = doc != kNoDoc ? static_cast<int>(doc_offsets[doc + 1] - next_begin) : 0;
  };
  // Moves the cursor to the next item that has tiles; `item` is -1 when no items are left. An
  // empty slot, a document without tokens and a query without tokens have no tiles.
  auto next_item = [&]() {
    while (true) {
      item++;
      if (item >= claim_end) {
        uint32_t claimed = 0;
        if (lane == 0) { claimed = atomicAdd(item_counter, static_cast<uint32_t>(kClaimItems)); }
        claimed = __shfl_sync(0xffffffffu, claimed, 0);
        if (claimed >= static_cast<uint32_t>(n_items)) {
          item = -1;
          return;
        }
        item      = static_cast<int>(claimed);
        claim_end = min(item + kClaimItems, n_items);
        load_next_range(item);
      }
      doc_begin  = next_begin;
      doc_tokens = next_tokens;
      load_next_range(item + 1);
      if (item / n_shortlist != cursor_query) {
        cursor_query = item / n_shortlist;
        block        = static_cast<int>(query_blocks[cursor_query]);
        block_end    = static_cast<int>(query_blocks[cursor_query + 1]);
      } else {
        block = static_cast<int>(query_blocks[cursor_query]);
      }
      token = 0;
      if (doc_tokens > 0 && block < block_end) { return; }
      if (lane == 0) { out[item] = kNoScore; }
    }
  };
  // Keeps the tiles that the copies of a step need in the table. `refill_from` is the first step
  // that needs more tiles; no step does once the last tile is in the table.
  uint32_t n_table_tiles = 0;
  uint32_t refill_from   = 0;
  auto refill            = [&](uint32_t scored) {
    if (scored < refill_from) { return; }
    while (item >= 0 && n_table_tiles <= scored + 2 * kTilesAhead) {
      const int n_tiles = append_tiles(
        table,
        n_table_tiles,
        lane,
        doc_begin,
        doc_tokens,
        token,
        item,
        (static_cast<uint32_t>(block) << kBlockShift) | (block + 1 == block_end ? kLastBlock : 0u),
        reinterpret_cast<const uint8_t*>(scores) +
          static_cast<int64_t>(block) * n_anchor_rows * kQueryBlockTokens,
        codes + doc_begin * code_bytes,
        code_bytes);
      n_table_tiles += n_tiles;
      token += n_tiles * kTileTokens;
      if (token >= doc_tokens) {
        token = 0;
        block++;
        if (block == block_end) { next_item(); }
      }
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

  auto start_copies = [&](uint32_t slot_offset, uint32_t index, uint32_t label) {
    copies.start(ring_address + slot_offset, table, index, label);
    asm volatile("cp.async.commit_group;\n");
  };
  // The labels of the first tiles are in no slot yet and are read from global memory.
  uint32_t first_labels[kTilesAhead];
#pragma unroll
  for (int i = 0; i < kTilesAhead; i++) {
    first_labels[i] = copies.label(tile_at(table, i));
  }
#pragma unroll
  for (int i = 0; i < kTilesAhead; i++) {
    start_copies(i * kSlotBytes, i, first_labels[i]);
  }

  // The tiles take the slots of the ring in turn: the copies of a tile go to the slot of the tile
  // that was scored before the current one.
  uint32_t slot_offset = 0;
  uint32_t free_offset = kTilesAhead * kSlotBytes;
  float best[4]        = {kNoScore, kNoScore, kNoScore, kNoScore};
  float total          = 0;
  for (uint32_t scored = 0; scored < n_table_tiles; scored++) {
    // All copies but those of the last two tiles have arrived: the slot holds the tile to score
    // and the labels of the tile whose copies start now.
    asm volatile("cp.async.wait_group 2;\n");
    static_assert(kTilesAhead == 3, "the wait leaves the copies of two tiles in flight");
    __syncwarp();
    const uint8_t* slot = ring + slot_offset;
    refill(scored);
    start_copies(free_offset, scored + kTilesAhead, copies.label_ahead(slot));
    free_offset = slot_offset;
    slot_offset = slot_offset == kTilesAhead * kSlotBytes ? 0u : slot_offset + kSlotBytes;

    const tile current = tile_at(table, scored);
    float estimates[2][2][4];
    scorer.compute(slot, current, estimates);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      best[e] = fmaxf(fmaxf(best[e], fmaxf(estimates[0][0][e], estimates[0][1][e])),
                      fmaxf(estimates[1][0][e], estimates[1][1][e]));
    }
    if (!(current.info & kEndsPass)) { continue; }

    // The four lanes of a group hold different document tokens; a padding token adds nothing.
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float token_best = fmaxf(best[e], __shfl_xor_sync(0xffffffffu, best[e], 1));
      token_best       = fmaxf(token_best, __shfl_xor_sync(0xffffffffu, token_best, 2));
      if (quad == 0 && scorer.score_unit[e] != 0.0f) { total += token_best * scorer.score_unit[e]; }
      best[e] = kNoScore;
    }
    if (current.info & kLastBlock) {
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
      }
      if (lane == 0) { out[current.item] = total; }
      total = 0;
    }
  }
  asm volatile("cp.async.wait_group 0;\n");
#endif
}

/**
 * Selects the `k` documents of the largest scores of one query per thread block, best first;
 * among equal scores the earlier slot of the shortlist comes first. A thread finds the rank of a
 * slot by counting the slots that precede it. A row ends with id -1 and `kNoScore` when fewer
 * than `k` slots have a score.
 */
RAFT_KERNEL select_neighbors_kernel(const uint32_t* __restrict__ shortlist,      // [n_queries, n]
                                    const float* __restrict__ shortlist_scores,  // [n_queries, n]
                                    int64_t n_shortlist,
                                    int64_t k,
                                    int64_t* __restrict__ neighbors,  // [n_queries, k]
                                    float* __restrict__ distances)    // [n_queries, k]
{
  __shared__ uint32_t n_scored;
  const int64_t query  = blockIdx.x;
  const float* scores  = shortlist_scores + query * n_shortlist;
  const uint32_t* docs = shortlist + query * n_shortlist;
  if (threadIdx.x == 0) { n_scored = 0; }
  __syncthreads();
  uint32_t n_mine = 0;
  for (int64_t i = threadIdx.x; i < n_shortlist; i += blockDim.x) {
    const float score = scores[i];
    if (score == kNoScore) { continue; }
    n_mine++;
    int64_t rank = 0;
    for (int64_t j = 0; j < n_shortlist; j++) {
      const float other = scores[j];
      rank += other > score || (other == score && j < i);
    }
    if (rank < k) {
      neighbors[query * k + rank] = docs[i];
      distances[query * k + rank] = score;
    }
  }
  atomicAdd(&n_scored, n_mine);
  __syncthreads();
  for (int64_t rank = n_scored + threadIdx.x; rank < k; rank += blockDim.x) {
    neighbors[query * k + rank] = -1;
    distances[query * k + rank] = kNoScore;
  }
}

}  // namespace code_scores

/**
 * Computes the operands and factors of the query tokens for the code kernels (see
 * `query_code_operands_kernel`).
 *
 * @param[in] rotated `[n_tokens, padded_dim]` rotated query tokens of the batch
 * @param[in] block_offsets `[n_blocks + 1]` token range of every query block
 * @param[in] score_factors `[n_blocks, kQueryBlockTokens]` factor of every slot for its anchor
 *   scores, 0 for a padding slot
 * @param[in] score_unit inner product per unit of `score * factor`
 * @param[out] operands `[n_blocks, kQueryBlockTokens, n_operand_words, kCodeClasses]`, where
 *   `n_operand_words` is the number of code words rounded up to a multiple of `kCodeWords`
 * @param[out] factors `[n_blocks, kQueryBlockTokens, kCodeFactors]`
 */
inline void make_query_code_operands(raft::resources const& res,
                                     const float* rotated,
                                     int64_t padded_dim,
                                     const int64_t* block_offsets,
                                     int64_t n_blocks,
                                     int query_bits,
                                     const float* score_factors,
                                     float score_unit,
                                     uint32_t* operands,
                                     float* factors)
{
  constexpr int kWarpsPerBlock = 4;
  if (n_blocks == 0) { return; }
  RAFT_EXPECTS(query_bits >= 1 && query_bits <= kCodeQueryBits, "unsupported number of query bits");
  auto stream           = raft::resource::get_cuda_stream(res);
  const int64_t n_slots = n_blocks * kQueryBlockTokens;
  query_code_operands_kernel<<<static_cast<uint32_t>(
                                 raft::div_rounding_up_safe<int64_t>(n_slots, kWarpsPerBlock)),
                               kWarpsPerBlock * 32,
                               0,
                               stream.get()>>>(rotated,
                                               padded_dim,
                                               block_offsets,
                                               n_blocks,
                                               query_bits,
                                               score_factors,
                                               score_unit,
                                               operands,
                                               factors);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Checks the limits that the tiles of the code kernels put on their inputs. */
inline void check_code_kernel_inputs(const token_view& tokens,
                                     const query_block_view& queries,
                                     int64_t n_items)
{
  RAFT_EXPECTS(tokens.n_words >= 1 && tokens.n_words <= kMaxCodeWords,
               "the token codes are too long for the code kernels");
  RAFT_EXPECTS(queries.n_anchor_rows <= std::numeric_limits<uint32_t>::max(),
               "too many anchors for the code kernels");
  RAFT_EXPECTS(n_items < (int64_t{1} << 30), "too many documents to score in a batch");
}

/**
 * Scores the shortlisted documents of every query (see `code_scores_kernel`).
 *
 * @param[in] shortlist `[n_queries, n_shortlist]` documents or `kNoDoc`
 * @param[in] queries block ranges, anchor scores, code operands and code factors of the queries
 * @param[out] out `[n_queries, n_shortlist]` scores; `kNoScore` for an empty slot and for a
 *   document without tokens
 */
inline void compute_code_scores(raft::resources const& res,
                                const uint32_t* shortlist,
                                int64_t n_queries,
                                int64_t n_shortlist,
                                const token_view& tokens,
                                const query_block_view& queries,
                                float* out)
{
  using namespace code_scores;
  const int64_t n_items = n_queries * n_shortlist;
  if (n_items == 0) { return; }
  check_code_kernel_inputs(tokens, queries, n_items);
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<uint32_t> item_counter(
    1, stream, raft::resource::get_workspace_resource_ref(res));
  RAFT_CUDA_TRY(cudaMemsetAsync(item_counter.data(), 0, sizeof(uint32_t), stream.get()));
  const int n_warps = warps_per_block(kWarpBytes, kMaxWarps);
  // One thread block per multiprocessor, or fewer for a few items.
  const int64_t n_thread_blocks =
    std::min<int64_t>(raft::getMultiProcessorCount(),
                      raft::div_rounding_up_safe<int64_t>(n_items, n_warps * kClaimItems));
  const size_t shared_bytes = n_warps * kWarpBytes;
  launch_with_shared_memory(code_scores_kernel, shared_bytes, [&](auto kernel) {
    kernel<<<static_cast<uint32_t>(n_thread_blocks), n_warps * 32, shared_bytes, stream.get()>>>(
      shortlist,
      n_queries,
      n_shortlist,
      tokens.doc_offsets,
      tokens.labels,
      tokens.codes,
      tokens.n_words,
      tokens.scales,
      queries.query_blocks,
      queries.scores,
      queries.n_anchor_rows,
      queries.code_operands,
      queries.code_factors,
      item_counter.data(),
      out);
  });
}

/**
 * Writes the best `k` shortlisted documents of every query (see `select_neighbors_kernel`).
 *
 * @param[out] neighbors `[n_queries, k]` documents, best first, -1 after the last one
 * @param[out] distances `[n_queries, k]` their scores
 */
inline void select_neighbors(raft::resources const& res,
                             const uint32_t* shortlist,
                             const float* shortlist_scores,
                             int64_t n_queries,
                             int64_t n_shortlist,
                             int64_t k,
                             int64_t* neighbors,
                             float* distances)
{
  if (n_queries == 0 || k == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  code_scores::select_neighbors_kernel<<<static_cast<uint32_t>(n_queries), 256, 0, stream.get()>>>(
    shortlist, shortlist_scores, n_shortlist, k, neighbors, distances);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
