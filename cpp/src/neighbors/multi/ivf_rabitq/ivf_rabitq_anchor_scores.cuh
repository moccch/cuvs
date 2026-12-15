/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_rabitq_common.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/arch.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * Scores of every query token with every anchor, computed on the tensor cores from 8-bit operands
 * and kept as one signed byte per score.
 *
 * Tokens and anchors are rows of signed bytes, padded with zeros to a multiple of
 * `kScoreDimChunk`, so the inner product of a token and an anchor is an exact 32-bit integer. The
 * kernel stores
 *
 *   score = (inner_product * multiplier + 2^23) >> 24
 *
 * as `scores[(block * n_anchor_rows + anchor) * kQueryBlockTokens + token]`: the scores of an
 * anchor with the 32 tokens of a query block are one 32-byte row. The caller chooses `multiplier`
 * such that every score fits a signed byte (see `score_multiplier`).
 *
 * With thresholds, the kernel also marks the anchors of every query block: bit `anchor % 32` of
 * `marks[block * n_mark_words + anchor / 32]` is set when the score of the anchor reaches the
 * threshold of at least one token of the block. Every word of `marks` is written.
 */

/** Bytes of a token or anchor row that one pass of the tensor-core product takes. */
inline constexpr int kScoreDimChunk = 32 * 4;
/** Anchors of one tile of the tensor-core product. The anchor array is padded to a multiple. */
inline constexpr int kAnchorTileRows = 16;
/** Bits the product of an inner product and the multiplier is shifted by. */
inline constexpr int kScoreShift = 24;
/** Bound on the Euclidean norm of a quantized query token (see `quantize_query_tokens`). */
inline constexpr int kQueryTokenNormBound = 260;

/**
 * Largest multiplier for which no score leaves `[-127, 127]`, given the largest Euclidean norm of
 * a quantized anchor row.
 */
inline auto score_multiplier(double max_anchor_norm) -> int32_t
{
  const double bound = std::max(1.0, max_anchor_norm) * kQueryTokenNormBound;
  return static_cast<int32_t>(127.0 * static_cast<double>(1 << kScoreShift) / bound);
}

namespace anchor_scores {

/**
 * Largest number of warps of a thread block: as many as fit a multiprocessor with the registers
 * the kernel uses. Every warp is an independent unit of work.
 */
inline constexpr int kMaxWarps = 12;
/** Query blocks of one warp. */
inline constexpr int kWarpQueryBlocks = 2;
/** Column tiles of one warp: 8 token columns each. */
inline constexpr int kColumnTiles = kWarpQueryBlocks * kQueryBlockTokens / 8;
/** Steps of 32 bytes along a chunk of a row. */
inline constexpr int kSteps = kScoreDimChunk / 32;
/**
 * Pieces a warp holds in shared memory: the one in use and the ones being copied. A piece is one
 * chunk of the rows of an anchor tile.
 */
inline constexpr int kStages = 4;
/** Bytes between rows in shared memory; the padding keeps the row loads free of bank conflicts. */
inline constexpr int kRowStride = kScoreDimChunk + 16;
/** Bytes of a piece in shared memory. */
inline constexpr int kPieceBytes = kAnchorTileRows * kRowStride;
/** Shared memory of one warp, in bytes. */
inline constexpr size_t kWarpBytes = static_cast<size_t>(kStages) * kPieceBytes;
static_assert(kWarpBytes <= kMinSharedMemoryPerBlock);

#if CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE

/** `mma.sync.m16n8k32` on signed bytes with 32-bit accumulation. */
__device__ inline void mma_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/**
 * `ldmatrix` fragment loads. Each of the 8x8 tiles is 8 rows of 16 bytes; a lane gets the 4 bytes
 * `4 * (lane % 4)` of row `lane / 4` of every tile, which is the layout of the mma operands.
 */
__device__ inline void ldmatrix_x4(uint32_t (&d)[4], const uint8_t* addr)
{
  const auto a = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a));
}

/** 16-byte async global-to-shared copy. */
__device__ inline void cp_async_16(uint8_t* dst, const int8_t* src)
{
  const auto d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

/** The high bytes of four words as one word, first word in the low byte. */
__device__ inline auto pack_high_bytes(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
  -> uint32_t
{
  return __byte_perm(__byte_perm(w0, w1, 0x0073), __byte_perm(w2, w3, 0x0073), 0x5410);
}

/** Sets bit 7 of every byte where the signed byte of `x` is at least the one of `y`. */
__device__ inline auto signed_bytes_ge(uint32_t x, uint32_t y) -> uint32_t
{
  constexpr uint32_t kHigh = 0x80808080u;
  // Bit 7 of every byte of `low` compares the low 7 bits; no borrow crosses a byte.
  const uint32_t low = (x | kHigh) - (y & ~kHigh);
  return (~x & y) | (~(x ^ y) & low);
}

#endif  // CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE

/**
 * One warp scores `kWarpQueryBlocks` query blocks against a contiguous range of anchor tiles.
 *
 * The anchor tiles stream through a ring of `kStages` pieces in shared memory that only this warp
 * reads, so the warps of a thread block never wait for each other. The 64 token columns of the
 * warp are mma operands in registers: for rows of one chunk they stay there for the whole kernel,
 * for longer rows (`Chunked`) the chunk of the piece is loaded before its products. The tokens are
 * permuted onto the mma columns such that a lane holds 16 consecutive tokens of one query block
 * for each of its two anchor rows: column `8 * tile + 2 * (lane % 4) + i` is token
 * `16 * (lane % 2) + 2 * tile + i` of block `(lane % 4) / 2`. A lane then stores its scores of an
 * anchor as one 16-byte half of the row.
 *
 * Work unit `u` is range `u % n_ranges` of `tiles_per_range` anchor tiles and the query blocks
 * `kWarpQueryBlocks * (u / n_ranges)` and following.
 */
template <bool Mark, bool Chunked>
RAFT_KERNEL __launch_bounds__(kMaxWarps * 32, 1) anchor_scores_kernel(
  const int8_t* __restrict__ anchors,  // [n_anchor_rows, score_dim]
  int64_t n_anchors,
  int64_t n_anchor_rows,
  int64_t score_dim,
  const int8_t* __restrict__ tokens,  // [n_blocks, kQueryBlockTokens, score_dim]
  int64_t n_blocks,
  int32_t multiplier,
  const int8_t* __restrict__ thresholds,  // [n_blocks, kQueryBlockTokens]
  int64_t n_ranges,
  int64_t tiles_per_range,
  int8_t* __restrict__ scores,   // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  uint32_t* __restrict__ marks,  // [n_blocks, n_mark_words]
  int64_t n_mark_words)
{
#if !CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE
  // Stub for targets before sm_80; `search_arch_problem` keeps a launch from getting here.
  return;
#else
  extern __shared__ __align__(16) uint8_t shared_tiles[];
  const int warp     = static_cast<int>(threadIdx.x) / 32;
  const int lane     = static_cast<int>(threadIdx.x) % 32;
  const int64_t unit = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + warp;
  const int64_t pair = unit / n_ranges;
  if (pair * kWarpQueryBlocks >= n_blocks) { return; }
  const int64_t n_tiles    = n_anchor_rows / kAnchorTileRows;
  const int64_t tile_begin = (unit % n_ranges) * tiles_per_range;
  const int64_t tile_end   = min(n_tiles, tile_begin + tiles_per_range);
  const int n_chunks       = static_cast<int>(score_dim / kScoreDimChunk);
  uint8_t* ring            = shared_tiles + static_cast<size_t>(warp) * kWarpBytes;

  const int group       = lane / 4;  // the lane's anchor rows of a tile are `group` and `group + 8`
  const int quad        = lane % 4;  // the lane's 16 tokens
  const int64_t block   = pair * kWarpQueryBlocks + quad / 2;
  const int token_begin = 16 * (quad % 2);
  const bool block_valid = block < n_blocks;

  // The operands of the lane for a chunk of the token rows: of the token of column `group` of
  // every column tile, the bytes `4 * quad` and following of both halves of every step.
  uint32_t token_operands[kColumnTiles][kSteps][2];
  const int64_t column_block     = pair * kWarpQueryBlocks + group / 4;
  const auto load_token_operands = [&](int chunk) {
#pragma unroll
    for (int j = 0; j < kColumnTiles; j++) {
      const int token   = 16 * ((group / 2) % 2) + 2 * j + group % 2;
      const int8_t* row = tokens + (column_block * kQueryBlockTokens + token) * score_dim +
                          chunk * kScoreDimChunk + 4 * quad;
#pragma unroll
      for (int s = 0; s < kSteps; s++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          token_operands[j][s][h] = column_block < n_blocks
                                      ? *reinterpret_cast<const uint32_t*>(row + 32 * s + 16 * h)
                                      : 0u;
        }
      }
    }
  };
  load_token_operands(0);

  uint4 threshold_words = make_uint4(0u, 0u, 0u, 0u);
  if (Mark && block_valid) {
    threshold_words =
      *reinterpret_cast<const uint4*>(thresholds + block * kQueryBlockTokens + token_begin);
  }

  // A piece is 128 parts of 16 bytes, 4 per lane. The pieces of a tile follow each other.
  const auto n_pieces = static_cast<uint32_t>((tile_end - tile_begin) * n_chunks);
  int64_t part_offsets[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int part  = lane + 32 * i;
    part_offsets[i] = (part / 8) * score_dim + 16 * (part % 8);
  }
  const int8_t* next_piece = anchors + tile_begin * kAnchorTileRows * score_dim;
  int next_chunk           = 0;
  uint32_t n_issued        = 0;
  const auto issue_piece   = [&]() {
    if (n_issued < n_pieces) {
      uint8_t* dst = ring + (n_issued % kStages) * kPieceBytes;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int part = lane + 32 * i;
        cp_async_16(dst + (part / 8) * kRowStride + 16 * (part % 8), next_piece + part_offsets[i]);
      }
      // The next chunk of these rows, or the first chunk of the rows of the next tile.
      next_piece += kScoreDimChunk;
      if (!Chunked || ++next_chunk == n_chunks) {
        next_chunk = 0;
        next_piece += (kAnchorTileRows - 1) * score_dim;
      }
    }
    n_issued++;
    asm volatile("cp.async.commit_group;\n");
  };
#pragma unroll
  for (int i = 0; i < kStages - 1; i++) {
    issue_piece();
  }

  const int a_row    = lane % 8 + 8 * ((lane / 8) % 2);
  const int a_offset = 16 * (lane / 16);
  int64_t tile       = tile_begin;
  int chunk          = 0;
  int32_t acc[kColumnTiles][4];
  for (uint32_t piece = 0; piece < n_pieces; piece++) {
    issue_piece();
    asm volatile("cp.async.wait_group 3;\n");
    static_assert(kStages - 1 == 3,
                  "the wait above leaves the copies of kStages - 1 pieces in flight");
    __syncwarp();
    const uint8_t* current = ring + (piece % kStages) * kPieceBytes;

    if (Chunked) { load_token_operands(chunk); }
    if (!Chunked || chunk == 0) {
#pragma unroll
      for (int j = 0; j < kColumnTiles; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          acc[j][e] = 0;
        }
      }
    }
#pragma unroll
    for (int s = 0; s < kSteps; s++) {
      uint32_t anchor_operand[4];
      ldmatrix_x4(anchor_operand, current + a_row * kRowStride + 32 * s + a_offset);
#pragma unroll
      for (int j = 0; j < kColumnTiles; j++) {
        mma_m16n8k32(acc[j], anchor_operand, token_operands[j][s]);
      }
    }
    // The other lanes still read this piece; the slot is refilled only after the next barrier.
    __syncwarp();
    if (Chunked && ++chunk < n_chunks) { continue; }
    chunk = 0;

    // The scores of the lane's two anchor rows: 16 bytes each, tokens in order. The high byte of
    // the rounded product is the score.
    uint32_t row_marks = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int64_t anchor = tile * kAnchorTileRows + group + 8 * h;
      uint32_t words[4];
      uint32_t reached = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t product[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          product[e] = static_cast<uint32_t>(acc[2 * i + e / 2][2 * h + e % 2] * multiplier +
                                             (1 << (kScoreShift - 1)));
        }
        words[i] = pack_high_bytes(product[0], product[1], product[2], product[3]);
      }
      if (block_valid) {
        *reinterpret_cast<uint4*>(scores + (block * n_anchor_rows + anchor) * kQueryBlockTokens +
                                  token_begin) = make_uint4(words[0], words[1], words[2], words[3]);
      }
      if (Mark) {
        reached = signed_bytes_ge(words[0], threshold_words.x) |
                  signed_bytes_ge(words[1], threshold_words.y) |
                  signed_bytes_ge(words[2], threshold_words.z) |
                  signed_bytes_ge(words[3], threshold_words.w);
        if ((reached & 0x80808080u) != 0 && anchor < n_anchors) {
          row_marks |= 1u << (group + 8 * h);
        }
      }
    }
    if (Mark) {
      // A warp holds 16 anchors of 2 query blocks: half a word of the marks of each.
      const uint32_t both = __reduce_or_sync(0xffffffffu, row_marks << (16 * (quad / 2)));
      if (lane < kWarpQueryBlocks && pair * kWarpQueryBlocks + lane < n_blocks) {
        auto* half_words =
          reinterpret_cast<uint16_t*>(marks + (pair * kWarpQueryBlocks + lane) * n_mark_words);
        half_words[tile] = static_cast<uint16_t>(both >> (16 * lane));
      }
    }
    tile++;
  }
#endif
}

}  // namespace anchor_scores

/**
 * Why the search kernels cannot run on the current device with this build of the library; empty
 * when they can. The device must be sm_80 or newer with `kMinSharedMemoryPerBlock` of shared
 * memory per thread block, and the library must carry an image of the kernels for such an
 * architecture.
 */
inline auto search_arch_problem() -> std::string
{
  const auto cc = raft::getComputeCapability();
  if (cc.first * 10 + cc.second < 80) {
    return "requires a GPU of compute capability 8.0 or newer; this device reports " +
           std::to_string(cc.first) + "." + std::to_string(cc.second);
  }
  if (max_shared_memory_per_block() < kMinSharedMemoryPerBlock) {
    return "requires " + std::to_string(kMinSharedMemoryPerBlock >> 10) +
           " KiB of shared memory per thread block; this device has " +
           std::to_string(max_shared_memory_per_block() >> 10) + " KiB";
  }
  const auto image = raft::util::arch::kernel_virtual_arch(
    reinterpret_cast<void*>(anchor_scores::anchor_scores_kernel<true, false>));
  if (!raft::util::arch::SM_range(raft::util::arch::SM_80(), raft::util::arch::SM_future())
         .contains(image)) {
    return "this build of libcuvs carries no sm_80-or-newer image of the search kernels";
  }
  return {};
}

/**
 * Scores `n_blocks` query blocks against all anchors (see the top of this file).
 *
 * @param[in] anchors `[n_anchor_rows, score_dim]`, rows from `n_anchors` on are zero;
 *   `n_anchor_rows` is a multiple of 32
 * @param[in] score_dim bytes of a row, a multiple of `kScoreDimChunk`
 * @param[in] tokens `[n_blocks, kQueryBlockTokens, score_dim]`, 4-byte aligned
 * @param[in] thresholds `[n_blocks, kQueryBlockTokens]`, or null to compute no marks
 * @param[out] scores `[n_blocks, n_anchor_rows, kQueryBlockTokens]`, 16-byte aligned
 * @param[out] marks `[n_blocks, n_anchor_rows / 32]`; not accessed without thresholds
 */
inline void compute_anchor_scores(raft::resources const& res,
                                  const int8_t* anchors,
                                  int64_t n_anchors,
                                  int64_t n_anchor_rows,
                                  int64_t score_dim,
                                  const int8_t* tokens,
                                  int64_t n_blocks,
                                  int32_t multiplier,
                                  const int8_t* thresholds,
                                  int8_t* scores,
                                  uint32_t* marks)
{
  using namespace anchor_scores;
  if (n_blocks == 0 || n_anchor_rows == 0) { return; }
  RAFT_EXPECTS(n_anchor_rows % 32 == 0, "the anchor rows must be padded to a multiple of 32");
  RAFT_EXPECTS(score_dim > 0 && score_dim % kScoreDimChunk == 0,
               "the rows must be padded to a multiple of %d bytes",
               kScoreDimChunk);
  const int64_t n_tiles = n_anchor_rows / kAnchorTileRows;
  RAFT_EXPECTS(n_tiles * (score_dim / kScoreDimChunk) < (int64_t{1} << 31),
               "too many anchors for one kernel launch");
  const int64_t n_pairs = raft::div_rounding_up_safe<int64_t>(n_blocks, kWarpQueryBlocks);
  // About two thread blocks per multiprocessor, each warp on a whole range of tiles; no range is
  // empty.
  const int n_warps          = warps_per_block(kWarpBytes, kMaxWarps);
  const size_t shared_bytes  = n_warps * kWarpBytes;
  const int64_t wanted_units = 2 * n_warps * static_cast<int64_t>(raft::getMultiProcessorCount());
  const int64_t tiles_per_range = raft::div_rounding_up_safe<int64_t>(
    n_tiles, std::clamp<int64_t>(wanted_units / n_pairs, 1, n_tiles));
  const int64_t n_ranges        = raft::div_rounding_up_safe<int64_t>(n_tiles, tiles_per_range);
  const int64_t n_thread_blocks = raft::div_rounding_up_safe<int64_t>(n_pairs * n_ranges, n_warps);

  auto stream       = raft::resource::get_cuda_stream(res);
  const auto launch = [&](auto kernel) {
    launch_with_shared_memory(kernel, shared_bytes, [&](auto launched) {
      const auto grid_size = static_cast<uint32_t>(n_thread_blocks);
      launched<<<grid_size, n_warps * 32, shared_bytes, stream.get()>>>(anchors,
                                                                        n_anchors,
                                                                        n_anchor_rows,
                                                                        score_dim,
                                                                        tokens,
                                                                        n_blocks,
                                                                        multiplier,
                                                                        thresholds,
                                                                        n_ranges,
                                                                        tiles_per_range,
                                                                        scores,
                                                                        marks,
                                                                        n_anchor_rows / 32);
    });
  };
  // Rows of one chunk take the instance without the code for further chunks.
  const bool chunked = score_dim > kScoreDimChunk;
  if (thresholds != nullptr) {
    chunked ? launch(anchor_scores_kernel<true, true>) : launch(anchor_scores_kernel<true, false>);
  } else {
    chunked ? launch(anchor_scores_kernel<false, true>)
            : launch(anchor_scores_kernel<false, false>);
  }
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
