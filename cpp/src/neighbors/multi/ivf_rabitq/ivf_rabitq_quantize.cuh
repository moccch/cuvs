/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_rabitq_anchor_scores.cuh"
#include "ivf_rabitq_index_access.hpp"

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <cmath>
#include <cstdint>
#include <utility>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * 8-bit operands of the anchor score kernel (`ivf_rabitq_anchor_scores.cuh`).
 *
 * An anchor row is `round(anchor * anchor_scale)` with one scale for all anchors. A query token is
 * `round(token / |token| * s)`, where `s` is the largest scale of at most `kQueryCodeScale` that
 * keeps every coordinate in a signed byte and the Euclidean norm of the rounded row below
 * `kQueryTokenNormBound`. With the factor `|token| / s` of the
 * token, the inner product of an anchor and a token is about
 *
 *   score * factor * 2^kScoreShift / (multiplier * anchor_scale)
 *
 * where `score` is the byte the kernel stores and `multiplier` follows from the largest norm of
 * an anchor row.
 */

/** Largest scale of a quantized query token. */
inline constexpr float kQueryCodeScale = 254.0f;

/** Every `kAnchorSampleStride`-th anchor is scored first, to place the thresholds of a query. */
inline constexpr int64_t kAnchorSampleStride = 64;

/** Absolute value of element `i` of `values`. */
struct abs_value_op {
  const float* values;
  __device__ auto operator()(int64_t i) const -> float { return fabsf(values[i]); }
};

/** Number of tokens of document `doc`. */
struct doc_tokens_op {
  const int64_t* doc_offsets;
  __device__ auto operator()(int64_t doc) const -> int64_t
  {
    return doc_offsets[doc + 1] - doc_offsets[doc];
  }
};

/** Euclidean norm of row `row` of a matrix of signed bytes. */
struct row_code_norm_op {
  const int8_t* rows;
  int64_t score_dim;
  __device__ auto operator()(int64_t row) const -> float
  {
    float sum = 0;
    for (int64_t j = 0; j < score_dim; j++) {
      const auto v = static_cast<float>(rows[row * score_dim + j]);
      sum += v * v;
    }
    return sqrtf(sum);
  }
};

/**
 * Quantizes every `row_stride`-th anchor to a row of signed bytes; one thread per byte. Rows past
 * the last anchor and bytes past `dim` are zero.
 */
RAFT_KERNEL quantize_anchors_kernel(const float* __restrict__ anchors,  // [n_anchors, dim]
                                    int64_t n_anchors,
                                    int64_t dim,
                                    float scale,
                                    int64_t row_stride,
                                    int8_t* __restrict__ rows,  // [n_rows, score_dim]
                                    int64_t n_rows,
                                    int64_t score_dim)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_rows * score_dim) { return; }
  const int64_t anchor = (i / score_dim) * row_stride;
  const int64_t col    = i % score_dim;
  float value          = 0;
  if (anchor < n_anchors && col < dim) { value = anchors[anchor * dim + col] * scale; }
  rows[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(value, -127.0f), 127.0f)));
}

/** Inner product per unit of `score * factor` (see the top of this file). */
inline auto anchor_score_unit(const index& idx) -> float
{
  return static_cast<float>(static_cast<double>(1 << kScoreShift) /
                            (static_cast<double>(index_access::anchor_score_multiplier(idx)) *
                             index_access::anchor_code_scale(idx)));
}

/** Sets the number of tokens of the longest document of the index from its offsets. */
inline void update_max_doc_tokens(raft::resources const& res, index& idx)
{
  index_access::max_doc_tokens(idx) =
    thrust::transform_reduce(raft::resource::get_thrust_policy(res),
                             thrust::counting_iterator<int64_t>(0),
                             thrust::counting_iterator<int64_t>(idx.size()),
                             doc_tokens_op{idx.doc_offsets().data_handle()},
                             int64_t{0},
                             thrust::maximum<int64_t>());
}

/**
 * Derives the 8-bit rows of the anchors of the index from its centers: one matrix of all anchors
 * and one of every `kAnchorSampleStride`-th anchor, each padded with zero rows to a multiple of
 * 32 rows. The rows are padded with zeros to a multiple of `kScoreDimChunk` bytes.
 */
inline void update_anchor_codes(raft::resources const& res, index& idx)
{
  const int64_t n_anchors = idx.n_lists();
  const int64_t dim       = idx.dim();
  if (n_anchors == 0) { return; }
  auto stream             = raft::resource::get_cuda_stream(res);
  const auto& policy      = raft::resource::get_thrust_policy(res);
  const float* anchors    = idx.centers().data_handle();
  const int64_t n_rows    = raft::round_up_safe<int64_t>(n_anchors, 32);
  const int64_t n_samples = raft::div_rounding_up_safe<int64_t>(n_anchors, kAnchorSampleStride);
  const int64_t score_dim = raft::round_up_safe<int64_t>(dim, kScoreDimChunk);
  auto rows               = raft::make_device_matrix<int8_t, int64_t>(res, n_rows, score_dim);
  auto sample_rows        = raft::make_device_matrix<int8_t, int64_t>(
    res, raft::round_up_safe<int64_t>(n_samples, 32), score_dim);

  const float max_abs =
    thrust::transform_reduce(policy,
                             thrust::counting_iterator<int64_t>(0),
                             thrust::counting_iterator<int64_t>(n_anchors * dim),
                             abs_value_op{anchors},
                             0.0f,
                             thrust::maximum<float>());
  const float scale = max_abs > 0 ? 127.0f / max_abs : 1.0f;

  constexpr uint32_t kThreads = 256;
  const auto quantize         = [&](int64_t row_stride, raft::device_matrix<int8_t, int64_t>& out) {
    const int64_t n_values = out.extent(0) * score_dim;
    quantize_anchors_kernel<<<static_cast<uint32_t>(
                                raft::div_rounding_up_safe<int64_t>(n_values, kThreads)),
                                      kThreads,
                                      0,
                                      stream.get()>>>(
      anchors, n_anchors, dim, scale, row_stride, out.data_handle(), out.extent(0), score_dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  quantize(1, rows);
  quantize(kAnchorSampleStride, sample_rows);

  const float max_norm = thrust::transform_reduce(policy,
                                                  thrust::counting_iterator<int64_t>(0),
                                                  thrust::counting_iterator<int64_t>(n_rows),
                                                  row_code_norm_op{rows.data_handle(), score_dim},
                                                  0.0f,
                                                  thrust::maximum<float>());

  index_access::anchor_codes(idx)        = std::move(rows);
  index_access::anchor_sample_codes(idx) = std::move(sample_rows);
  index_access::anchor_code_scale(idx)   = scale;
  // The norm is rounded up, so that the multiplier lets no score leave a signed byte.
  index_access::anchor_score_multiplier(idx) =
    score_multiplier(std::ceil(static_cast<double>(max_norm) * (1.0 + 1e-6)));
}

/**
 * Quantizes the tokens of the query blocks to rows of signed bytes; one warp per token slot.
 *
 * Slot `t` of block `b` is token `block_offsets[b] + t` when the block has that many tokens. The
 * other slots are padding: zero rows with factor 0.
 */
template <typename T>
RAFT_KERNEL quantize_query_tokens_kernel(const T* __restrict__ tokens,  // [n_tokens, dim]
                                         int64_t dim,
                                         const int64_t* __restrict__ block_offsets,
                                         int64_t n_blocks,
                                         int8_t* __restrict__ rows,  // [n_blocks, 32, score_dim]
                                         int64_t score_dim,
                                         float* __restrict__ factors)  // [n_blocks, 32]
{
  constexpr int kWarpsPerBlock = 4;
  const int lane               = static_cast<int>(threadIdx.x) % 32;
  const int64_t slot =
    static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + static_cast<int>(threadIdx.x) / 32;
  if (slot >= n_blocks * kQueryBlockTokens) { return; }
  const int64_t block    = slot / kQueryBlockTokens;
  const int64_t token    = block_offsets[block] + slot % kQueryBlockTokens;
  const bool token_valid = token < block_offsets[block + 1];

  // A lane holds the words `lane`, `lane + 32`, ... of the row, four values each.
  const auto value = [&](int64_t col) {
    return token_valid && col < dim ? static_cast<float>(tokens[token * dim + col]) : 0.0f;
  };
  float sum     = 0;
  float max_abs = 0;
  for (int64_t word = lane; word < score_dim / 4; word += 32) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float v = value(4 * word + i);
      sum += v * v;
      max_abs = fmaxf(max_abs, fabsf(v));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
  }
  // Rounding adds at most `sqrt(dim) / 2` to the norm of the row.
  const float max_norm =
    fminf(kQueryCodeScale, kQueryTokenNormBound - 0.5f * sqrtf(static_cast<float>(dim)));
  const float norm  = sqrtf(sum);
  const float scale = max_abs > 0 ? fminf(max_norm, 127.0f * norm / max_abs) / norm : 0.0f;
  for (int64_t word = lane; word < score_dim / 4; word += 32) {
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int v = __float2int_rn(fminf(fmaxf(value(4 * word + i) * scale, -127.0f), 127.0f));
      packed |= (static_cast<uint32_t>(v) & 0xffu) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(rows + slot * score_dim + 4 * word) = packed;
  }
  if (lane == 0) { factors[slot] = scale > 0 ? 1.0f / scale : 0.0f; }
}

/**
 * Quantizes the tokens of the query blocks (see `quantize_query_tokens_kernel`).
 *
 * @param[in] tokens `[n_tokens, dim]` query tokens of the batch
 * @param[in] block_offsets `[n_blocks + 1]` token range of every query block
 * @param[out] rows `[n_blocks, kQueryBlockTokens, score_dim]`
 * @param[out] factors `[n_blocks, kQueryBlockTokens]`, 0 for a padding slot
 */
template <typename T>
void quantize_query_tokens(raft::resources const& res,
                           const T* tokens,
                           int64_t dim,
                           const int64_t* block_offsets,
                           int64_t n_blocks,
                           int8_t* rows,
                           int64_t score_dim,
                           float* factors)
{
  constexpr int kWarpsPerBlock = 4;
  const int64_t n_slots        = n_blocks * kQueryBlockTokens;
  if (n_slots == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  quantize_query_tokens_kernel<T>
    <<<static_cast<uint32_t>(raft::div_rounding_up_safe<int64_t>(n_slots, kWarpsPerBlock)),
       kWarpsPerBlock * 32,
       0,
       stream.get()>>>(tokens, dim, block_offsets, n_blocks, rows, score_dim, factors);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
