/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "chamfer_common.hpp"

#include <cuvs/core/cuda_fp16.hpp>

#include <raft/core/host_mdspan.hpp>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cuvs::neighbors::multi::detail {

/** Dimensions that one step of the inner products takes. */
inline constexpr int64_t kDimStep = 16;
/** Query tokens that are scored together against a document token. */
inline constexpr int64_t kTokenStep = 4;
/** Candidates of a query that a thread takes at a time. */
inline constexpr int64_t kCandidateStep = 4;

/** Copies `n` values of a token to floats. */
inline void to_float(const float* in, int64_t n, float* out) { std::copy_n(in, n, out); }

/** @copydoc to_float */
inline void to_float(const half* in, int64_t n, float* out)
{
  int64_t i = 0;
#if defined(__aarch64__)
  const auto* bits = reinterpret_cast<const uint16_t*>(in);
  for (; i + 8 <= n; i += 8) {
    const float16x8_t values = vreinterpretq_f16_u16(vld1q_u16(bits + i));
    vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(values)));
    vst1q_f32(out + i + 4, vcvt_high_f32_f16(values));
  }
#endif
  for (; i < n; i++) {
    out[i] = static_cast<float>(in[i]);
  }
}

/**
 * A token as `padded_dim` floats, the ones past `dim` zero: the token itself when it has this
 * form, else a copy in `buffer`. The values of `buffer` past `dim` must be zero.
 */
template <typename T>
auto padded_token(const T* token, int64_t dim, int64_t padded_dim, float* buffer) -> const float*
{
  if constexpr (std::is_same_v<T, float>) {
    if (dim == padded_dim) { return token; }
  }
  to_float(token, dim, buffer);
  return buffer;
}

/**
 * Raises `best[t]` to the inner product of the document token `token` and query token `t`, for
 * every token of the query.
 *
 * `kTokenStep` query tokens are taken together, so that the document token is read once for all
 * of them. A step past the last query token repeats it: `best` must hold a multiple of
 * `kTokenStep` values.
 */
inline void update_best(const float* token,  // [padded_dim]
                        const float* query,  // [n_query_tokens, padded_dim]
                        int64_t n_query_tokens,
                        int64_t padded_dim,
                        float* best)
{
  for (int64_t first = 0; first < n_query_tokens; first += kTokenStep) {
    const float* y[kTokenStep];
    for (int64_t b = 0; b < kTokenStep; b++) {
      y[b] = query + std::min(first + b, n_query_tokens - 1) * padded_dim;
    }
#if defined(__aarch64__)
    float32x4_t sums[kTokenStep][kDimStep / 4];
    for (auto& token_sums : sums) {
      for (auto& sum : token_sums) {
        sum = vdupq_n_f32(0.0f);
      }
    }
    for (int64_t j = 0; j < padded_dim; j += kDimStep) {
      float32x4_t x[kDimStep / 4];
      for (int64_t i = 0; i < kDimStep / 4; i++) {
        x[i] = vld1q_f32(token + j + 4 * i);
      }
      for (int64_t b = 0; b < kTokenStep; b++) {
        for (int64_t i = 0; i < kDimStep / 4; i++) {
          sums[b][i] = vfmaq_f32(sums[b][i], x[i], vld1q_f32(y[b] + j + 4 * i));
        }
      }
    }
    float32x4_t lanes[kTokenStep];
    for (int64_t b = 0; b < kTokenStep; b++) {
      lanes[b] = vaddq_f32(vaddq_f32(sums[b][0], sums[b][1]), vaddq_f32(sums[b][2], sums[b][3]));
    }
    // Two pairwise additions leave the inner product of every query token in one lane.
    const float32x4_t products =
      vpaddq_f32(vpaddq_f32(lanes[0], lanes[1]), vpaddq_f32(lanes[2], lanes[3]));
    vst1q_f32(best + first, vmaxq_f32(vld1q_f32(best + first), products));
#else
    // One sum per dimension of a step lets the compiler vectorize the loop without reordering.
    float sums[kTokenStep][kDimStep] = {};
    for (int64_t j = 0; j < padded_dim; j += kDimStep) {
      for (int64_t b = 0; b < kTokenStep; b++) {
        for (int64_t i = 0; i < kDimStep; i++) {
          sums[b][i] += token[j + i] * y[b][j + i];
        }
      }
    }
    for (int64_t b = 0; b < kTokenStep; b++) {
      best[first + b] =
        std::max(best[first + b], std::accumulate(sums[b], sums[b] + kDimStep, 0.0f));
    }
#endif
  }
}

/**
 * Inner products of `kTokenStep` pairs of vectors of `padded_dim` floats: `out[b]` is the inner
 * product of `x[b]` and `y[b]`.
 */
inline void inner_products(const float* const* x,
                           const float* const* y,
                           int64_t padded_dim,
                           float* out)
{
#if defined(__aarch64__)
  float32x4_t sums[kTokenStep][kDimStep / 4];
  for (auto& pair_sums : sums) {
    for (auto& sum : pair_sums) {
      sum = vdupq_n_f32(0.0f);
    }
  }
  for (int64_t j = 0; j < padded_dim; j += kDimStep) {
    for (int64_t b = 0; b < kTokenStep; b++) {
      for (int64_t i = 0; i < kDimStep / 4; i++) {
        sums[b][i] =
          vfmaq_f32(sums[b][i], vld1q_f32(x[b] + j + 4 * i), vld1q_f32(y[b] + j + 4 * i));
      }
    }
  }
  float32x4_t lanes[kTokenStep];
  for (int64_t b = 0; b < kTokenStep; b++) {
    lanes[b] = vaddq_f32(vaddq_f32(sums[b][0], sums[b][1]), vaddq_f32(sums[b][2], sums[b][3]));
  }
  vst1q_f32(out, vpaddq_f32(vpaddq_f32(lanes[0], lanes[1]), vpaddq_f32(lanes[2], lanes[3])));
#else
  float sums[kTokenStep][kDimStep] = {};
  for (int64_t j = 0; j < padded_dim; j += kDimStep) {
    for (int64_t b = 0; b < kTokenStep; b++) {
      for (int64_t i = 0; i < kDimStep; i++) {
        sums[b][i] += x[b][j + i] * y[b][j + i];
      }
    }
  }
  for (int64_t b = 0; b < kTokenStep; b++) {
    out[b] = std::accumulate(sums[b], sums[b] + kDimStep, 0.0f);
  }
#endif
}

/**
 * Validates the inputs, scores every (query, candidate) pair and selects the best `k`.
 *
 * The threads share the work in steps of `kCandidateStep` candidates of a query. The tokens of a
 * candidate are read once, in the order of the dataset, and every one of them is scored against
 * all the tokens of the query while it is in the cache.
 */
template <typename T>
void refine_host(
  raft::host_matrix_view<const T, int64_t, raft::row_major> tokens,
  raft::host_vector_view<const int64_t, int64_t> doc_offsets,
  raft::host_matrix_view<const T, int64_t, raft::row_major> query_tokens,
  raft::host_vector_view<const int64_t, int64_t> query_offsets,
  raft::host_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
  raft::host_matrix_view<int64_t, int64_t, raft::row_major> indices,
  raft::host_matrix_view<float, int64_t, raft::row_major> distances)
{
  const int64_t n_queries    = neighbor_candidates.extent(0);
  const int64_t n_candidates = neighbor_candidates.extent(1);
  const int64_t k            = indices.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "multi::refine_host(n_queries = %zu, n_candidates = %zu, k = %zu)",
    static_cast<size_t>(n_queries),
    static_cast<size_t>(n_candidates),
    static_cast<size_t>(k));

  check_refine_inputs(tokens.extents(),
                      doc_offsets.extents(),
                      query_tokens.extents(),
                      query_offsets.extents(),
                      neighbor_candidates.extents(),
                      indices.extents(),
                      distances.extents());
  check_offsets(doc_offsets, tokens.extent(0), "doc_offsets");
  check_offsets(query_offsets, query_tokens.extent(0), "query_offsets");
  if (n_queries == 0) { return; }

  const int64_t n_docs     = doc_offsets.extent(0) - 1;
  const int64_t dim        = tokens.extent(1);
  const int64_t padded_dim = raft::round_up_safe<int64_t>(dim, kDimStep);
  const int64_t n_steps    = raft::div_rounding_up_safe<int64_t>(n_candidates, kCandidateStep);
  std::vector<float> scores(n_queries * n_candidates);  // [n_queries, n_candidates]

#pragma omp parallel
  {
    std::vector<float> query_buffer;              // [n_query_tokens, padded_dim]
    std::vector<float> token_buffer(padded_dim);  // [padded_dim]
    std::vector<float> best;                      // one per query token
    std::vector<int64_t> order(n_candidates);
    int64_t current_query = -1;
    const float* query    = nullptr;

#pragma omp for schedule(dynamic)
    for (int64_t step = 0; step < n_queries * n_steps; step++) {
      const int64_t q              = step / n_steps;
      const int64_t n_query_tokens = query_offsets(q + 1) - query_offsets(q);
      if (q != current_query) {
        current_query       = q;
        const T* query_rows = query_tokens.data_handle() + query_offsets(q) * dim;
        query               = nullptr;
        if constexpr (std::is_same_v<T, float>) {
          if (dim == padded_dim) { query = query_rows; }
        }
        if (query == nullptr) {
          query_buffer.resize(std::max<size_t>(query_buffer.size(), n_query_tokens * padded_dim));
          for (int64_t t = 0; t < n_query_tokens; t++) {
            to_float(query_rows + t * dim, dim, query_buffer.data() + t * padded_dim);
          }
          query = query_buffer.data();
        }
        best.resize(raft::round_up_safe<int64_t>(n_query_tokens, kTokenStep));
      }

      const int64_t first = (step % n_steps) * kCandidateStep;
      for (int64_t c = first; c < std::min(n_candidates, first + kCandidateStep); c++) {
        const int64_t doc = neighbor_candidates(q, c);
        float score       = kNoScore;
        // A slot without a document and a document without tokens have no score.
        if (doc >= 0 && doc < n_docs && doc_offsets(doc) < doc_offsets(doc + 1)) {
          std::fill(best.begin(), best.end(), kNoScore);
          for (int64_t t = doc_offsets(doc); t < doc_offsets(doc + 1); t++) {
            const float* token =
              padded_token(tokens.data_handle() + t * dim, dim, padded_dim, token_buffer.data());
            update_best(token, query, n_query_tokens, padded_dim, best.data());
          }
          score = std::accumulate(best.begin(), best.begin() + n_query_tokens, 0.0f);
        }
        scores[q * n_candidates + c] = score;
      }
    }

#pragma omp for
    for (int64_t q = 0; q < n_queries; q++) {
      const float* query_scores = scores.data() + q * n_candidates;
      std::iota(order.begin(), order.end(), int64_t{0});
      std::partial_sort(
        order.begin(), order.begin() + k, order.end(), [query_scores](int64_t a, int64_t b) {
          return query_scores[a] != query_scores[b] ? query_scores[a] > query_scores[b] : a < b;
        });
      for (int64_t j = 0; j < k; j++) {
        indices(q, j)   = neighbor_candidates(q, order[j]);
        distances(q, j) = query_scores[order[j]];
      }
    }
  }
}

}  // namespace cuvs::neighbors::multi::detail
