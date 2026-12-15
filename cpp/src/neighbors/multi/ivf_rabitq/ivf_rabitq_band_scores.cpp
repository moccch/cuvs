/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_rabitq_band_scores.hpp"

#include "../detail/refine_host.hpp"
#include "ivf_rabitq_query_blocks.hpp"

#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

namespace {

using cuvs::neighbors::multi::detail::inner_products;
using cuvs::neighbors::multi::detail::kCandidateStep;
using cuvs::neighbors::multi::detail::kDimStep;
using cuvs::neighbors::multi::detail::kNoScore;
using cuvs::neighbors::multi::detail::kTokenStep;
using cuvs::neighbors::multi::detail::padded_token;
using cuvs::neighbors::multi::detail::to_float;

/**
 * The threads share the work in steps of `kCandidateStep` finalists of a query.
 *
 * The bands of a finalist for a query block name few of its tokens, most of them for several
 * query tokens. They are turned into one mask of query tokens per named document token, and the
 * named tokens are read once, in the order of the dataset. A document token is scored against
 * `kTokenStep` of its query tokens at a time; the one to three query tokens it has left are
 * scored together with the ones left by the following document tokens.
 */
template <typename T>
void score_bands_impl(raft::host_matrix_view<const T, int64_t, raft::row_major> tokens,
                      raft::host_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                      raft::host_vector_view<const int64_t, int64_t> query_offsets,
                      raft::host_vector_view<const int64_t, int64_t> query_blocks,
                      const host_bands& bands,
                      raft::host_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                      raft::host_matrix_view<float, int64_t, raft::row_major> distances)
{
  const int64_t n_queries   = neighbors.extent(0);
  const int64_t k           = neighbors.extent(1);
  const int64_t n_finalists = bands.n_finalists;
  const int64_t dim         = tokens.extent(1);
  const int64_t padded_dim  = raft::round_up_safe<int64_t>(dim, kDimStep);
  const int64_t n_steps     = raft::div_rounding_up_safe<int64_t>(n_finalists, kCandidateStep);
  std::vector<float> scores(n_queries * n_finalists);  // [n_queries, n_finalists]

#pragma omp parallel
  {
    std::vector<float> query_buffer;  // [n_query_tokens, padded_dim]
    // A document token with query tokens left stays in one of the first `kTokenStep` buffers
    // until they are scored.
    std::vector<float> token_buffers((kTokenStep + 1) * padded_dim);
    std::vector<uint32_t> masks;         // query tokens of every token of the document
    std::vector<uint32_t> named;         // one bit per token of the document
    std::vector<uint32_t> named_tokens;  // the named tokens in ascending order
    std::vector<int64_t> order(n_finalists);
    float best[kQueryBlockTokens];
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
      }

      const int64_t first = (step % n_steps) * kCandidateStep;
      for (int64_t c = first; c < std::min(n_finalists, first + kCandidateStep); c++) {
        const int64_t finalist = q * n_finalists + c;
        float score            = 0.0f;
        bool has_band          = false;
        for (int64_t block = query_blocks(q);
             bands.finalists[finalist] >= 0 && block < query_blocks(q + 1);
             block++) {
          const int64_t row    = block * n_finalists + c;
          const uint8_t* sizes = bands.band_sizes + row * kQueryBlockTokens;
          const uint32_t* band = bands.band_tokens + bands.band_begins[row];
          const T* doc_tokens  = tokens.data_handle() + bands.finalist_begins[finalist] * dim;
          const float* block_query =
            query + (block - query_blocks(q)) * kQueryBlockTokens * padded_dim;

          // The mask of query tokens of every named token of the document.
          uint32_t n_doc_tokens = 0;
          for (int t = 0; t < kQueryBlockTokens; t++) {
            for (int i = 0; i < sizes[t]; i++) {
              const uint32_t token = *band++;
              if (token >= masks.size()) {
                masks.resize(raft::round_up_safe<size_t>(2 * static_cast<size_t>(token) + 1, 32),
                             0u);
                named.resize(masks.size() / 32, 0u);
              }
              masks[token] |= 1u << t;
              named[token / 32] |= 1u << (token % 32);
              n_doc_tokens = std::max(n_doc_tokens, token + 1);
            }
          }
          if (n_doc_tokens == 0) { continue; }
          has_band = true;
          named_tokens.clear();
          for (uint32_t word = 0; 32 * word < n_doc_tokens; word++) {
            for (uint32_t bits = named[word]; bits != 0; bits &= bits - 1) {
              named_tokens.push_back(32 * word + static_cast<uint32_t>(std::countr_zero(bits)));
            }
            named[word] = 0;
          }

          std::fill(best, best + kQueryBlockTokens, kNoScore);
          const float* x[kTokenStep];
          const float* y[kTokenStep];
          int pair_tokens[kTokenStep];
          float products[kTokenStep];
          int n_pairs            = 0;
          int next_buffer        = 0;
          const auto score_pairs = [&](int n) {
            inner_products(x, y, padded_dim, products);
            for (int b = 0; b < n; b++) {
              best[pair_tokens[b]] = std::max(best[pair_tokens[b]], products[b]);
            }
          };
          for (const uint32_t token : named_tokens) {
            uint32_t mask    = masks[token];
            masks[token]     = 0;
            const int n_left = std::popcount(mask) % kTokenStep;
            float* buffer    = token_buffers.data() +
                            (n_left != 0 ? next_buffer++ % kTokenStep : kTokenStep) * padded_dim;
            const float* row_values =
              padded_token(doc_tokens + static_cast<int64_t>(token) * dim, dim, padded_dim, buffer);
            // The steps of `kTokenStep` query tokens of this document token.
            while (std::popcount(mask) >= kTokenStep) {
              const float* own_x[kTokenStep];
              const float* own_y[kTokenStep];
              int own_tokens[kTokenStep];
              for (int b = 0; b < kTokenStep; b++) {
                own_tokens[b] = std::countr_zero(mask);
                mask &= mask - 1;
                own_x[b] = row_values;
                own_y[b] = block_query + own_tokens[b] * padded_dim;
              }
              inner_products(own_x, own_y, padded_dim, products);
              for (int b = 0; b < kTokenStep; b++) {
                best[own_tokens[b]] = std::max(best[own_tokens[b]], products[b]);
              }
            }
            for (; mask != 0; mask &= mask - 1) {
              pair_tokens[n_pairs] = std::countr_zero(mask);
              x[n_pairs]           = row_values;
              y[n_pairs]           = block_query + pair_tokens[n_pairs] * padded_dim;
              if (++n_pairs == kTokenStep) {
                score_pairs(kTokenStep);
                n_pairs = 0;
              }
            }
          }
          if (n_pairs > 0) {
            // The pairs past the last one repeat the first and are ignored.
            for (int b = n_pairs; b < kTokenStep; b++) {
              x[b] = x[0];
              y[b] = y[0];
            }
            score_pairs(n_pairs);
          }
          for (int t = 0; t < kQueryBlockTokens; t++) {
            if (sizes[t] > 0) { score += best[t]; }
          }
        }
        scores[finalist] = has_band ? score : kNoScore;
      }
    }

#pragma omp for
    for (int64_t q = 0; q < n_queries; q++) {
      const float* query_scores = scores.data() + q * n_finalists;
      std::iota(order.begin(), order.end(), int64_t{0});
      std::partial_sort(
        order.begin(), order.begin() + k, order.end(), [query_scores](int64_t a, int64_t b) {
          return query_scores[a] != query_scores[b] ? query_scores[a] > query_scores[b] : a < b;
        });
      for (int64_t j = 0; j < k; j++) {
        const float score = query_scores[order[j]];
        neighbors(q, j)   = score != kNoScore ? bands.finalists[q * n_finalists + order[j]] : -1;
        distances(q, j)   = score;
      }
    }
  }
}

}  // namespace

void score_bands(raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
                 raft::host_matrix_view<const float, int64_t, raft::row_major> query_tokens,
                 raft::host_vector_view<const int64_t, int64_t> query_offsets,
                 raft::host_vector_view<const int64_t, int64_t> query_blocks,
                 const host_bands& bands,
                 raft::host_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                 raft::host_matrix_view<float, int64_t, raft::row_major> distances)
{
  score_bands_impl(tokens, query_tokens, query_offsets, query_blocks, bands, neighbors, distances);
}

void score_bands(raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
                 raft::host_matrix_view<const half, int64_t, raft::row_major> query_tokens,
                 raft::host_vector_view<const int64_t, int64_t> query_offsets,
                 raft::host_vector_view<const int64_t, int64_t> query_blocks,
                 const host_bands& bands,
                 raft::host_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                 raft::host_matrix_view<float, int64_t, raft::row_major> distances)
{
  score_bands_impl(tokens, query_tokens, query_offsets, query_blocks, bands, neighbors, distances);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
