/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>

#include <raft/core/host_mdspan.hpp>

#include <cstdint>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/** The bands of the finalists of a batch of queries in host memory (see `compute_bands`). */
struct host_bands {
  int64_t n_finalists;
  const int64_t* finalists;        // [n_queries, n_finalists]
  const int64_t* finalist_begins;  // [n_queries, n_finalists]
  const uint64_t* band_begins;     // [n_blocks, n_finalists]
  const uint8_t* band_sizes;       // [n_blocks, n_finalists, kQueryBlockTokens]
  const uint32_t* band_tokens;
};

/**
 * Scores the finalists of every query with the original token vectors and selects the best `k`.
 *
 * The score of a finalist is the sum, over the query tokens, of the largest inner product of the
 * query token and a token of its band. A slot without a document and a document without tokens
 * come last, with neighbor -1.
 *
 * @param[in] tokens the token vectors of the dataset [n_tokens, dim]
 * @param[in] query_tokens the token vectors of the queries [n_query_tokens, dim]
 * @param[in] query_offsets token range of every query in `query_tokens` [n_queries + 1]
 * @param[in] query_blocks range of the query blocks of every query [n_queries + 1]
 * @param[in] bands the bands of the finalists
 * @param[out] neighbors [n_queries, k]
 * @param[out] distances [n_queries, k]
 */
void score_bands(raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
                 raft::host_matrix_view<const float, int64_t, raft::row_major> query_tokens,
                 raft::host_vector_view<const int64_t, int64_t> query_offsets,
                 raft::host_vector_view<const int64_t, int64_t> query_blocks,
                 const host_bands& bands,
                 raft::host_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                 raft::host_matrix_view<float, int64_t, raft::row_major> distances);

/** @copydoc score_bands */
void score_bands(raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
                 raft::host_matrix_view<const half, int64_t, raft::row_major> query_tokens,
                 raft::host_vector_view<const int64_t, int64_t> query_offsets,
                 raft::host_vector_view<const int64_t, int64_t> query_blocks,
                 const host_bands& bands,
                 raft::host_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                 raft::host_matrix_view<float, int64_t, raft::row_major> distances);

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
