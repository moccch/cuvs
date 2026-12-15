/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/refine.cuh"

#include <cuvs/neighbors/multi/refine.hpp>

namespace cuvs::neighbors::multi {

void refine(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
            raft::device_vector_view<const int64_t, int64_t> doc_offsets,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::refine(
    res, tokens, doc_offsets, query_tokens, query_offsets, neighbor_candidates, indices, distances);
}

void refine(raft::resources const& res,
            raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
            raft::device_vector_view<const int64_t, int64_t> doc_offsets,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::refine(
    res, tokens, doc_offsets, query_tokens, query_offsets, neighbor_candidates, indices, distances);
}

}  // namespace cuvs::neighbors::multi
