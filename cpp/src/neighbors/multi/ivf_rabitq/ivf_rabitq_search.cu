/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_rabitq_search.cuh"

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

namespace cuvs::neighbors::multi::ivf_rabitq {

void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::search(res, params, index, query_tokens, query_offsets, neighbors, distances);
}

void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::search(res, params, index, query_tokens, query_offsets, neighbors, distances);
}

void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::search(res, params, index, dataset, query_tokens, query_offsets, neighbors, distances);
}

void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::search(res, params, index, dataset, query_tokens, query_offsets, neighbors, distances);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
