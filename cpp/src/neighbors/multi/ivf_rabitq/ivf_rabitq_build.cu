/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_rabitq_build.cuh"

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

namespace cuvs::neighbors::multi::ivf_rabitq {

auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
           raft::device_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index
{
  return detail::build(res, params, tokens, doc_offsets);
}

auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
           raft::device_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index
{
  return detail::build(res, params, tokens, doc_offsets);
}

auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
           raft::host_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index
{
  return detail::build(res, params, tokens, doc_offsets);
}

auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
           raft::host_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index
{
  return detail::build(res, params, tokens, doc_offsets);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
