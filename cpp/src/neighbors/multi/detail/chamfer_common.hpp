/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/mdspan_types.hpp>

#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace cuvs::neighbors::multi::detail {

/** Score of a slot without a document. */
inline constexpr float kNoScore = -FLT_MAX;

/** Checks that the ranges `offsets` start at 0, do not decrease and end at `expected_end`. */
inline void check_offsets(raft::host_vector_view<const int64_t, int64_t> offsets,
                          int64_t expected_end,
                          const char* name)
{
  const int64_t size = offsets.extent(0);
  RAFT_EXPECTS(size >= 1, "%s must hold at least one element", name);
  const int64_t* begin = offsets.data_handle();
  RAFT_EXPECTS(
    begin[0] == 0 && std::is_sorted(begin, begin + size) && begin[size - 1] == expected_end,
    "%s must start at 0, not decrease and end at %ld",
    name,
    static_cast<long>(expected_end));
}

/** Checks the shapes of the arguments of `refine`. */
inline void check_refine_inputs(raft::matrix_extent<int64_t> tokens,
                                raft::vector_extent<int64_t> doc_offsets,
                                raft::matrix_extent<int64_t> query_tokens,
                                raft::vector_extent<int64_t> query_offsets,
                                raft::matrix_extent<int64_t> neighbor_candidates,
                                raft::matrix_extent<int64_t> indices,
                                raft::matrix_extent<int64_t> distances)
{
  const int64_t n_queries    = neighbor_candidates.extent(0);
  const int64_t n_candidates = neighbor_candidates.extent(1);
  const int64_t k            = indices.extent(1);
  RAFT_EXPECTS(tokens.extent(1) == query_tokens.extent(1),
               "the query tokens must have the dimensionality of the dataset tokens");
  RAFT_EXPECTS(doc_offsets.extent(0) >= 1, "doc_offsets must hold n_docs + 1 elements");
  RAFT_EXPECTS(query_offsets.extent(0) == n_queries + 1,
               "query_offsets must hold n_queries + 1 elements");
  RAFT_EXPECTS(
    indices.extent(0) == n_queries && distances.extent(0) == n_queries && distances.extent(1) == k,
    "indices and distances must have the shape [n_queries, k]");
  RAFT_EXPECTS(k > 0 && k <= n_candidates, "k must be in [1, n_candidates]");
}

}  // namespace cuvs::neighbors::multi::detail
