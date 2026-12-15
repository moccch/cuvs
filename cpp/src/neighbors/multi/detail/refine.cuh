/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../detail/ann_utils.cuh"
#include "chamfer_common.cuh"
#include "chamfer_common.hpp"

#include <cuvs/selection/select_k.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <limits>
#include <optional>

namespace cuvs::neighbors::multi::detail {

using cuvs::spatial::knn::detail::utils::mapping;

inline constexpr uint32_t kWarpSize      = 32;
inline constexpr uint32_t kWarpsPerBlock = 4;

/**
 * Exact Chamfer similarity of every (query, candidate) pair.
 *
 * One warp per pair: lane `l` owns the query tokens `l, l + 32, ...`, all lanes walk the tokens
 * of the document together and the lanes sum their tokens' best scores.
 */
template <typename T>
RAFT_KERNEL exact_chamfer_kernel(const T* tokens,               // [n_tokens, dim]
                                 const int64_t* doc_offsets,    // [n_docs + 1]
                                 const T* query_tokens,         // [n_query_tokens, dim]
                                 const int64_t* query_offsets,  // [n_queries + 1]
                                 const int64_t* candidates,     // [n_queries, n_candidates]
                                 int64_t n_queries,
                                 uint32_t n_candidates,
                                 int64_t n_docs,
                                 uint32_t dim,
                                 float* out)  // [n_queries, n_candidates]
{
  const int64_t item = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarpSize;
  if (item >= n_queries * n_candidates) { return; }
  const uint32_t lane = threadIdx.x % kWarpSize;
  const int64_t query = item / n_candidates;
  const int64_t doc   = candidates[item];
  // A slot without a document and a document without tokens have no score.
  if (doc < 0 || doc >= n_docs || doc_offsets[doc] == doc_offsets[doc + 1]) {
    if (lane == 0) { out[item] = kNoScore; }
    return;
  }
  const int64_t tok_end   = query_offsets[query + 1];
  const int64_t doc_begin = doc_offsets[doc];
  const int64_t doc_end   = doc_offsets[doc + 1];

  float sum = 0.0f;
  for (int64_t tok = query_offsets[query] + lane; tok < tok_end; tok += kWarpSize) {
    const T* query_token = query_tokens + tok * dim;
    float best           = kNoScore;
    for (int64_t t = doc_begin; t < doc_end; t++) {
      const T* doc_token = tokens + t * dim;
      float ip           = 0.0f;
      for (uint32_t j = 0; j < dim; j++) {
        ip += mapping<float>{}(query_token[j]) * mapping<float>{}(doc_token[j]);
      }
      best = max(best, ip);
    }
    sum += best;
  }
  for (uint32_t offset = kWarpSize / 2; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (lane == 0) { out[item] = sum; }
}

/** Validates the inputs, scores every (query, candidate) pair and selects the best `k`. */
template <typename T>
void refine(raft::resources const& res,
            raft::device_matrix_view<const T, int64_t, raft::row_major> tokens,
            raft::device_vector_view<const int64_t, int64_t> doc_offsets,
            raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  const int64_t n_queries    = neighbor_candidates.extent(0);
  const int64_t n_candidates = neighbor_candidates.extent(1);
  const int64_t k            = indices.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "multi::refine(n_queries = %zu, n_candidates = %zu, k = %zu)",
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
  RAFT_EXPECTS(tokens.extent(1) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
                 n_candidates <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
               "the dimensionality and the number of candidates must fit in 32 bits");
  check_offsets(res, doc_offsets, tokens.extent(0), "doc_offsets");
  check_offsets(res, query_offsets, query_tokens.extent(0), "query_offsets");
  if (n_queries == 0) { return; }

  const int64_t n_items  = n_queries * n_candidates;
  const int64_t n_blocks = raft::div_rounding_up_safe<int64_t>(n_items, kWarpsPerBlock);
  RAFT_EXPECTS(n_blocks <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
               "too many (query, candidate) pairs for one kernel launch");
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<float> scores(
    n_items, stream, raft::resource::get_workspace_resource_ref(res));
  exact_chamfer_kernel<T>
    <<<static_cast<uint32_t>(n_blocks), kWarpsPerBlock * kWarpSize, 0, stream.get()>>>(
      tokens.data_handle(),
      doc_offsets.data_handle(),
      query_tokens.data_handle(),
      query_offsets.data_handle(),
      neighbor_candidates.data_handle(),
      n_queries,
      static_cast<uint32_t>(n_candidates),
      doc_offsets.extent(0) - 1,
      static_cast<uint32_t>(tokens.extent(1)),
      scores.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  cuvs::selection::select_k(
    res,
    raft::make_device_matrix_view<const float, int64_t>(scores.data(), n_queries, n_candidates),
    std::make_optional(neighbor_candidates),
    distances,
    indices,
    false,
    true);
}

}  // namespace cuvs::neighbors::multi::detail
