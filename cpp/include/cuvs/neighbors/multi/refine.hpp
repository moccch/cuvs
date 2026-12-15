/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace multi {

/**
 * @defgroup multi_refine_cpp Multi-vector refinement
 * @{
 */

/**
 * @brief Re-rank the candidates of multi-vector queries by their exact Chamfer similarity.
 *
 * The similarity of a query and a document is the sum, over the query tokens, of the largest
 * inner product between that query token and any token of the document. For every query the
 * similarity to each of its `n_candidates` candidates is computed from the original token vectors
 * and the `k` most similar documents are returned, sorted from the most similar one.
 *
 * Example usage
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   auto index = multi::ivf_rabitq::build(res, index_params, tokens, doc_offsets);
 *   // search n_candidates = 4 * k documents for each query
 *   multi::ivf_rabitq::search(res, search_params, index, query_tokens, query_offsets,
 *                             neighbor_candidates, estimated_distances);
 *   // keep the k most similar ones by the exact similarity
 *   multi::refine(res, tokens, doc_offsets, query_tokens, query_offsets,
 *                 raft::make_const_mdspan(neighbor_candidates), indices, distances);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] tokens device matrix of the token vectors of the dataset [n_tokens, dim]
 * @param[in] doc_offsets token range of every document in `tokens` [n_docs + 1]
 * @param[in] query_tokens device matrix of the token vectors of the queries
 *            [n_query_tokens, dim]
 * @param[in] query_offsets token range of every query in `query_tokens` [n_queries + 1]
 * @param[in] neighbor_candidates documents of the candidates [n_queries, n_candidates], where
 *            n_candidates >= k. A value outside of `[0, n_docs)` marks an empty slot. Empty
 *            slots and documents without tokens get the lowest similarity.
 * @param[out] indices documents of the refined neighbors [n_queries, k]: the candidates in the
 *             order of their exact similarity
 * @param[out] distances exact similarities of the refined neighbors [n_queries, k]
 */
void refine(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
            raft::device_vector_view<const int64_t, int64_t> doc_offsets,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, for
 * half precision token vectors.
 *
 * The inner products are accumulated in single precision.
 *
 * @param[in] res raft resources
 * @param[in] tokens device matrix of the token vectors of the dataset [n_tokens, dim]
 * @param[in] doc_offsets token range of every document in `tokens` [n_docs + 1]
 * @param[in] query_tokens device matrix of the token vectors of the queries
 *            [n_query_tokens, dim]
 * @param[in] query_offsets token range of every query in `query_tokens` [n_queries + 1]
 * @param[in] neighbor_candidates documents of the candidates [n_queries, n_candidates], where
 *            n_candidates >= k. A value outside of `[0, n_docs)` marks an empty slot. Empty
 *            slots and documents without tokens get the lowest similarity.
 * @param[out] indices documents of the refined neighbors [n_queries, k]: the candidates in the
 *             order of their exact similarity
 * @param[out] distances exact similarities of the refined neighbors [n_queries, k]
 */
void refine(raft::resources const& res,
            raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
            raft::device_vector_view<const int64_t, int64_t> doc_offsets,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, with
 * the dataset in host memory.
 *
 * The same refinement as the one of the device overloads, computed on the host with OpenMP
 * threads. This is the overload for a dataset whose token vectors do not fit in device memory:
 * every candidate takes one sequential read of its tokens.
 *
 * Example usage
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // search n_candidates = 4 * k documents for each query
 *   multi::ivf_rabitq::search(res, search_params, index, query_tokens, query_offsets,
 *                             neighbor_candidates.view(), estimated_distances.view());
 *   // the dataset is in host memory: refine a host copy of the candidates there
 *   raft::copy(host_candidates.data_handle(), neighbor_candidates.data_handle(),
 *              neighbor_candidates.size(), raft::resource::get_cuda_stream(res));
 *   raft::resource::sync_stream(res);
 *   multi::refine(res, host_tokens, host_doc_offsets, host_query_tokens, host_query_offsets,
 *                 raft::make_const_mdspan(host_candidates.view()), indices, distances);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] tokens host matrix of the token vectors of the dataset [n_tokens, dim]
 * @param[in] doc_offsets token range of every document in `tokens` [n_docs + 1]
 * @param[in] query_tokens host matrix of the token vectors of the queries [n_query_tokens, dim]
 * @param[in] query_offsets token range of every query in `query_tokens` [n_queries + 1]
 * @param[in] neighbor_candidates documents of the candidates [n_queries, n_candidates], where
 *            n_candidates >= k. A value outside of `[0, n_docs)` marks an empty slot. Empty
 *            slots and documents without tokens get the lowest similarity.
 * @param[out] indices documents of the refined neighbors [n_queries, k]: the candidates in the
 *             order of their exact similarity
 * @param[out] distances exact similarities of the refined neighbors [n_queries, k]
 */
void refine(raft::resources const& res,
            raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
            raft::host_vector_view<const int64_t, int64_t> doc_offsets,
            raft::host_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::host_vector_view<const int64_t, int64_t> query_offsets,
            raft::host_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::host_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::host_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, with
 * half precision token vectors in host memory.
 *
 * The inner products are accumulated in single precision.
 *
 * @param[in] res raft resources
 * @param[in] tokens host matrix of the token vectors of the dataset [n_tokens, dim]
 * @param[in] doc_offsets token range of every document in `tokens` [n_docs + 1]
 * @param[in] query_tokens host matrix of the token vectors of the queries [n_query_tokens, dim]
 * @param[in] query_offsets token range of every query in `query_tokens` [n_queries + 1]
 * @param[in] neighbor_candidates documents of the candidates [n_queries, n_candidates], where
 *            n_candidates >= k. A value outside of `[0, n_docs)` marks an empty slot. Empty
 *            slots and documents without tokens get the lowest similarity.
 * @param[out] indices documents of the refined neighbors [n_queries, k]: the candidates in the
 *             order of their exact similarity
 * @param[out] distances exact similarities of the refined neighbors [n_queries, k]
 */
void refine(raft::resources const& res,
            raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
            raft::host_vector_view<const int64_t, int64_t> doc_offsets,
            raft::host_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::host_vector_view<const int64_t, int64_t> query_offsets,
            raft::host_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
            raft::host_matrix_view<int64_t, int64_t, raft::row_major> indices,
            raft::host_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @}
 */

}  // namespace multi
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
