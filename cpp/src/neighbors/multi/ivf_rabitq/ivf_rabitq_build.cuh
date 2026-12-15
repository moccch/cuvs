/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../detail/ann_utils.cuh"
#include "ivf_rabitq_common.cuh"
#include "ivf_rabitq_index_access.hpp"
#include "ivf_rabitq_quantize.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/multi/ivf_rabitq.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/for_each.h>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>

#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;
using cuvs::spatial::knn::detail::utils::mapping;

/** Parameters of the RaBitQ quantizer of the token residuals. */
inline auto make_quantizer_params(uint64_t seed) -> rabitq::params
{
  rabitq::params quantizer_params;
  // One sign bit per coordinate. `unbiased` scales the code such that the inner product of any
  // vector with `delta * (bit - 0.5)` is an unbiased estimate of its inner product with the
  // residual.
  quantizer_params.ex_bits    = 0;
  quantizer_params.delta_mode = rabitq::delta_kind::unbiased;
  quantizer_params.seed       = seed;
  return quantizer_params;
}

/** Key of a (major, minor) pair of 32-bit ids, ordered by major first. */
struct pair_key_op {
  __device__ auto operator()(uint64_t major, uint32_t minor) const -> uint64_t
  {
    return (major << 32) | static_cast<uint64_t>(minor);
  }
};

/** Smallest key of the pairs of one major id. */
struct major_key_op {
  __device__ auto operator()(uint64_t major) const -> uint64_t { return major << 32; }
};

/** Copies the token ranges of the documents to an owning device vector and checks them. */
template <typename OffsetsView>
auto make_doc_offsets(raft::resources const& res, OffsetsView doc_offsets, int64_t n_tokens)
  -> raft::device_vector<int64_t, int64_t>
{
  auto stream     = raft::resource::get_cuda_stream(res);
  const auto size = static_cast<int64_t>(doc_offsets.extent(0));
  RAFT_EXPECTS(size >= 1, "doc_offsets must hold n_docs + 1 elements, but it is empty");
  RAFT_EXPECTS(size - 1 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
               "the number of documents must fit in 32 bits");

  auto offsets = raft::make_device_vector<int64_t, int64_t>(res, size);
  raft::copy(offsets.data_handle(), doc_offsets.data_handle(), size, stream);

  check_offsets(res, raft::make_const_mdspan(offsets.view()), n_tokens, "doc_offsets");
  return offsets;
}

/**
 * Device view of the rows `[row_start, row_start + n_rows)` of the token matrix. Host rows are
 * copied into `staging` first.
 */
template <typename T, typename Accessor>
auto get_token_batch(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> tokens,
  int64_t row_start,
  int64_t n_rows,
  raft::device_matrix_view<T, int64_t, raft::row_major> staging)
  -> raft::device_matrix_view<const T, int64_t, raft::row_major>
{
  const int64_t dim = tokens.extent(1);
  const T* src      = tokens.data_handle() + row_start * dim;
  if constexpr (Accessor::is_device_accessible) {
    return raft::make_device_matrix_view<const T, int64_t>(src, n_rows, dim);
  } else {
    raft::copy(staging.data_handle(), src, n_rows * dim, raft::resource::get_cuda_stream(res));
    return raft::make_device_matrix_view<const T, int64_t>(staging.data_handle(), n_rows, dim);
  }
}

/**
 * Assigns every token of one batch to its anchor and encodes its residual. Writes the rows
 * `[row_start, row_start + batch.extent(0))` of `token_labels`, `token_codes`, `token_scales` and
 * `token_error_bounds`.
 */
template <typename T>
void encode_token_batch(
  raft::resources const& res,
  cuvs::cluster::kmeans::balanced_params const& kmeans_params,
  rabitq::quantizer<float> const& quantizer,
  raft::device_matrix_view<const T, int64_t, raft::row_major> batch,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  raft::device_matrix_view<const float, int64_t, raft::row_major> rotated_centers,
  int64_t row_start,
  raft::device_vector_view<uint32_t, int64_t> token_labels,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> token_codes,
  raft::device_vector_view<float, int64_t> token_scales,
  raft::device_vector_view<float, int64_t> token_error_bounds,
  cuda::mr::device_resource_ref mr)
{
  const int64_t n_rows     = batch.extent(0);
  const int64_t dim        = batch.extent(1);
  const int64_t padded_dim = quantizer.encoder.padded_dim;
  const int64_t n_words    = token_codes.extent(1);

  auto labels = raft::make_device_vector_view<uint32_t, int64_t>(
    token_labels.data_handle() + row_start, n_rows);
  cuvs::cluster::kmeans::predict(res, kmeans_params, batch, centers, labels);

  // Zero-pad the tokens to the working dimension of the rotation.
  auto padded =
    raft::make_device_mdarray<float>(res, mr, raft::make_extents<int64_t>(n_rows, padded_dim));
  const T* batch_ptr = batch.data_handle();
  raft::linalg::map_offset(res, padded.view(), [batch_ptr, dim, padded_dim] __device__(int64_t i) {
    const int64_t row = i / padded_dim;
    const int64_t col = i % padded_dim;
    return col < dim ? mapping<float>{}(batch_ptr[row * dim + col]) : 0.0f;
  });

  auto residuals =
    raft::make_device_mdarray<float>(res, mr, raft::make_extents<int64_t>(n_rows, padded_dim));
  rabitq::rotate(res, quantizer.rotator, raft::make_const_mdspan(padded.view()), residuals.view());

  // Residual to the token's anchor, both in the rotated space.
  const uint32_t* labels_ptr       = labels.data_handle();
  const float* rotated_centers_ptr = rotated_centers.data_handle();
  float* residuals_ptr             = residuals.data_handle();
  raft::linalg::map_offset(
    res,
    residuals.view(),
    [labels_ptr, rotated_centers_ptr, residuals_ptr, padded_dim] __device__(int64_t i) {
      const int64_t row = i / padded_dim;
      const int64_t col = i % padded_dim;
      return residuals_ptr[i] -
             rotated_centers_ptr[static_cast<int64_t>(labels_ptr[row]) * padded_dim + col];
    });

  // The estimate of the inner product of a residual `r` with a unit vector has an error within a
  // multiple of `|r| * sqrt(1 - t^2) / (t * sqrt(padded_dim - 1))` with high probability, where
  // `t` is the cosine of `r` and its code, the vector of the signs of `r`.
  auto error_bounds = raft::make_device_vector_view<float, int64_t>(
    token_error_bounds.data_handle() + row_start, n_rows);
  raft::linalg::map_offset(res, error_bounds, [residuals_ptr, padded_dim] __device__(int64_t row) {
    const float* residual = residuals_ptr + row * padded_dim;
    float sum_abs         = 0.0f;
    float sum_squares     = 0.0f;
    for (int64_t col = 0; col < padded_dim; col++) {
      sum_abs += fabsf(residual[col]);
      sum_squares += residual[col] * residual[col];
    }
    if (sum_abs == 0.0f || padded_dim < 2) { return 0.0f; }
    const float norm   = sqrtf(sum_squares);
    const float cosine = sum_abs / (norm * sqrtf(static_cast<float>(padded_dim)));
    return norm * sqrtf(fmaxf(1.0f - cosine * cosine, 0.0f)) /
           (cosine * sqrtf(static_cast<float>(padded_dim - 1)));
  });

  // With one bit per coordinate the offset `vl` of a code is always `-delta / 2`, so the index
  // keeps `delta` only.
  auto codes =
    raft::make_device_mdarray<uint8_t>(res, mr, raft::make_extents<int64_t>(n_rows, padded_dim));
  auto vl = raft::make_device_mdarray<float>(res, mr, raft::make_extents<int64_t>(n_rows));
  auto delta =
    raft::make_device_vector_view<float, int64_t>(token_scales.data_handle() + row_start, n_rows);
  rabitq::transform_residuals(res,
                              quantizer.encoder,
                              raft::make_const_mdspan(residuals.view()),
                              codes.view(),
                              delta,
                              vl.view());

  // Pack the one-bit code values into words.
  auto codes_out = raft::make_device_matrix_view<uint32_t, int64_t>(
    token_codes.data_handle() + row_start * n_words, n_rows, n_words);
  const uint8_t* codes_ptr = codes.data_handle();
  raft::linalg::map_offset(res, codes_out, [codes_ptr, n_words, padded_dim] __device__(int64_t i) {
    const int64_t row  = i / n_words;
    const int64_t word = i % n_words;
    const uint8_t* src = codes_ptr + row * padded_dim + word * kBitsPerCodeWord;
    uint32_t packed    = 0;
    for (uint32_t bit = 0; bit < kBitsPerCodeWord; bit++) {
      packed |= static_cast<uint32_t>(src[bit] & 1u) << bit;
    }
    return packed;
  });
}

/**
 * Builds the two inverted structures of the index from the anchor of every token: the distinct
 * anchors of every document, padded to a multiple of `kDocLabelGroup` with the last of them, and
 * the documents of every anchor.
 */
inline void build_label_lists(raft::resources const& res,
                              raft::device_vector_view<const int64_t, int64_t> doc_offsets,
                              raft::device_vector_view<const uint32_t, int64_t> token_labels,
                              uint32_t n_lists,
                              raft::device_vector<int64_t, int64_t>& doc_label_offsets,
                              raft::device_vector<uint32_t, int64_t>& doc_labels,
                              raft::device_vector<int64_t, int64_t>& list_offsets,
                              raft::device_vector<uint32_t, int64_t>& list_docs)
{
  auto stream            = raft::resource::get_cuda_stream(res);
  auto policy            = raft::resource::get_thrust_policy(res);
  const int64_t n_tokens = token_labels.extent(0);
  const int64_t n_docs   = doc_offsets.extent(0) - 1;

  // (document, anchor) of every token. Token `t` belongs to the last document whose range starts
  // at or before `t`, which also skips empty documents.
  rmm::device_uvector<uint64_t> keys(
    n_tokens, stream, raft::resource::get_large_workspace_resource_ref(res));
  thrust::upper_bound(policy,
                      doc_offsets.data_handle(),
                      doc_offsets.data_handle() + n_docs + 1,
                      thrust::make_counting_iterator<int64_t>(0),
                      thrust::make_counting_iterator<int64_t>(n_tokens),
                      keys.begin());
  thrust::transform(
    policy,
    keys.begin(),
    keys.end(),
    token_labels.data_handle(),
    keys.begin(),
    [] __device__(uint64_t upper, uint32_t label) { return pair_key_op{}(upper - 1, label); });
  thrust::sort(policy, keys.begin(), keys.end());
  const int64_t n_pairs = thrust::unique(policy, keys.begin(), keys.end()) - keys.begin();

  // The range of every document among the pairs, then among the padded anchors.
  rmm::device_uvector<int64_t> pair_offsets(
    n_docs + 1, stream, raft::resource::get_workspace_resource_ref(res));
  auto major_begin =
    thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0), major_key_op{});
  thrust::lower_bound(policy,
                      keys.begin(),
                      keys.begin() + n_pairs,
                      major_begin,
                      major_begin + n_docs + 1,
                      pair_offsets.begin());
  doc_label_offsets = raft::make_device_vector<int64_t, int64_t>(res, n_docs + 1);
  thrust::transform(policy,
                    thrust::make_counting_iterator<int64_t>(0),
                    thrust::make_counting_iterator<int64_t>(n_docs + 1),
                    doc_label_offsets.data_handle(),
                    [n_docs, pairs = pair_offsets.data()] __device__(int64_t doc) -> int64_t {
                      if (doc == n_docs) { return 0; }
                      return raft::round_up_safe<int64_t>(pairs[doc + 1] - pairs[doc],
                                                          kDocLabelGroup);
                    });
  thrust::exclusive_scan(policy,
                         doc_label_offsets.data_handle(),
                         doc_label_offsets.data_handle() + n_docs + 1,
                         doc_label_offsets.data_handle());
  int64_t n_doc_labels = 0;
  raft::copy(&n_doc_labels, doc_label_offsets.data_handle() + n_docs, 1, stream);
  raft::resource::sync_stream(res);
  doc_labels = raft::make_device_vector<uint32_t, int64_t>(res, n_doc_labels);
  thrust::for_each_n(policy,
                     thrust::make_counting_iterator<int64_t>(0),
                     n_docs,
                     [keys   = keys.data(),
                      pairs  = pair_offsets.data(),
                      ranges = doc_label_offsets.data_handle(),
                      labels = doc_labels.data_handle()] __device__(int64_t doc) {
                       const int64_t n_anchors = pairs[doc + 1] - pairs[doc];
                       for (int64_t i = 0; i < ranges[doc + 1] - ranges[doc]; i++) {
                         const int64_t pair      = pairs[doc] + min(i, n_anchors - 1);
                         labels[ranges[doc] + i] = static_cast<uint32_t>(keys[pair]);
                       }
                     });

  // Swap the two ids of every pair to order the same pairs by anchor.
  thrust::transform(
    policy, keys.begin(), keys.begin() + n_pairs, keys.begin(), [] __device__(uint64_t key) {
      return (key << 32) | (key >> 32);
    });
  thrust::sort(policy, keys.begin(), keys.begin() + n_pairs);
  list_docs = raft::make_device_vector<uint32_t, int64_t>(res, n_pairs);
  thrust::transform(policy,
                    keys.begin(),
                    keys.begin() + n_pairs,
                    list_docs.data_handle(),
                    [] __device__(uint64_t key) { return static_cast<uint32_t>(key); });
  list_offsets = raft::make_device_vector<int64_t, int64_t>(res, static_cast<int64_t>(n_lists) + 1);
  thrust::lower_bound(policy,
                      keys.begin(),
                      keys.begin() + n_pairs,
                      major_begin,
                      major_begin + n_lists + 1,
                      list_offsets.data_handle());
}

/** Builds the index. `tokens` and `doc_offsets` are both on the device or both on the host. */
template <typename T, typename Accessor, typename OffsetsView>
auto build(raft::resources const& res,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> tokens,
           OffsetsView doc_offsets) -> index
{
  const int64_t n_tokens = tokens.extent(0);
  const int64_t dim      = tokens.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "multi::ivf_rabitq::build(%zu, %u)", static_cast<size_t>(n_tokens), static_cast<uint32_t>(dim));

  RAFT_EXPECTS(n_tokens > 0 && dim > 0, "empty dataset");
  RAFT_EXPECTS(
    dim <= kMaxDim, "the dimensionality must be at most %ld", static_cast<long>(kMaxDim));
  RAFT_EXPECTS(params.n_lists > 0 && static_cast<int64_t>(params.n_lists) <= kMaxLists,
               "n_lists must be in [1, %ld]",
               static_cast<long>(kMaxLists));
  RAFT_EXPECTS(n_tokens >= static_cast<int64_t>(params.n_lists),
               "the number of token vectors can't be less than n_lists");
  RAFT_EXPECTS(params.max_tokens_per_batch > 0, "max_tokens_per_batch must be positive");
  RAFT_EXPECTS(params.max_train_points_per_cluster > 0,
               "max_train_points_per_cluster must be positive");

  auto large_mr = raft::resource::get_large_workspace_resource_ref(res);

  auto index_doc_offsets = make_doc_offsets(res, doc_offsets, n_tokens);

  // Train the anchors on a uniform sample of the tokens. An anchor is the direction of a k-means
  // center: the centers are scaled to unit norm and every token joins the anchor of its largest
  // inner product.
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.n_iters = params.kmeans_n_iters;
  kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
  auto centers          = raft::make_device_matrix<float, int64_t>(res, params.n_lists, dim);
  {
    const int64_t n_train = std::min(n_tokens,
                                     static_cast<int64_t>(params.max_train_points_per_cluster) *
                                       static_cast<int64_t>(params.n_lists));
    auto trainset =
      raft::make_device_mdarray<T>(res, large_mr, raft::make_extents<int64_t>(n_train, dim));
    raft::random::RngState random_state{params.seed};
    raft::matrix::sample_rows<T, int64_t>(res, random_state, tokens, trainset.view());
    cuvs::cluster::kmeans::fit(
      res, kmeans_params, raft::make_const_mdspan(trainset.view()), centers.view());
  }
  raft::linalg::row_normalize<raft::linalg::L2Norm>(
    res, raft::make_const_mdspan(centers.view()), centers.view());
  kmeans_params.metric = cuvs::distance::DistanceType::InnerProduct;

  // The quantizer does not depend on the data. The anchors are rotated once to form residuals.
  auto quantizer = rabitq::make_quantizer<float>(res, make_quantizer_params(params.seed), dim);
  const int64_t padded_dim = quantizer.encoder.padded_dim;
  RAFT_EXPECTS(padded_dim % kBitsPerCodeWord == 0,
               "the working dimension of the quantizer must be a multiple of 32");
  const int64_t n_words = padded_dim / kBitsPerCodeWord;
  RAFT_EXPECTS(n_words <= kMaxCodeWords, "the token codes have too many words");

  auto rotated_centers = raft::make_device_mdarray<float>(
    res, large_mr, raft::make_extents<int64_t>(params.n_lists, padded_dim));
  {
    auto padded_centers = raft::make_device_mdarray<float>(
      res, large_mr, raft::make_extents<int64_t>(params.n_lists, padded_dim));
    const float* centers_ptr = centers.data_handle();
    raft::linalg::map_offset(
      res, padded_centers.view(), [centers_ptr, dim, padded_dim] __device__(int64_t i) {
        const int64_t row = i / padded_dim;
        const int64_t col = i % padded_dim;
        return col < dim ? centers_ptr[row * dim + col] : 0.0f;
      });
    rabitq::rotate(res,
                   quantizer.rotator,
                   raft::make_const_mdspan(padded_centers.view()),
                   rotated_centers.view());
  }

  auto token_labels       = raft::make_device_vector<uint32_t, int64_t>(res, n_tokens);
  auto token_codes        = raft::make_device_matrix<uint32_t, int64_t>(res, n_tokens, n_words);
  auto token_scales       = raft::make_device_vector<float, int64_t>(res, n_tokens);
  auto token_error_bounds = raft::make_device_vector<float, int64_t>(res, n_tokens);
  {
    const int64_t max_batch = std::min(n_tokens, params.max_tokens_per_batch);
    // Host rows are staged on the device one batch at a time.
    auto staging = raft::make_device_mdarray<T>(
      res,
      large_mr,
      raft::make_extents<int64_t>(Accessor::is_device_accessible ? 0 : max_batch, dim));
    for (int64_t row_start = 0; row_start < n_tokens; row_start += max_batch) {
      const int64_t n_rows = std::min(max_batch, n_tokens - row_start);
      auto batch           = get_token_batch(res, tokens, row_start, n_rows, staging.view());
      encode_token_batch(res,
                         kmeans_params,
                         quantizer,
                         batch,
                         raft::make_const_mdspan(centers.view()),
                         raft::make_const_mdspan(rotated_centers.view()),
                         row_start,
                         token_labels.view(),
                         token_codes.view(),
                         token_scales.view(),
                         token_error_bounds.view(),
                         large_mr);
    }
  }

  auto doc_label_offsets = raft::make_device_vector<int64_t, int64_t>(res, 0);
  auto doc_labels        = raft::make_device_vector<uint32_t, int64_t>(res, 0);
  auto list_offsets      = raft::make_device_vector<int64_t, int64_t>(res, 0);
  auto list_docs         = raft::make_device_vector<uint32_t, int64_t>(res, 0);
  build_label_lists(res,
                    raft::make_const_mdspan(index_doc_offsets.view()),
                    raft::make_const_mdspan(token_labels.view()),
                    params.n_lists,
                    doc_label_offsets,
                    doc_labels,
                    list_offsets,
                    list_docs);

  RAFT_LOG_DEBUG("multi::ivf_rabitq::build: %zu tokens, %zu documents, %u anchors, %zu postings",
                 static_cast<size_t>(n_tokens),
                 static_cast<size_t>(index_doc_offsets.extent(0) - 1),
                 params.n_lists,
                 static_cast<size_t>(list_docs.extent(0)));

  raft::resource::sync_stream(res);
  index idx(res);
  index_access::quantizer(idx)          = std::move(quantizer);
  index_access::centers(idx)            = std::move(centers);
  index_access::doc_offsets(idx)        = std::move(index_doc_offsets);
  index_access::token_labels(idx)       = std::move(token_labels);
  index_access::token_codes(idx)        = std::move(token_codes);
  index_access::token_scales(idx)       = std::move(token_scales);
  index_access::token_error_bounds(idx) = std::move(token_error_bounds);
  index_access::doc_label_offsets(idx)  = std::move(doc_label_offsets);
  index_access::doc_labels(idx)         = std::move(doc_labels);
  index_access::list_offsets(idx)       = std::move(list_offsets);
  index_access::list_docs(idx)          = std::move(list_docs);
  update_anchor_codes(res, idx);
  update_max_doc_tokens(res, idx);
  return idx;
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
