/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../util/kvikio_serialize.hpp"
#include "../../../util/serialize_validation.hpp"
#include "ivf_rabitq_common.cuh"
#include "ivf_rabitq_index_access.hpp"
#include "ivf_rabitq_quantize.cuh"

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>

#include <cstdint>
#include <limits>
#include <utility>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;

constexpr int kSerializationVersion = 1;

/** Writes a device array of the rotator unless it is empty; its extents are stored before it. */
template <typename Output, typename MdspanT>
void serialize_non_empty(raft::resources const& res, Output& os, const MdspanT& obj)
{
  if (obj.size() > 0) { cuvs::util::detail::serialize_mdspan(res, os, obj); }
}

/** Reads a device array of the rotator unless it is empty. */
template <typename Input, typename MdspanT>
void deserialize_non_empty(raft::resources const& res, Input& input, MdspanT obj)
{
  if (obj.size() > 0) { cuvs::util::detail::deserialize_mdspan(res, input, obj); }
}

/** Checks that every element of `ids` is smaller than `bound`. */
inline void check_ids(raft::resources const& res,
                      raft::device_vector_view<const uint32_t, int64_t> ids,
                      uint32_t bound,
                      const char* name)
{
  const int64_t n_bad = thrust::count_if(raft::resource::get_thrust_policy(res),
                                         ids.data_handle(),
                                         ids.data_handle() + ids.extent(0),
                                         [bound] __device__(uint32_t id) { return id >= bound; });
  RAFT_EXPECTS(n_bad == 0, "multi::ivf_rabitq::deserialize: %s holds an invalid id", name);
}

template <typename Output>
void serialize(raft::resources const& res, Output& os, const index& idx)
{
  RAFT_EXPECTS(idx.size() > 0, "multi::ivf_rabitq::serialize: the index is empty");
  RAFT_LOG_DEBUG("Saving multi-vector IVF-RaBitQ index, %zu documents, %zu tokens, dim %u",
                 static_cast<size_t>(idx.size()),
                 static_cast<size_t>(idx.n_tokens()),
                 idx.dim());

  const auto& quantizer = idx.quantizer();
  raft::serialize_scalar(res, os, kSerializationVersion);
  raft::serialize_scalar(res, os, idx.metric());
  raft::serialize_scalar(res, os, idx.dim());
  raft::serialize_scalar(res, os, idx.n_lists());
  raft::serialize_scalar(res, os, idx.size());
  raft::serialize_scalar(res, os, idx.n_tokens());
  raft::serialize_scalar(res, os, idx.n_code_words());
  raft::serialize_scalar(res, os, static_cast<int64_t>(idx.doc_labels().extent(0)));
  raft::serialize_scalar(res, os, static_cast<int64_t>(idx.list_docs().extent(0)));

  // Quantizer: the encoder is plain data, the rotator owns up to two device arrays.
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.ex_bits);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.rotator);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.seed);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.delta_mode);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.use_fast);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.coarse_samples);
  raft::serialize_scalar(res, os, quantizer.encoder.params_quantizer.fine_samples);
  raft::serialize_scalar(res, os, quantizer.encoder.const_scaling_factor);
  raft::serialize_scalar(res, os, quantizer.encoder.dim);
  raft::serialize_scalar(res, os, quantizer.encoder.padded_dim);
  raft::serialize_scalar(res, os, quantizer.rotator.kind);
  raft::serialize_scalar(res, os, quantizer.rotator.padded_dim);
  raft::serialize_scalar(res, os, quantizer.rotator.rotation_matrix.extent(0));
  raft::serialize_scalar(res, os, quantizer.rotator.rotation_matrix.extent(1));
  raft::serialize_scalar(res, os, quantizer.rotator.flip_bits.extent(0));
  serialize_non_empty(res, os, quantizer.rotator.rotation_matrix.view());
  serialize_non_empty(res, os, quantizer.rotator.flip_bits.view());

  cuvs::util::detail::serialize_mdspan(res, os, idx.centers());
  cuvs::util::detail::serialize_mdspan(res, os, idx.doc_offsets());
  cuvs::util::detail::serialize_mdspan(res, os, idx.token_labels());
  cuvs::util::detail::serialize_mdspan(res, os, idx.token_codes());
  cuvs::util::detail::serialize_mdspan(res, os, idx.token_scales());
  cuvs::util::detail::serialize_mdspan(res, os, idx.token_error_bounds());
  cuvs::util::detail::serialize_mdspan(res, os, idx.doc_label_offsets());
  cuvs::util::detail::serialize_mdspan(res, os, idx.doc_labels());
  cuvs::util::detail::serialize_mdspan(res, os, idx.list_offsets());
  cuvs::util::detail::serialize_mdspan(res, os, idx.list_docs());
  raft::resource::sync_stream(res);
}

template <typename Input>
void deserialize(raft::resources const& res, Input& input, index* idx)
{
  RAFT_EXPECTS(idx != nullptr, "multi::ivf_rabitq::deserialize: the index pointer is null");
  auto& is = cuvs::util::detail::input_stream(input);

  const auto version = raft::deserialize_scalar<int>(res, is);
  RAFT_EXPECTS(
    version == kSerializationVersion,
    "multi::ivf_rabitq::deserialize: serialization version mismatch, expected %d, got %d",
    kSerializationVersion,
    version);
  const auto metric       = raft::deserialize_scalar<cuvs::distance::DistanceType>(res, is);
  const auto dim          = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_lists      = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_docs       = raft::deserialize_scalar<int64_t>(res, is);
  const auto n_tokens     = raft::deserialize_scalar<int64_t>(res, is);
  const auto n_words      = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_doc_labels = raft::deserialize_scalar<int64_t>(res, is);
  const auto n_pairs      = raft::deserialize_scalar<int64_t>(res, is);

  // Reject sizes a corrupted file could carry before they reach an allocation.
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::InnerProduct,
               "multi::ivf_rabitq::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(dim > 0 && n_lists > 0 && static_cast<int64_t>(n_lists) <= kMaxLists,
               "multi::ivf_rabitq::deserialize: invalid dim=%u or n_lists=%u",
               dim,
               n_lists);
  RAFT_EXPECTS(n_docs > 0 && n_docs <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
               "multi::ivf_rabitq::deserialize: invalid number of documents");
  RAFT_EXPECTS(n_tokens > 0 && n_pairs > 0 && n_pairs <= n_tokens && n_words > 0 &&
                 static_cast<int64_t>(n_words) <= kMaxCodeWords,
               "multi::ivf_rabitq::deserialize: invalid number of tokens, postings or code words");
  // The anchors of a document are padded with fewer than `kDocLabelGroup` anchors.
  RAFT_EXPECTS(n_doc_labels >= n_pairs && n_doc_labels - n_pairs < kDocLabelGroup * n_docs &&
                 n_doc_labels % kDocLabelGroup == 0,
               "multi::ivf_rabitq::deserialize: invalid number of document anchors");
  RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(
                 static_cast<std::size_t>(n_lists), static_cast<std::size_t>(dim), sizeof(float)),
               "multi::ivf_rabitq::deserialize: integer overflow in n_lists*dim*sizeof(float)");
  RAFT_EXPECTS(
    cuvs::util::is_mul_no_overflow(
      static_cast<std::size_t>(n_tokens), static_cast<std::size_t>(n_words), sizeof(uint32_t)),
    "multi::ivf_rabitq::deserialize: integer overflow in the size of the token codes");

  rabitq::quantizer<float> quantizer(res);
  auto& encoder                           = quantizer.encoder;
  encoder.params_quantizer.ex_bits        = raft::deserialize_scalar<uint32_t>(res, is);
  encoder.params_quantizer.rotator        = raft::deserialize_scalar<rabitq::rotator_kind>(res, is);
  encoder.params_quantizer.seed           = raft::deserialize_scalar<uint64_t>(res, is);
  encoder.params_quantizer.delta_mode     = raft::deserialize_scalar<rabitq::delta_kind>(res, is);
  encoder.params_quantizer.use_fast       = raft::deserialize_scalar<bool>(res, is);
  encoder.params_quantizer.coarse_samples = raft::deserialize_scalar<uint32_t>(res, is);
  encoder.params_quantizer.fine_samples   = raft::deserialize_scalar<uint32_t>(res, is);
  encoder.const_scaling_factor            = raft::deserialize_scalar<float>(res, is);
  encoder.dim                             = raft::deserialize_scalar<int64_t>(res, is);
  encoder.padded_dim                      = raft::deserialize_scalar<int64_t>(res, is);
  quantizer.rotator.kind                  = raft::deserialize_scalar<rabitq::rotator_kind>(res, is);
  quantizer.rotator.padded_dim            = raft::deserialize_scalar<int64_t>(res, is);
  const auto rotation_rows                = raft::deserialize_scalar<int64_t>(res, is);
  const auto rotation_cols                = raft::deserialize_scalar<int64_t>(res, is);
  const auto n_flip_bits                  = raft::deserialize_scalar<int64_t>(res, is);

  const auto padded_dim = static_cast<int64_t>(n_words) * kBitsPerCodeWord;
  RAFT_EXPECTS(encoder.params_quantizer.ex_bits == 0 && encoder.dim == static_cast<int64_t>(dim) &&
                 encoder.padded_dim == padded_dim && quantizer.rotator.padded_dim == padded_dim,
               "multi::ivf_rabitq::deserialize: the quantizer does not match the token codes");
  RAFT_EXPECTS(quantizer.rotator.kind == rabitq::rotator_kind::matmul ||
                 quantizer.rotator.kind == rabitq::rotator_kind::fht_kac,
               "multi::ivf_rabitq::deserialize: invalid rotator kind");
  RAFT_EXPECTS((rotation_rows == 0 && rotation_cols == 0) ||
                 (rotation_rows == padded_dim && rotation_cols == padded_dim),
               "multi::ivf_rabitq::deserialize: invalid shape of the rotation matrix");
  RAFT_EXPECTS(n_flip_bits >= 0 && n_flip_bits <= 64 * padded_dim,
               "multi::ivf_rabitq::deserialize: invalid size of the rotator state");

  quantizer.rotator.rotation_matrix =
    raft::make_device_matrix<float, int64_t>(res, rotation_rows, rotation_cols);
  quantizer.rotator.flip_bits = raft::make_device_vector<uint8_t, int64_t>(res, n_flip_bits);
  deserialize_non_empty(res, input, quantizer.rotator.rotation_matrix.view());
  deserialize_non_empty(res, input, quantizer.rotator.flip_bits.view());

  auto centers            = raft::make_device_matrix<float, int64_t>(res, n_lists, dim);
  auto doc_offsets        = raft::make_device_vector<int64_t, int64_t>(res, n_docs + 1);
  auto token_labels       = raft::make_device_vector<uint32_t, int64_t>(res, n_tokens);
  auto token_codes        = raft::make_device_matrix<uint32_t, int64_t>(res, n_tokens, n_words);
  auto token_scales       = raft::make_device_vector<float, int64_t>(res, n_tokens);
  auto token_error_bounds = raft::make_device_vector<float, int64_t>(res, n_tokens);
  auto doc_label_offsets  = raft::make_device_vector<int64_t, int64_t>(res, n_docs + 1);
  auto doc_labels         = raft::make_device_vector<uint32_t, int64_t>(res, n_doc_labels);
  auto list_offsets =
    raft::make_device_vector<int64_t, int64_t>(res, static_cast<int64_t>(n_lists) + 1);
  auto list_docs = raft::make_device_vector<uint32_t, int64_t>(res, n_pairs);
  cuvs::util::detail::deserialize_mdspan(res, input, centers.view());
  cuvs::util::detail::deserialize_mdspan(res, input, doc_offsets.view());
  cuvs::util::detail::deserialize_mdspan(res, input, token_labels.view());
  cuvs::util::detail::deserialize_mdspan(res, input, token_codes.view());
  cuvs::util::detail::deserialize_mdspan(res, input, token_scales.view());
  cuvs::util::detail::deserialize_mdspan(res, input, token_error_bounds.view());
  cuvs::util::detail::deserialize_mdspan(res, input, doc_label_offsets.view());
  cuvs::util::detail::deserialize_mdspan(res, input, doc_labels.view());
  cuvs::util::detail::deserialize_mdspan(res, input, list_offsets.view());
  cuvs::util::detail::deserialize_mdspan(res, input, list_docs.view());

  // The search indexes the arrays with each other's elements.
  check_offsets(res, raft::make_const_mdspan(doc_offsets.view()), n_tokens, "doc_offsets");
  check_offsets(
    res, raft::make_const_mdspan(doc_label_offsets.view()), n_doc_labels, "doc_label_offsets");
  const int64_t n_unpadded =
    thrust::count_if(raft::resource::get_thrust_policy(res),
                     doc_label_offsets.data_handle(),
                     doc_label_offsets.data_handle() + doc_label_offsets.extent(0),
                     [] __device__(int64_t offset) { return offset % kDocLabelGroup != 0; });
  RAFT_EXPECTS(n_unpadded == 0,
               "multi::ivf_rabitq::deserialize: the anchors of a document are not padded");
  check_offsets(res, raft::make_const_mdspan(list_offsets.view()), n_pairs, "list_offsets");
  check_ids(res, raft::make_const_mdspan(token_labels.view()), n_lists, "token_labels");
  check_ids(res, raft::make_const_mdspan(doc_labels.view()), n_lists, "doc_labels");
  check_ids(
    res, raft::make_const_mdspan(list_docs.view()), static_cast<uint32_t>(n_docs), "list_docs");

  index_access::quantizer(*idx)          = std::move(quantizer);
  index_access::centers(*idx)            = std::move(centers);
  index_access::doc_offsets(*idx)        = std::move(doc_offsets);
  index_access::token_labels(*idx)       = std::move(token_labels);
  index_access::token_codes(*idx)        = std::move(token_codes);
  index_access::token_scales(*idx)       = std::move(token_scales);
  index_access::token_error_bounds(*idx) = std::move(token_error_bounds);
  index_access::doc_label_offsets(*idx)  = std::move(doc_label_offsets);
  index_access::doc_labels(*idx)         = std::move(doc_labels);
  index_access::list_offsets(*idx)       = std::move(list_offsets);
  index_access::list_docs(*idx)          = std::move(list_docs);
  update_anchor_codes(res, *idx);
  update_max_doc_tokens(res, *idx);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
