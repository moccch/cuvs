/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resources.hpp>

namespace cuvs::neighbors::multi::ivf_rabitq {

index::index(raft::resources const& res)
  : quantizer_(res),
    centers_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    doc_offsets_(raft::make_device_vector<int64_t, int64_t>(res, 0)),
    token_labels_(raft::make_device_vector<uint32_t, int64_t>(res, 0)),
    token_codes_(raft::make_device_matrix<uint32_t, int64_t>(res, 0, 0)),
    token_scales_(raft::make_device_vector<float, int64_t>(res, 0)),
    token_error_bounds_(raft::make_device_vector<float, int64_t>(res, 0)),
    doc_label_offsets_(raft::make_device_vector<int64_t, int64_t>(res, 0)),
    doc_labels_(raft::make_device_vector<uint32_t, int64_t>(res, 0)),
    list_offsets_(raft::make_device_vector<int64_t, int64_t>(res, 0)),
    list_docs_(raft::make_device_vector<uint32_t, int64_t>(res, 0)),
    anchor_codes_(raft::make_device_matrix<int8_t, int64_t>(res, 0, 0)),
    anchor_sample_codes_(raft::make_device_matrix<int8_t, int64_t>(res, 0, 0))
{
}

cuvs::distance::DistanceType index::metric() const noexcept
{
  return cuvs::distance::DistanceType::InnerProduct;
}

uint32_t index::dim() const noexcept { return static_cast<uint32_t>(centers_.extent(1)); }

uint32_t index::n_lists() const noexcept { return static_cast<uint32_t>(centers_.extent(0)); }

int64_t index::size() const noexcept
{
  return doc_offsets_.extent(0) > 0 ? doc_offsets_.extent(0) - 1 : 0;
}

int64_t index::n_tokens() const noexcept { return token_labels_.extent(0); }

uint32_t index::n_code_words() const noexcept
{
  return static_cast<uint32_t>(token_codes_.extent(1));
}

const cuvs::preprocessing::quantize::rabitq::quantizer<float>& index::quantizer() const noexcept
{
  return quantizer_;
}

raft::device_matrix_view<const float, int64_t, raft::row_major> index::centers() const noexcept
{
  return centers_.view();
}

raft::device_vector_view<const int64_t, int64_t> index::doc_offsets() const noexcept
{
  return doc_offsets_.view();
}

raft::device_vector_view<const uint32_t, int64_t> index::token_labels() const noexcept
{
  return token_labels_.view();
}

raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> index::token_codes()
  const noexcept
{
  return token_codes_.view();
}

raft::device_vector_view<const float, int64_t> index::token_scales() const noexcept
{
  return token_scales_.view();
}

raft::device_vector_view<const float, int64_t> index::token_error_bounds() const noexcept
{
  return token_error_bounds_.view();
}

raft::device_vector_view<const int64_t, int64_t> index::doc_label_offsets() const noexcept
{
  return doc_label_offsets_.view();
}

raft::device_vector_view<const uint32_t, int64_t> index::doc_labels() const noexcept
{
  return doc_labels_.view();
}

raft::device_vector_view<const int64_t, int64_t> index::list_offsets() const noexcept
{
  return list_offsets_.view();
}

raft::device_vector_view<const uint32_t, int64_t> index::list_docs() const noexcept
{
  return list_docs_.view();
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
