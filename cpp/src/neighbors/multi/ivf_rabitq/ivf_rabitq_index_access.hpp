/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * The anchors of a document in `doc_labels` are padded to a multiple of this number, so that the
 * search reads them 16 bytes at a time.
 */
inline constexpr int64_t kDocLabelGroup = 4;

/** Internal access to the mutable state of the index. */
struct index_access {
  static auto quantizer(index& idx) -> cuvs::preprocessing::quantize::rabitq::quantizer<float>&
  {
    return idx.quantizer_;
  }
  static auto centers(index& idx) -> raft::device_matrix<float, int64_t, raft::row_major>&
  {
    return idx.centers_;
  }
  static auto doc_offsets(index& idx) -> raft::device_vector<int64_t, int64_t>&
  {
    return idx.doc_offsets_;
  }
  static auto token_labels(index& idx) -> raft::device_vector<uint32_t, int64_t>&
  {
    return idx.token_labels_;
  }
  static auto token_codes(index& idx) -> raft::device_matrix<uint32_t, int64_t, raft::row_major>&
  {
    return idx.token_codes_;
  }
  static auto token_scales(index& idx) -> raft::device_vector<float, int64_t>&
  {
    return idx.token_scales_;
  }
  static auto token_error_bounds(index& idx) -> raft::device_vector<float, int64_t>&
  {
    return idx.token_error_bounds_;
  }
  static auto doc_label_offsets(index& idx) -> raft::device_vector<int64_t, int64_t>&
  {
    return idx.doc_label_offsets_;
  }
  static auto doc_labels(index& idx) -> raft::device_vector<uint32_t, int64_t>&
  {
    return idx.doc_labels_;
  }
  static auto list_offsets(index& idx) -> raft::device_vector<int64_t, int64_t>&
  {
    return idx.list_offsets_;
  }
  static auto list_docs(index& idx) -> raft::device_vector<uint32_t, int64_t>&
  {
    return idx.list_docs_;
  }
  static auto anchor_codes(index& idx) -> raft::device_matrix<int8_t, int64_t, raft::row_major>&
  {
    return idx.anchor_codes_;
  }
  static auto anchor_codes(const index& idx)
    -> raft::device_matrix_view<const int8_t, int64_t, raft::row_major>
  {
    return idx.anchor_codes_.view();
  }
  static auto anchor_sample_codes(index& idx)
    -> raft::device_matrix<int8_t, int64_t, raft::row_major>&
  {
    return idx.anchor_sample_codes_;
  }
  static auto anchor_sample_codes(const index& idx)
    -> raft::device_matrix_view<const int8_t, int64_t, raft::row_major>
  {
    return idx.anchor_sample_codes_.view();
  }
  static auto anchor_code_scale(index& idx) -> float& { return idx.anchor_code_scale_; }
  static auto anchor_code_scale(const index& idx) -> float { return idx.anchor_code_scale_; }
  static auto anchor_score_multiplier(index& idx) -> int32_t&
  {
    return idx.anchor_score_multiplier_;
  }
  static auto anchor_score_multiplier(const index& idx) -> int32_t
  {
    return idx.anchor_score_multiplier_;
  }
  static auto max_doc_tokens(index& idx) -> int64_t& { return idx.max_doc_tokens_; }
  static auto max_doc_tokens(const index& idx) -> int64_t { return idx.max_doc_tokens_; }
};

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
