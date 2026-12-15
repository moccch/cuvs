/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cstdint>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

/** Copies a device mdspan to a host vector. */
template <typename View>
inline auto to_host(raft::resources const& res, View view) -> std::vector<typename View::value_type>
{
  std::vector<typename View::value_type> out(view.size());
  if (!out.empty()) {
    raft::copy(out.data(), view.data_handle(), out.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  return out;
}

/** Host copy of every array of an index. */
struct host_index {
  std::vector<float> centers;
  std::vector<int64_t> doc_offsets;
  std::vector<uint32_t> token_labels;
  std::vector<uint32_t> token_codes;
  std::vector<float> token_scales;
  std::vector<float> token_error_bounds;
  std::vector<int64_t> doc_label_offsets;
  std::vector<uint32_t> doc_labels;
  std::vector<int64_t> list_offsets;
  std::vector<uint32_t> list_docs;
  std::vector<float> rotation_matrix;
  std::vector<uint8_t> flip_bits;

  host_index(raft::resources const& res, const index& idx)
    : centers(to_host(res, idx.centers())),
      doc_offsets(to_host(res, idx.doc_offsets())),
      token_labels(to_host(res, idx.token_labels())),
      token_codes(to_host(res, idx.token_codes())),
      token_scales(to_host(res, idx.token_scales())),
      token_error_bounds(to_host(res, idx.token_error_bounds())),
      doc_label_offsets(to_host(res, idx.doc_label_offsets())),
      doc_labels(to_host(res, idx.doc_labels())),
      list_offsets(to_host(res, idx.list_offsets())),
      list_docs(to_host(res, idx.list_docs())),
      rotation_matrix(to_host(res, idx.quantizer().rotator.rotation_matrix.view())),
      flip_bits(to_host(res, idx.quantizer().rotator.flip_bits.view()))
  {
  }
};

}  // namespace cuvs::neighbors::multi::ivf_rabitq
