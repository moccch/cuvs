/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>

#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>

#include <cstdint>

namespace cuvs::neighbors::multi::detail {

/** Checks that the ranges `offsets` start at 0, do not decrease and end at `expected_end`. */
inline void check_offsets(raft::resources const& res,
                          raft::device_vector_view<const int64_t, int64_t> offsets,
                          int64_t expected_end,
                          const char* name)
{
  const int64_t size = offsets.extent(0);
  RAFT_EXPECTS(size >= 1, "%s must hold at least one element", name);
  const int64_t* ptr  = offsets.data_handle();
  const int64_t n_bad = thrust::count_if(raft::resource::get_thrust_policy(res),
                                         thrust::make_counting_iterator<int64_t>(0),
                                         thrust::make_counting_iterator<int64_t>(size),
                                         [ptr, size, expected_end] __device__(int64_t i) {
                                           return (i == 0 ? ptr[i] != 0 : ptr[i] < ptr[i - 1]) ||
                                                  (i == size - 1 && ptr[i] != expected_end);
                                         });
  RAFT_EXPECTS(n_bad == 0,
               "%s must start at 0, not decrease and end at %ld",
               name,
               static_cast<long>(expected_end));
}

}  // namespace cuvs::neighbors::multi::detail
