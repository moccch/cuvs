/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../detail/smem_utils.cuh"
#include "../detail/chamfer_common.cuh"
#include "ivf_rabitq_query_blocks.hpp"

#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

using cuvs::neighbors::multi::detail::check_offsets;

/** Bits of a word of a token code: coordinate `j` is bit `j % 32` of word `j / 32`. */
inline constexpr uint32_t kBitsPerCodeWord = 32;

/**
 * Largest number of lists of an index: the search kernels keep an anchor in 24 bits, and the
 * anchors are padded to a multiple of 32.
 */
inline constexpr int64_t kMaxLists = (int64_t{1} << 24) - 32;

/** Largest number of words of a token code that the search kernels take. */
inline constexpr int64_t kMaxCodeWords = (int64_t{1} << 11) - 1;

/** Largest dimensionality of the token vectors, which leaves room for the padding of the codes. */
inline constexpr int64_t kMaxDim = int64_t{1} << 15;

/** Fills the unused slots of a list of documents. */
inline constexpr uint32_t kNoDoc = 0xffffffffu;

/** Fills the unused slots of a list of anchors. */
inline constexpr uint32_t kNoAnchor = 0xffffffffu;

/**
 * Whether the search kernels can be built for the architecture being targeted.
 *
 * They use integer `mma.sync`, `ldmatrix` and `cp.async`, which are sm_80 instructions, so the
 * guard has to be a preprocessor one. It is 1 in the host pass, where `__CUDA_ARCH__` is
 * undefined, so that the launchers always see the kernels; only the kernel bodies vary.
 * `search_arch_problem` keeps a launch from reaching the empty body of an older target.
 */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE 1
#else
#define CUVS_MULTI_IVF_RABITQ_SEARCH_DEVICE 0
#endif

/**
 * The token arrays of an index, as the search stages read them. The stages pass the arrays to
 * their kernels as separate `__restrict__` parameters.
 */
struct token_view {
  const int64_t* doc_offsets;  // [n_docs + 1]
  const uint32_t* labels;      // [n_tokens] anchor of every token
  const uint32_t* codes;       // [n_tokens, n_words]
  const float* scales;         // [n_tokens]
  const float* error_bounds;   // [n_tokens]
  int n_words;                 // words of a token code
};

/**
 * The query blocks of one batch, as the search stages read them. A stage uses the members that
 * the stages before it wrote; the others may be null.
 */
struct query_block_view {
  const int64_t* query_blocks;  // [n_queries + 1] block range of every query

  // Scores of every token slot with every anchor (see `compute_anchor_scores`).
  const int8_t* scores;   // [n_blocks, n_anchor_rows, kQueryBlockTokens]
  const uint32_t* marks;  // [n_blocks, n_anchor_rows / 32]
  int64_t n_anchor_rows;  // anchors, padded to a multiple of 32

  // One value per token slot, [n_blocks, kQueryBlockTokens] (see `compute_token_thresholds`).
  const float* factors;            // inner product per unit of an anchor score, 0 for padding
  const int8_t* thresholds;        // score from which an anchor is marked
  const int8_t* floors;            // stands for a score below the threshold
  const int8_t* probe_thresholds;  // score from which an anchor can be a probe

  // Operands for the token codes (see `make_query_code_operands`).
  const uint32_t* code_operands;  // [n_blocks, kQueryBlockTokens, n_operand_words, kCodeClasses]
  const float* code_factors;      // [n_blocks, kQueryBlockTokens, kCodeFactors]
};

/** Inclusive prefix sum of one value per lane of a warp. */
template <typename T>
__device__ inline auto warp_inclusive_scan(T value, int lane) -> T
{
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    const T below = __shfl_up_sync(0xffffffffu, value, offset);
    if (lane >= offset) { value += below; }
  }
  return value;
}

/** Maps a float to an unsigned integer of the same order; -0 and +0 map to the same value. */
__device__ inline auto ordered_key(float value) -> uint32_t
{
  uint32_t bits = __float_as_uint(value);
  if ((bits << 1) == 0) { bits = 0; }
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/**
 * Shared memory per thread block that every device of the search has, in bytes: 99 KiB, the limit
 * of the devices of compute capability 8.6 and 8.9. A kernel that takes a fixed amount of shared
 * memory fits it; the other kernels take what the current device has (see
 * `max_shared_memory_per_block`).
 */
inline constexpr size_t kMinSharedMemoryPerBlock = size_t{99} << 10;

/** Largest shared memory of a thread block on the current device, in bytes. */
inline auto max_shared_memory_per_block() -> size_t
{
  int device = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  int bytes = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return static_cast<size_t>(bytes);
}

/**
 * Warps per thread block for a kernel whose warps take `warp_bytes` of shared memory each:
 * `max_warps`, or as many as the shared memory of the device allows.
 */
inline auto warps_per_block(size_t warp_bytes, int max_warps) -> int
{
  const auto n_warps =
    static_cast<int>(std::min<size_t>(max_warps, max_shared_memory_per_block() / warp_bytes));
  RAFT_EXPECTS(n_warps >= 1, "the device has too little shared memory per thread block");
  return n_warps;
}

/**
 * Launches a kernel that takes `shared_bytes` of dynamic shared memory: `launch(kernel)` is the
 * launch itself. Raising the shared memory limit of a kernel and launching it are two steps,
 * which `safely_launch_kernel_with_smem_size` makes safe for concurrent searches.
 *
 * A kernel is a distinct function in every translation unit, so `launch` must launch the kernel
 * it is given, not name one.
 */
template <typename KernelT, typename LaunchT>
void launch_with_shared_memory(KernelT kernel, size_t shared_bytes, LaunchT const& launch)
{
  cudaKernel_t cuda_kernel;
  RAFT_CUDA_TRY(cudaGetKernel(&cuda_kernel, reinterpret_cast<const void*>(kernel)));
  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<std::decay_t<KernelT>>(
    static_cast<uint32_t>(shared_bytes), [&] { launch(kernel); }, cuda_kernel);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
