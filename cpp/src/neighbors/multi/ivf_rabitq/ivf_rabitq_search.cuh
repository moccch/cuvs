/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../detail/chamfer_common.hpp"
#include "ivf_rabitq_anchor_scores.cuh"
#include "ivf_rabitq_band_scores.hpp"
#include "ivf_rabitq_bands.cuh"
#include "ivf_rabitq_candidates.cuh"
#include "ivf_rabitq_code_scores.cuh"
#include "ivf_rabitq_common.cuh"
#include "ivf_rabitq_index_access.hpp"
#include "ivf_rabitq_probe_select.cuh"
#include "ivf_rabitq_quantize.cuh"

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/multi/ivf_rabitq.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

using cuvs::neighbors::multi::detail::kNoScore;

/**
 * The search of one batch of queries runs in four stages on the device:
 *
 * 1. Anchor scores (`score_anchors`): the scores of every query token with every anchor.
 * 2. Shortlist (`select_shortlist`): every token probes its best anchors, and the documents of
 *    the probed lists are ranked by their anchor-level scores.
 * 3. Code scores (`compute_code_scores`): the shortlisted documents are scored from their token
 *    codes.
 * 4. Bands (`compute_bands`), for a search with rerank: the tokens of the best documents that
 *    the host scores exactly.
 *
 * The stages work on query blocks: the tokens of a query fill consecutive blocks of
 * `kQueryBlockTokens` token slots, which are the rows of the 8-bit matrix products.
 */

/** Fraction of the free workspace that the temporary arrays of one batch of queries may take. */
inline constexpr double kBatchWorkspaceFraction = 0.5;

/**
 * Largest number of candidates of a query. A query whose lists hold more documents keeps those
 * of the smallest ids.
 */
inline constexpr int64_t kMaxCandidates = int64_t{1} << 17;

/**
 * Workspace memory that `search_batch` takes per query block of a batch, in bytes, with or
 * without the bands of the finalists.
 */
inline auto query_block_bytes(const search_params& params, const index& idx, bool with_bands)
  -> double
{
  const auto n_rows        = static_cast<double>(index_access::anchor_codes(idx).extent(0));
  const auto n_sample_rows = static_cast<double>(index_access::anchor_sample_codes(idx).extent(0));
  const auto padded_dim    = static_cast<double>(idx.quantizer().encoder.padded_dim);
  const auto n_candidates  = static_cast<double>(std::min<int64_t>(idx.size(), kMaxCandidates));
  const double per_slot =
    static_cast<double>(index_access::anchor_codes(idx).extent(1)) +
    2.0 * padded_dim * sizeof(float) +
    static_cast<double>(raft::round_up_safe<int64_t>(idx.n_code_words(), kCodeWords)) *
      kCodeClasses * sizeof(uint32_t) +
    (kCodeFactors + 1) * sizeof(float) + 3.0 + params.n_probes * sizeof(uint32_t);
  double bytes = kQueryBlockTokens * (per_slot + n_rows + n_sample_rows) + n_rows / 8.0 +
                 n_candidates * (sizeof(uint32_t) + sizeof(float)) +
                 static_cast<double>(union_scratch_words(idx.size())) * sizeof(uint32_t) +
                 params.n_shortlist * (sizeof(uint32_t) + sizeof(float));
  if (with_bands) {
    // The bands of two batches are alive at a time, and the temporary arrays of one: the
    // buckets, the queue of the bands to cut and the masks.
    const auto tile_capacity =
      static_cast<double>(code_scores::band_tile_capacity(index_access::max_doc_tokens(idx)));
    bytes += static_cast<double>(params.n_finalists) *
             (2.0 * (kQueryBlockTokens * (1.0 + params.max_band_size * sizeof(uint32_t)) +
                     sizeof(float) + 3.0 * sizeof(int64_t)) +
              2.0 * code_scores::kBandBuckets * sizeof(uint32_t) +
              kQueryBlockTokens * sizeof(code_scores::cut_band) +
              tile_capacity * kQueryBlockTokens * sizeof(uint16_t));
  }
  return bytes;
}

/**
 * Workspace memory that `search_batch` takes for the bands of a batch whatever its number of
 * queries, in bytes.
 */
inline auto band_batch_bytes(const index& idx) -> double
{
  return static_cast<double>(cut_kernel_blocks() * code_scores::kCutWarps *
                             code_scores::cut_scratch_words(index_access::max_doc_tokens(idx))) *
         sizeof(uint32_t);
}

/** The token arrays of `idx`, as the search stages read them. */
inline auto make_token_view(const index& idx) -> token_view
{
  return token_view{idx.doc_offsets().data_handle(),
                    idx.token_labels().data_handle(),
                    idx.token_codes().data_handle(),
                    idx.token_scales().data_handle(),
                    idx.token_error_bounds().data_handle(),
                    static_cast<int>(idx.n_code_words())};
}

/** The device arrays of the query blocks of one batch (see `query_block_view`). */
struct device_query_blocks {
  device_query_blocks(int64_t n_blocks,
                      const index& idx,
                      cuda::stream_ref stream,
                      cuda::mr::device_resource_ref mr)
    : n_anchor_rows(index_access::anchor_codes(idx).extent(0)),
      n_operand_words(raft::round_up_safe<int64_t>(idx.n_code_words(), kCodeWords)),
      scores(n_blocks * n_anchor_rows * kQueryBlockTokens, stream, mr),
      marks(n_blocks * (n_anchor_rows / 32), stream, mr),
      factors(n_blocks * kQueryBlockTokens, stream, mr),
      thresholds(n_blocks * kQueryBlockTokens, stream, mr),
      floors(n_blocks * kQueryBlockTokens, stream, mr),
      probe_thresholds(n_blocks * kQueryBlockTokens, stream, mr),
      code_operands(n_blocks * kQueryBlockTokens * n_operand_words * kCodeClasses, stream, mr),
      code_factors(n_blocks * kQueryBlockTokens * kCodeFactors, stream, mr)
  {
  }

  /** The arrays for the stages; `query_blocks` is the block range of every query. */
  [[nodiscard]] auto view(const int64_t* query_blocks) const -> query_block_view
  {
    return query_block_view{query_blocks,
                            scores.data(),
                            marks.data(),
                            n_anchor_rows,
                            factors.data(),
                            thresholds.data(),
                            floors.data(),
                            probe_thresholds.data(),
                            code_operands.data(),
                            code_factors.data()};
  }

  int64_t n_anchor_rows;
  int64_t n_operand_words;
  rmm::device_uvector<int8_t> scores;
  rmm::device_uvector<uint32_t> marks;
  rmm::device_uvector<float> factors;
  rmm::device_uvector<int8_t> thresholds;
  rmm::device_uvector<int8_t> floors;
  rmm::device_uvector<int8_t> probe_thresholds;
  rmm::device_uvector<uint32_t> code_operands;
  rmm::device_uvector<float> code_factors;
};

/** The finalists of a batch of queries and their bands (see `band_view`). */
struct device_bands {
  device_bands(int64_t n_queries,
               int64_t n_blocks,
               const search_params& params,
               cuda::stream_ref stream,
               cuda::mr::device_resource_ref mr)
    : finalists(n_queries * params.n_finalists, stream, mr),
      estimates(n_queries * params.n_finalists, stream, mr),
      finalist_begins(n_queries * params.n_finalists, stream, mr),
      band_begins(n_blocks * params.n_finalists, stream, mr),
      band_sizes(n_blocks * params.n_finalists * kQueryBlockTokens, stream, mr),
      band_tokens(band_sizes.size() * params.max_band_size, stream, mr),
      counters(kBandCounters, stream, mr)
  {
  }

  [[nodiscard]] auto view() -> band_view
  {
    return band_view{finalist_begins.data(),
                     band_begins.data(),
                     band_sizes.data(),
                     band_tokens.data(),
                     counters.data()};
  }

  rmm::device_uvector<int64_t> finalists;  // [n_queries, n_finalists]
  rmm::device_uvector<float> estimates;    // [n_queries, n_finalists]
  rmm::device_uvector<int64_t> finalist_begins;
  rmm::device_uvector<uint64_t> band_begins;
  rmm::device_uvector<uint8_t> band_sizes;
  rmm::device_uvector<uint32_t> band_tokens;
  rmm::device_uvector<uint64_t> counters;
};

/** Host copy of the finalists of a batch of queries and their bands, for `score_bands`. */
struct host_band_arrays {
  /**
   * Copies `bands` on `stream`, without waiting for it; `n_band_tokens` entries of the band
   * tokens are in use.
   */
  void copy_from(const device_bands& bands, uint64_t n_band_tokens, cuda::stream_ref stream)
  {
    finalists.resize(bands.finalists.size());
    finalist_begins.resize(bands.finalist_begins.size());
    band_begins.resize(bands.band_begins.size());
    band_sizes.resize(bands.band_sizes.size());
    band_tokens.resize(n_band_tokens);
    raft::copy(finalists.data(), bands.finalists.data(), finalists.size(), stream);
    raft::copy(
      finalist_begins.data(), bands.finalist_begins.data(), finalist_begins.size(), stream);
    raft::copy(band_begins.data(), bands.band_begins.data(), band_begins.size(), stream);
    raft::copy(band_sizes.data(), bands.band_sizes.data(), band_sizes.size(), stream);
    raft::copy(band_tokens.data(), bands.band_tokens.data(), band_tokens.size(), stream);
  }

  [[nodiscard]] auto view(int64_t n_finalists) const -> host_bands
  {
    return host_bands{n_finalists,
                      finalists.data(),
                      finalist_begins.data(),
                      band_begins.data(),
                      band_sizes.data(),
                      band_tokens.data()};
  }

  std::vector<int64_t> finalists;
  std::vector<int64_t> finalist_begins;
  std::vector<uint64_t> band_begins;
  std::vector<uint8_t> band_sizes;
  std::vector<uint32_t> band_tokens;
};

/**
 * Counts the queries of a search that had more than `kMaxCandidates` candidates and warns about
 * them. An index of at most `kMaxCandidates` documents has no such query and no counter.
 */
class cut_query_counter {
 public:
  cut_query_counter(raft::resources const& res, const index& idx)
    : count_(idx.size() > kMaxCandidates ? 1 : 0,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res))
  {
    if (count_.is_empty()) { return; }
    RAFT_CUDA_TRY(cudaMemsetAsync(
      count_.data(), 0, sizeof(uint32_t), raft::resource::get_cuda_stream(res).get()));
  }

  /** The counter for `union_posting_lists`, or null. */
  [[nodiscard]] auto data() -> uint32_t* { return count_.is_empty() ? nullptr : count_.data(); }

  /** Waits for the batches of the search and warns if candidates were cut. */
  void report(raft::resources const& res) const
  {
    if (count_.is_empty()) { return; }
    uint32_t n_cut_queries = 0;
    raft::copy(&n_cut_queries, count_.data(), 1, raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    if (n_cut_queries > 0) {
      RAFT_LOG_WARN(
        "multi::ivf_rabitq::search: %u queries had more than %ld candidates and kept those of the "
        "smallest ids. Build the index with more lists or search with fewer probes.",
        n_cut_queries,
        static_cast<long>(kMaxCandidates));
    }
  }

 private:
  rmm::device_uvector<uint32_t> count_;
};

/**
 * Rotates the query tokens like the document tokens were rotated before they were encoded.
 *
 * @param[out] rotated `[n_query_tokens, padded_dim]`
 */
template <typename T>
void rotate_query_tokens(raft::resources const& res,
                         const index& idx,
                         raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                         raft::device_matrix_view<float, int64_t, raft::row_major> rotated)
{
  const int64_t n_query_tokens = query_tokens.extent(0);
  const int64_t dim            = query_tokens.extent(1);
  const int64_t padded_dim     = rotated.extent(1);
  if constexpr (std::is_same_v<T, float>) {
    if (dim == padded_dim) {
      cuvs::preprocessing::quantize::rabitq::rotate(
        res, idx.quantizer().rotator, query_tokens, rotated);
      return;
    }
  }
  // The rotation takes single-precision rows of `padded_dim` values.
  const T* queries_ptr = query_tokens.data_handle();
  rmm::device_uvector<float> padded(n_query_tokens * padded_dim,
                                    raft::resource::get_cuda_stream(res),
                                    raft::resource::get_workspace_resource_ref(res));
  auto padded_view =
    raft::make_device_matrix_view<float, int64_t>(padded.data(), n_query_tokens, padded_dim);
  raft::linalg::map_offset(res, padded_view, [queries_ptr, dim, padded_dim] __device__(int64_t i) {
    const int64_t row = i / padded_dim;
    const int64_t col = i % padded_dim;
    return col < dim ? static_cast<float>(queries_ptr[row * dim + col]) : 0.0f;
  });
  cuvs::preprocessing::quantize::rabitq::rotate(
    res, idx.quantizer().rotator, raft::make_const_mdspan(padded_view), rotated);
}

/**
 * Stage 1: scores every query token with every anchor.
 *
 * Quantizes the query tokens to 8-bit rows, places the thresholds of every token from its scores
 * with the sampled anchors, and then scores all anchors, marking those that reach a threshold.
 * Fills the anchor scores, marks, factors and thresholds of `blocks`.
 */
template <typename T>
void score_anchors(raft::resources const& res,
                   const search_params& params,
                   const index& idx,
                   raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                   raft::device_vector_view<const int64_t, int64_t> block_offsets,
                   device_query_blocks& blocks)
{
  auto stream              = raft::resource::get_cuda_stream(res);
  auto mr                  = raft::resource::get_workspace_resource_ref(res);
  const int64_t n_blocks   = block_offsets.extent(0) - 1;
  const int64_t n_anchors  = idx.n_lists();
  const auto anchors       = index_access::anchor_codes(idx);
  const auto samples       = index_access::anchor_sample_codes(idx);
  const int64_t score_dim  = anchors.extent(1);
  const int64_t n_samples  = raft::div_rounding_up_safe<int64_t>(n_anchors, kAnchorSampleStride);
  const int32_t multiplier = index_access::anchor_score_multiplier(idx);

  rmm::device_uvector<int8_t> token_rows(n_blocks * kQueryBlockTokens * score_dim, stream, mr);
  quantize_query_tokens(res,
                        query_tokens.data_handle(),
                        query_tokens.extent(1),
                        block_offsets.data_handle(),
                        n_blocks,
                        token_rows.data(),
                        score_dim,
                        blocks.factors.data());
  {
    rmm::device_uvector<int8_t> sample_scores(
      n_blocks * samples.extent(0) * kQueryBlockTokens, stream, mr);
    compute_anchor_scores(res,
                          samples.data_handle(),
                          n_samples,
                          samples.extent(0),
                          score_dim,
                          token_rows.data(),
                          n_blocks,
                          multiplier,
                          nullptr,
                          sample_scores.data(),
                          nullptr);
    compute_token_thresholds(res,
                             sample_scores.data(),
                             n_samples,
                             samples.extent(0),
                             blocks.factors.data(),
                             n_blocks,
                             static_cast<int>(params.n_probes),
                             blocks.thresholds.data(),
                             blocks.floors.data(),
                             blocks.probe_thresholds.data());
  }
  compute_anchor_scores(res,
                        anchors.data_handle(),
                        n_anchors,
                        anchors.extent(0),
                        score_dim,
                        token_rows.data(),
                        n_blocks,
                        multiplier,
                        blocks.thresholds.data(),
                        blocks.scores.data(),
                        blocks.marks.data());
}

/**
 * Stage 2: selects the shortlist of every query.
 *
 * Every query token probes its best anchors. The candidates of a query are the documents of the
 * lists that its tokens probe, and its shortlist the candidates of the best anchor-level scores.
 *
 * @param[out] shortlist `[n_queries, n_shortlist]` documents, `kNoDoc` after the last one
 * @param[in,out] n_cut_queries if not null, counts the queries that had more candidates than
 *   `kMaxCandidates`
 */
inline void select_shortlist(raft::resources const& res,
                             const search_params& params,
                             const index& idx,
                             const query_block_view& queries,
                             int64_t n_queries,
                             int64_t n_blocks,
                             int64_t max_query_blocks,
                             uint32_t* shortlist,
                             uint32_t* n_cut_queries)
{
  auto stream                  = raft::resource::get_cuda_stream(res);
  auto mr                      = raft::resource::get_workspace_resource_ref(res);
  const auto n_probes          = static_cast<int>(params.n_probes);
  const int64_t max_candidates = std::min<int64_t>(idx.size(), kMaxCandidates);

  rmm::device_uvector<uint32_t> candidates(n_queries * max_candidates, stream, mr);
  rmm::device_uvector<uint32_t> counts(n_queries, stream, mr);
  {
    rmm::device_uvector<uint32_t> probes(n_blocks * kQueryBlockTokens * n_probes, stream, mr);
    select_probes(res, queries, n_blocks, n_probes, probes.data());
    union_posting_lists(res,
                        probes.data(),
                        kQueryBlockTokens * n_probes,
                        queries.query_blocks,
                        idx.list_offsets().data_handle(),
                        idx.list_docs().data_handle(),
                        idx.size(),
                        n_queries,
                        max_candidates,
                        candidates.data(),
                        counts.data(),
                        n_cut_queries);
  }
  rmm::device_uvector<float> candidate_scores(n_queries * max_candidates, stream, mr);
  score_candidates(res,
                   candidates.data(),
                   counts.data(),
                   max_candidates,
                   idx.doc_label_offsets().data_handle(),
                   idx.doc_labels().data_handle(),
                   queries,
                   max_query_blocks,
                   n_queries,
                   candidate_scores.data());
  select_candidates(res,
                    candidates.data(),
                    candidate_scores.data(),
                    counts.data(),
                    max_candidates,
                    n_queries,
                    params.n_shortlist,
                    shortlist);
}

/**
 * Searches one batch of queries.
 *
 * @param[in] query_tokens the tokens of the batch `[n_tokens, dim]`
 * @param[in] block_offsets token range of every query block `[n_blocks + 1]`
 * @param[in] query_blocks block range of every query `[n_queries + 1]`
 * @param[in] max_query_blocks largest number of blocks of a query
 * @param[out] neighbors the documents of the best estimates `[n_queries, k]`
 * @param[out] distances their estimates `[n_queries, k]`
 * @param[in,out] n_cut_queries if not null, counts the queries that had more candidates than
 *   `kMaxCandidates`
 * @param[out] bands if not null, receives the bands of `neighbors`
 */
template <typename T>
void search_batch(raft::resources const& res,
                  const search_params& params,
                  const index& idx,
                  raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                  raft::device_vector_view<const int64_t, int64_t> block_offsets,
                  raft::device_vector_view<const int64_t, int64_t> query_blocks,
                  int64_t max_query_blocks,
                  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
                  uint32_t* n_cut_queries,
                  device_bands* bands = nullptr)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);

  const int64_t n_queries   = neighbors.extent(0);
  const int64_t k           = neighbors.extent(1);
  const int64_t n_blocks    = block_offsets.extent(0) - 1;
  const int64_t n_shortlist = params.n_shortlist;
  RAFT_EXPECTS(n_blocks < code_scores::kMaxBlocks, "too many query blocks in a batch");

  device_query_blocks blocks(n_blocks, idx, stream, mr);
  score_anchors(res, params, idx, query_tokens, block_offsets, blocks);
  {
    // The rotated query tokens become the operands of the scores with the token codes.
    const int64_t padded_dim = idx.quantizer().encoder.padded_dim;
    rmm::device_uvector<float> rotated(query_tokens.extent(0) * padded_dim, stream, mr);
    rotate_query_tokens(res,
                        idx,
                        query_tokens,
                        raft::make_device_matrix_view<float, int64_t>(
                          rotated.data(), query_tokens.extent(0), padded_dim));
    make_query_code_operands(res,
                             rotated.data(),
                             padded_dim,
                             block_offsets.data_handle(),
                             n_blocks,
                             static_cast<int>(params.query_bits),
                             blocks.factors.data(),
                             anchor_score_unit(idx),
                             blocks.code_operands.data(),
                             blocks.code_factors.data());
  }
  const auto queries = blocks.view(query_blocks.data_handle());
  const auto tokens  = make_token_view(idx);

  rmm::device_uvector<uint32_t> shortlist(n_queries * n_shortlist, stream, mr);
  select_shortlist(res,
                   params,
                   idx,
                   queries,
                   n_queries,
                   n_blocks,
                   max_query_blocks,
                   shortlist.data(),
                   n_cut_queries);

  rmm::device_uvector<float> estimates(n_queries * n_shortlist, stream, mr);
  compute_code_scores(
    res, shortlist.data(), n_queries, n_shortlist, tokens, queries, estimates.data());
  select_neighbors(res,
                   shortlist.data(),
                   estimates.data(),
                   n_queries,
                   n_shortlist,
                   k,
                   neighbors.data_handle(),
                   distances.data_handle());
  if (bands == nullptr) { return; }

  compute_bands(res,
                neighbors.data_handle(),
                n_queries,
                n_blocks,
                k,
                tokens,
                queries,
                params.band_epsilon,
                static_cast<int>(params.max_band_size),
                index_access::max_doc_tokens(idx),
                bands->view());
}

/** Validates the inputs of a search and returns the query offsets in host memory. */
template <typename T>
auto check_search_inputs(raft::resources const& res,
                         const search_params& params,
                         const index& idx,
                         raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                         raft::device_vector_view<const int64_t, int64_t> query_offsets,
                         raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                         raft::device_matrix_view<float, int64_t, raft::row_major> distances)
  -> std::vector<int64_t>
{
  const int64_t n_queries = neighbors.extent(0);
  const int64_t k         = neighbors.extent(1);
  RAFT_EXPECTS(idx.size() > 0, "the index is empty");
  RAFT_EXPECTS(query_tokens.extent(1) == static_cast<int64_t>(idx.dim()),
               "the query tokens must have the dimensionality of the index (%u), but it is %ld",
               idx.dim(),
               static_cast<long>(query_tokens.extent(1)));
  RAFT_EXPECTS(query_offsets.extent(0) == n_queries + 1,
               "query_offsets must hold n_queries + 1 elements");
  RAFT_EXPECTS(distances.extent(0) == n_queries && distances.extent(1) == k,
               "neighbors and distances must have the same shape");
  RAFT_EXPECTS(k > 0, "k must be positive");
  RAFT_EXPECTS(params.n_probes > 0 && params.n_probes <= idx.n_lists() &&
                 params.n_probes <= static_cast<uint32_t>(kMaxProbes),
               "n_probes must be in [1, min(n_lists, %d)]",
               kMaxProbes);
  RAFT_EXPECTS(static_cast<int64_t>(params.n_shortlist) >= k, "n_shortlist must be at least k");
  RAFT_EXPECTS(params.query_bits >= 1 && params.query_bits <= static_cast<uint32_t>(kCodeQueryBits),
               "query_bits must be in [1, %d]",
               kCodeQueryBits);
  RAFT_EXPECTS(params.max_query_tokens_per_batch > 0,
               "max_query_tokens_per_batch must be positive");
  RAFT_EXPECTS(static_cast<int64_t>(idx.n_lists()) <= kMaxLists,
               "the index must have at most %ld lists",
               static_cast<long>(kMaxLists));
  const auto arch_problem = search_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "multi::ivf_rabitq::search %s", arch_problem.c_str());

  std::vector<int64_t> offsets(n_queries + 1);
  raft::copy(offsets.data(),
             query_offsets.data_handle(),
             offsets.size(),
             raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(offsets.front() == 0, "query_offsets must start at 0");
  RAFT_EXPECTS(offsets.back() == query_tokens.extent(0),
               "query_offsets must end at the number of query tokens");
  RAFT_EXPECTS(std::is_sorted(offsets.begin(), offsets.end()), "query_offsets must not decrease");
  return offsets;
}

/** A batch of consecutive queries. The offsets are relative to the batch. */
struct query_batch {
  int64_t first;
  int64_t last;
  int64_t first_token;
  int64_t max_query_blocks;            // largest number of query blocks of a query
  std::vector<int64_t> query_offsets;  // token range of every query [n_queries + 1]
  std::vector<int64_t> block_offsets;  // token range of every query block [n_blocks + 1]
  std::vector<int64_t> query_blocks;   // range of the query blocks of every query [n_queries + 1]

  [[nodiscard]] auto n_queries() const -> int64_t { return last - first; }
  [[nodiscard]] auto n_tokens() const -> int64_t { return query_offsets.back(); }
  [[nodiscard]] auto n_blocks() const -> int64_t { return query_blocks.back(); }
};

/**
 * Plans the batches of a search on the host from the lengths of the queries. A batch holds as
 * many queries as `max_query_tokens_per_batch` and the workspace allow, and at least one query.
 */
class batch_planner {
 public:
  batch_planner(raft::resources const& res,
                const search_params& params,
                const index& idx,
                const std::vector<int64_t>& offsets,
                bool with_bands)
    : offsets_(offsets),
      workspace_bytes_(kBatchWorkspaceFraction *
                         static_cast<double>(raft::resource::get_workspace_free_bytes(res)) -
                       (with_bands ? band_batch_bytes(idx) : 0.0)),
      bytes_per_block_(query_block_bytes(params, idx, with_bands)),
      // The kernels index the token slots of a batch with 32-bit integers.
      max_tokens_(
        std::min<int64_t>(params.max_query_tokens_per_batch, std::numeric_limits<int32_t>::max()))
  {
  }

  /** The batch that starts with query `first`. */
  [[nodiscard]] auto batch(int64_t first) const -> query_batch
  {
    // A query of n tokens takes ceil(n / kQueryBlockTokens) query blocks.
    const auto n_query_blocks = [this](int64_t q) {
      return raft::div_rounding_up_safe<int64_t>(offsets_[q + 1] - offsets_[q], kQueryBlockTokens);
    };
    // A query without tokens is charged one block, for the arrays that a batch holds per query.
    const auto n_charged_blocks = [&](int64_t q) {
      return std::max<int64_t>(1, n_query_blocks(q));
    };
    const auto n_queries = static_cast<int64_t>(offsets_.size()) - 1;
    int64_t last         = first + 1;
    int64_t n_blocks     = n_charged_blocks(first);
    while (last < n_queries && offsets_[last + 1] - offsets_[first] <= max_tokens_ &&
           static_cast<double>(n_blocks + n_charged_blocks(last)) * bytes_per_block_ <=
             workspace_bytes_) {
      n_blocks += n_charged_blocks(last);
      last++;
    }

    query_batch out{first, last, offsets_[first], 0, {}, {}, {}};
    out.query_offsets.reserve(last - first + 1);
    out.block_offsets.reserve(n_blocks + 1);
    out.query_blocks.reserve(last - first + 1);
    for (int64_t q = first; q < last; q++) {
      out.query_offsets.push_back(offsets_[q] - out.first_token);
      out.query_blocks.push_back(static_cast<int64_t>(out.block_offsets.size()));
      out.max_query_blocks = std::max(out.max_query_blocks, n_query_blocks(q));
      for (int64_t token = offsets_[q]; token < offsets_[q + 1]; token += kQueryBlockTokens) {
        out.block_offsets.push_back(token - out.first_token);
      }
    }
    out.query_offsets.push_back(offsets_[last] - out.first_token);
    out.query_blocks.push_back(static_cast<int64_t>(out.block_offsets.size()));
    out.block_offsets.push_back(offsets_[last] - out.first_token);
    return out;
  }

 private:
  const std::vector<int64_t>& offsets_;
  double workspace_bytes_;
  double bytes_per_block_;
  int64_t max_tokens_;
};

/** Copies the offsets of `batch` to the device and searches it; the batch must have tokens. */
template <typename T>
void search_batch(raft::resources const& res,
                  const search_params& params,
                  const index& idx,
                  raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
                  const query_batch& batch,
                  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
                  uint32_t* n_cut_queries,
                  device_bands* bands = nullptr)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<int64_t> block_offsets(batch.block_offsets.size(), stream, mr);
  rmm::device_uvector<int64_t> query_blocks(batch.query_blocks.size(), stream, mr);
  raft::copy(block_offsets.data(), batch.block_offsets.data(), batch.block_offsets.size(), stream);
  raft::copy(query_blocks.data(), batch.query_blocks.data(), batch.query_blocks.size(), stream);
  search_batch(
    res,
    params,
    idx,
    raft::make_device_matrix_view<const T, int64_t>(
      query_tokens.data_handle() + batch.first_token * query_tokens.extent(1),
      batch.n_tokens(),
      query_tokens.extent(1)),
    raft::make_device_vector_view<const int64_t, int64_t>(block_offsets.data(),
                                                          block_offsets.size()),
    raft::make_device_vector_view<const int64_t, int64_t>(query_blocks.data(), query_blocks.size()),
    batch.max_query_blocks,
    neighbors,
    distances,
    n_cut_queries,
    bands);
}

/** Validates the inputs and searches the queries batch by batch. */
template <typename T>
void search(raft::resources const& res,
            const search_params& params,
            const index& idx,
            raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  const int64_t n_queries = neighbors.extent(0);
  const int64_t k         = neighbors.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "multi::ivf_rabitq::search(n_queries = %zu, n_query_tokens = %zu, k = %zu)",
    static_cast<size_t>(n_queries),
    static_cast<size_t>(query_tokens.extent(0)),
    static_cast<size_t>(k));

  const auto offsets =
    check_search_inputs(res, params, idx, query_tokens, query_offsets, neighbors, distances);
  cut_query_counter cut_queries(res, idx);
  const batch_planner planner(res, params, idx, offsets, false);
  for (int64_t first = 0; first < n_queries;) {
    const auto batch     = planner.batch(first);
    auto batch_neighbors = raft::make_device_matrix_view<int64_t, int64_t>(
      neighbors.data_handle() + first * k, batch.n_queries(), k);
    auto batch_distances = raft::make_device_matrix_view<float, int64_t>(
      distances.data_handle() + first * k, batch.n_queries(), k);
    if (batch.n_tokens() == 0) {
      // Queries without tokens have no neighbors.
      raft::matrix::fill(res, batch_neighbors, int64_t{-1});
      raft::matrix::fill(res, batch_distances, kNoScore);
    } else {
      search_batch(res,
                   params,
                   idx,
                   query_tokens,
                   batch,
                   batch_neighbors,
                   batch_distances,
                   cut_queries.data());
    }
    first = batch.last;
  }
  cut_queries.report(res);
}

/**
 * Validates the inputs, searches the queries batch by batch and reranks the finalists of every
 * query with the token vectors of `dataset`.
 *
 * The device finds the finalists of a batch and their bands. The host then scores the bands with
 * the token vectors while the device works on the next batch.
 */
template <typename T>
void search(raft::resources const& res,
            const search_params& params,
            const index& idx,
            raft::host_matrix_view<const T, int64_t, raft::row_major> dataset,
            raft::device_matrix_view<const T, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  const int64_t n_queries   = neighbors.extent(0);
  const int64_t k           = neighbors.extent(1);
  const int64_t dim         = query_tokens.extent(1);
  const int64_t n_finalists = params.n_finalists;
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "multi::ivf_rabitq::search(n_queries = %zu, n_query_tokens = %zu, k = %zu, n_finalists = %zu)",
    static_cast<size_t>(n_queries),
    static_cast<size_t>(query_tokens.extent(0)),
    static_cast<size_t>(k),
    static_cast<size_t>(n_finalists));

  RAFT_EXPECTS(dataset.extent(0) == idx.token_labels().extent(0) && dataset.extent(1) == dim,
               "the dataset must hold the token vectors the index was built from");
  RAFT_EXPECTS(n_finalists >= k && params.n_finalists <= params.n_shortlist,
               "n_finalists must be in [k, n_shortlist]");
  RAFT_EXPECTS(params.band_epsilon >= 0.0f, "band_epsilon must not be negative");
  RAFT_EXPECTS(params.max_band_size >= 1 && params.max_band_size <= kMaxBandSize,
               "max_band_size must be in [1, %d]",
               kMaxBandSize);
  const auto offsets =
    check_search_inputs(res, params, idx, query_tokens, query_offsets, neighbors, distances);
  if (n_queries == 0) { return; }

  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  cut_query_counter cut_queries(res, idx);
  const batch_planner planner(res, params, idx, offsets, true);
  // Starts the search of a batch; a batch without query tokens has no bands.
  const auto start = [&](const query_batch& batch) -> std::unique_ptr<device_bands> {
    if (batch.n_tokens() == 0) { return nullptr; }
    auto bands =
      std::make_unique<device_bands>(batch.n_queries(), batch.n_blocks(), params, stream, mr);
    search_batch(res,
                 params,
                 idx,
                 query_tokens,
                 batch,
                 raft::make_device_matrix_view<int64_t, int64_t>(
                   bands->finalists.data(), batch.n_queries(), n_finalists),
                 raft::make_device_matrix_view<float, int64_t>(
                   bands->estimates.data(), batch.n_queries(), n_finalists),
                 cut_queries.data(),
                 bands.get());
    return bands;
  };

  std::vector<int64_t> host_neighbors(n_queries * k, int64_t{-1});
  std::vector<float> host_distances(n_queries * k, kNoScore);
  host_band_arrays band_copy;
  std::vector<T> host_query_tokens;

  // The device searches a batch while the host reads and scores the bands of the previous one,
  // so the bands are copied on a stream of their own.
  rmm::cuda_stream band_stream;
  const cuda::stream_ref copy_stream = band_stream;
  auto batch                         = planner.batch(0);
  auto bands                         = start(batch);
  while (true) {
    uint64_t counters[kBandCounters] = {};
    if (bands != nullptr) {
      raft::copy(counters, bands->counters.data(), kBandCounters, stream);
      raft::resource::sync_stream(res);
    }
    const auto current       = std::move(batch);
    const auto current_bands = std::move(bands);
    if (current.last < n_queries) {
      batch = planner.batch(current.last);
      bands = start(batch);
    }
    if (current_bands != nullptr) {
      band_copy.copy_from(*current_bands, counters[kBandTokenCounter], copy_stream);
      host_query_tokens.resize(current.n_tokens() * dim);
      raft::copy(host_query_tokens.data(),
                 query_tokens.data_handle() + current.first_token * dim,
                 host_query_tokens.size(),
                 copy_stream);
      band_stream.synchronize();
      score_bands(dataset,
                  raft::make_host_matrix_view<const T, int64_t>(
                    host_query_tokens.data(), current.n_tokens(), dim),
                  raft::make_host_vector_view<const int64_t, int64_t>(current.query_offsets.data(),
                                                                      current.query_offsets.size()),
                  raft::make_host_vector_view<const int64_t, int64_t>(current.query_blocks.data(),
                                                                      current.query_blocks.size()),
                  band_copy.view(n_finalists),
                  raft::make_host_matrix_view<int64_t, int64_t>(
                    host_neighbors.data() + current.first * k, current.n_queries(), k),
                  raft::make_host_matrix_view<float, int64_t>(
                    host_distances.data() + current.first * k, current.n_queries(), k));
    }
    if (current.last == n_queries) { break; }
  }
  raft::copy(neighbors.data_handle(), host_neighbors.data(), host_neighbors.size(), stream);
  raft::copy(distances.data_handle(), host_distances.data(), host_distances.size(), stream);
  cut_queries.report(res);
  raft::resource::sync_stream(res);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
