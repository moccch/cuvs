/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_anchor_scores.cuh"
#include "../ann_utils.cuh"
#include "ivf_rabitq_test_utils.hpp"
#include "multi_vector_test_utils.hpp"

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/multi/ivf_rabitq.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct search_inputs {
  int64_t n_docs;
  // A dim that is not a multiple of 32 exercises the zero-padding of the rotation, one above 128
  // the further passes of the tensor-core products.
  uint32_t dim;
  uint32_t n_lists;
  uint32_t n_probes;
  uint32_t n_shortlist;
  uint32_t query_bits;
  // Queries of more than 32 tokens take several query blocks.
  int64_t max_query_len;
  // A value below the number of query tokens exercises the batching of the queries.
  int64_t max_query_tokens_per_batch;
  // The search probes every anchor and scores every document with the token codes, so it must
  // return the documents of the best estimates.
  bool exhaustive;
  double min_recall;
  // The queries are searched as half-precision token vectors.
  bool half_queries = false;
};

inline auto operator<<(std::ostream& os, const search_inputs& p) -> std::ostream&
{
  return os << "search_inputs {.n_docs = " << p.n_docs << ", .dim = " << p.dim
            << ", .n_lists = " << p.n_lists << ", .n_probes = " << p.n_probes
            << ", .n_shortlist = " << p.n_shortlist << ", .query_bits = " << p.query_bits
            << ", .max_query_len = " << p.max_query_len
            << ", .max_query_tokens_per_batch = " << p.max_query_tokens_per_batch
            << ", .exhaustive = " << p.exhaustive << ", .min_recall = " << p.min_recall
            << ", .half_queries = " << p.half_queries << "}";
}

class multi_ivf_rabitq_search_test : public ::testing::TestWithParam<search_inputs> {
 protected:
  void SetUp() override
  {
    ps_ = GetParam();
    // The documents and the queries share the topics: generate them as one dataset and split it.
    auto all = make_multi_vector_dataset(
      ps_.n_docs + kQueries, kMinLen, kMaxLen, ps_.dim, kTopics, kNoise, kSeed);
    const int64_t n_doc_tokens = all.offsets[ps_.n_docs];
    docs_.dim                  = ps_.dim;
    docs_.offsets.assign(all.offsets.begin(), all.offsets.begin() + ps_.n_docs + 1);
    docs_.tokens.assign(all.tokens.begin(), all.tokens.begin() + n_doc_tokens * ps_.dim);
    // One query without tokens before and one after the generated queries, which keep their first
    // `max_query_len` tokens.
    query_offsets_.assign(2, 0);
    for (int64_t q = 0; q < kQueries; q++) {
      const int64_t begin = all.offsets[ps_.n_docs + q];
      const int64_t len   = std::min(all.offsets[ps_.n_docs + q + 1] - begin, ps_.max_query_len);
      query_tokens_.insert(query_tokens_.end(),
                           all.tokens.begin() + begin * ps_.dim,
                           all.tokens.begin() + (begin + len) * ps_.dim);
      query_offsets_.push_back(query_offsets_.back() + len);
    }
    query_offsets_.push_back(query_offsets_.back());
    n_queries_ = static_cast<int64_t>(query_offsets_.size()) - 1;
    if (ps_.half_queries) {
      // The search sees the rounded values, so the reference must use them as well.
      half_query_tokens_.resize(query_tokens_.size());
      for (size_t i = 0; i < query_tokens_.size(); i++) {
        half_query_tokens_[i] = __float2half(query_tokens_[i]);
        query_tokens_[i]      = __half2float(half_query_tokens_[i]);
      }
      // The search with the dataset reads half-precision document tokens as well.
      half_doc_tokens_.resize(docs_.tokens.size());
      for (size_t i = 0; i < docs_.tokens.size(); i++) {
        half_doc_tokens_[i] = __float2half(docs_.tokens[i]);
        docs_.tokens[i]     = __half2float(half_doc_tokens_[i]);
      }
    }
  }

  auto build_index() -> index
  {
    auto stream    = raft::resource::get_cuda_stream(res_);
    auto d_tokens  = raft::make_device_matrix<float, int64_t>(res_, docs_.n_tokens(), ps_.dim);
    auto d_offsets = raft::make_device_vector<int64_t, int64_t>(res_, ps_.n_docs + 1);
    raft::copy(d_tokens.data_handle(), docs_.tokens.data(), docs_.tokens.size(), stream);
    raft::copy(d_offsets.data_handle(), docs_.offsets.data(), docs_.offsets.size(), stream);
    index_params params;
    params.n_lists = ps_.n_lists;
    return build(res_,
                 params,
                 raft::make_const_mdspan(d_tokens.view()),
                 raft::make_const_mdspan(d_offsets.view()));
  }

  auto make_search_params() const -> search_params
  {
    search_params params;
    params.n_probes                   = ps_.n_probes;
    params.n_shortlist                = ps_.n_shortlist;
    params.query_bits                 = ps_.query_bits;
    params.max_query_tokens_per_batch = ps_.max_query_tokens_per_batch;
    return params;
  }

  template <typename T>
  void run_search(const std::vector<T>& query_tokens,
                  const index& idx,
                  const search_params& params,
                  int64_t k,
                  std::vector<int64_t>& neighbors,
                  std::vector<float>& distances)
  {
    auto stream            = raft::resource::get_cuda_stream(res_);
    const int64_t n_tokens = static_cast<int64_t>(query_tokens.size()) / ps_.dim;
    auto d_tokens          = raft::make_device_matrix<T, int64_t>(res_, n_tokens, ps_.dim);
    auto d_offsets         = raft::make_device_vector<int64_t, int64_t>(res_, n_queries_ + 1);
    auto d_neighbors       = raft::make_device_matrix<int64_t, int64_t>(res_, n_queries_, k);
    auto d_distances       = raft::make_device_matrix<float, int64_t>(res_, n_queries_, k);
    raft::copy(d_tokens.data_handle(), query_tokens.data(), query_tokens.size(), stream);
    raft::copy(d_offsets.data_handle(), query_offsets_.data(), query_offsets_.size(), stream);
    search(res_,
           params,
           idx,
           raft::make_const_mdspan(d_tokens.view()),
           raft::make_const_mdspan(d_offsets.view()),
           d_neighbors.view(),
           d_distances.view());
    neighbors = to_host(res_, d_neighbors.view());
    distances = to_host(res_, d_distances.view());
  }

  void run_search(const index& idx,
                  const search_params& params,
                  int64_t k,
                  std::vector<int64_t>& neighbors,
                  std::vector<float>& distances)
  {
    ps_.half_queries ? run_search(half_query_tokens_, idx, params, k, neighbors, distances)
                     : run_search(query_tokens_, idx, params, k, neighbors, distances);
  }

  /** Searches with the first `n_dataset_tokens` token vectors of the documents as the dataset. */
  template <typename T>
  void run_search_with_dataset(const std::vector<T>& doc_tokens,
                               int64_t n_dataset_tokens,
                               const std::vector<T>& query_tokens,
                               const index& idx,
                               const search_params& params,
                               int64_t k,
                               std::vector<int64_t>& neighbors,
                               std::vector<float>& distances)
  {
    auto stream            = raft::resource::get_cuda_stream(res_);
    const int64_t n_tokens = static_cast<int64_t>(query_tokens.size()) / ps_.dim;
    auto d_tokens          = raft::make_device_matrix<T, int64_t>(res_, n_tokens, ps_.dim);
    auto d_offsets         = raft::make_device_vector<int64_t, int64_t>(res_, n_queries_ + 1);
    auto d_neighbors       = raft::make_device_matrix<int64_t, int64_t>(res_, n_queries_, k);
    auto d_distances       = raft::make_device_matrix<float, int64_t>(res_, n_queries_, k);
    raft::copy(d_tokens.data_handle(), query_tokens.data(), query_tokens.size(), stream);
    raft::copy(d_offsets.data_handle(), query_offsets_.data(), query_offsets_.size(), stream);
    search(
      res_,
      params,
      idx,
      raft::make_host_matrix_view<const T, int64_t>(doc_tokens.data(), n_dataset_tokens, ps_.dim),
      raft::make_const_mdspan(d_tokens.view()),
      raft::make_const_mdspan(d_offsets.view()),
      d_neighbors.view(),
      d_distances.view());
    neighbors = to_host(res_, d_neighbors.view());
    distances = to_host(res_, d_distances.view());
  }

  void run_search_with_dataset(const index& idx,
                               const search_params& params,
                               int64_t k,
                               std::vector<int64_t>& neighbors,
                               std::vector<float>& distances,
                               int64_t n_dataset_tokens = -1)
  {
    if (n_dataset_tokens < 0) { n_dataset_tokens = docs_.n_tokens(); }
    ps_.half_queries
      ? run_search_with_dataset(half_doc_tokens_,
                                n_dataset_tokens,
                                half_query_tokens_,
                                idx,
                                params,
                                k,
                                neighbors,
                                distances)
      : run_search_with_dataset(
          docs_.tokens, n_dataset_tokens, query_tokens_, idx, params, k, neighbors, distances);
  }

  /** Exact Chamfer similarity of every (query, document) pair [n_queries, n_docs]. */
  auto exact_scores() const -> std::vector<float>
  {
    const int64_t dim = ps_.dim;
    std::vector<float> out(n_queries_ * ps_.n_docs, 0.0f);
    for (int64_t q = 0; q < n_queries_; q++) {
      for (int64_t d = 0; d < ps_.n_docs; d++) {
        float sum = 0;
        for (int64_t i = query_offsets_[q]; i < query_offsets_[q + 1]; i++) {
          float best = -std::numeric_limits<float>::max();
          for (int64_t t = docs_.offsets[d]; t < docs_.offsets[d + 1]; t++) {
            float ip = 0;
            for (int64_t j = 0; j < dim; j++) {
              ip += query_tokens_[i * dim + j] * docs_.tokens[t * dim + j];
            }
            best = std::max(best, ip);
          }
          sum += best;
        }
        out[q * ps_.n_docs + d] = sum;
      }
    }
    return out;
  }

  /**
   * The similarity of every (query, document) pair as the search estimates it from the index
   * [n_queries, n_docs]: per query token the best, over the document's tokens, of the score of
   * the token's anchor plus the code estimate of the residual.
   */
  auto estimated_scores(const index& idx, const host_index& h) -> std::vector<float>
  {
    const int64_t dim        = ps_.dim;
    const int64_t padded_dim = idx.quantizer().encoder.padded_dim;
    const int64_t n_words    = idx.n_code_words();
    const int64_t n_tokens   = static_cast<int64_t>(query_tokens_.size()) / dim;

    // Rotate the query tokens like the index rotates the document tokens.
    auto stream = raft::resource::get_cuda_stream(res_);
    std::vector<float> padded(n_tokens * padded_dim, 0.0f);
    for (int64_t i = 0; i < n_tokens; i++) {
      std::copy_n(query_tokens_.data() + i * dim, dim, padded.data() + i * padded_dim);
    }
    auto d_padded  = raft::make_device_matrix<float, int64_t>(res_, n_tokens, padded_dim);
    auto d_rotated = raft::make_device_matrix<float, int64_t>(res_, n_tokens, padded_dim);
    raft::copy(d_padded.data_handle(), padded.data(), padded.size(), stream);
    cuvs::preprocessing::quantize::rabitq::rotate(
      res_, idx.quantizer().rotator, raft::make_const_mdspan(d_padded.view()), d_rotated.view());
    auto rotated = to_host(res_, d_rotated.view());

    // Quantize every rotated query token to `query_bits` bits per coordinate.
    const uint32_t max_level = (1u << ps_.query_bits) - 1u;
    std::vector<uint32_t> levels(n_tokens * padded_dim);
    std::vector<float> lo(n_tokens), width(n_tokens), half_sum(n_tokens);
    for (int64_t i = 0; i < n_tokens; i++) {
      const float* x = rotated.data() + i * padded_dim;
      float hi       = -std::numeric_limits<float>::max();
      float sum      = 0;
      lo[i]          = std::numeric_limits<float>::max();
      for (int64_t j = 0; j < padded_dim; j++) {
        lo[i] = std::min(lo[i], x[j]);
        hi    = std::max(hi, x[j]);
        sum += x[j];
      }
      width[i]              = (hi - lo[i]) / static_cast<float>(max_level);
      half_sum[i]           = 0.5f * sum;
      const float inv_width = width[i] > 0.0f ? 1.0f / width[i] : 0.0f;
      for (int64_t j = 0; j < padded_dim; j++) {
        levels[i * padded_dim + j] =
          std::min(max_level, static_cast<uint32_t>((x[j] - lo[i]) * inv_width + 0.5f));
      }
    }

    // Score of every (query token, anchor) pair.
    std::vector<float> anchor_scores(n_tokens * ps_.n_lists);
    for (int64_t i = 0; i < n_tokens; i++) {
      for (uint32_t c = 0; c < ps_.n_lists; c++) {
        float ip = 0;
        for (int64_t j = 0; j < dim; j++) {
          ip += query_tokens_[i * dim + j] * h.centers[c * dim + j];
        }
        anchor_scores[i * ps_.n_lists + c] = ip;
      }
    }

    std::vector<float> out(n_queries_ * ps_.n_docs, -std::numeric_limits<float>::max());
    for (int64_t q = 0; q < n_queries_; q++) {
      if (query_offsets_[q] == query_offsets_[q + 1]) { continue; }
      for (int64_t d = 0; d < ps_.n_docs; d++) {
        if (docs_.offsets[d] == docs_.offsets[d + 1]) { continue; }
        float sum = 0;
        for (int64_t i = query_offsets_[q]; i < query_offsets_[q + 1]; i++) {
          float best = -std::numeric_limits<float>::max();
          for (int64_t t = docs_.offsets[d]; t < docs_.offsets[d + 1]; t++) {
            uint32_t ones     = 0;
            uint32_t weighted = 0;
            for (int64_t j = 0; j < padded_dim; j++) {
              if ((h.token_codes[t * n_words + j / 32] >> (j % 32)) & 1u) {
                ones++;
                weighted += levels[i * padded_dim + j];
              }
            }
            const float at_set_bits =
              lo[i] * static_cast<float>(ones) + width[i] * static_cast<float>(weighted);
            best = std::max(best,
                            anchor_scores[i * ps_.n_lists + h.token_labels[t]] +
                              h.token_scales[t] * (at_set_bits - half_sum[i]));
          }
          sum += best;
        }
        out[q * ps_.n_docs + d] = sum;
      }
    }
    return out;
  }

  void run()
  {
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto idx = build_index();
    host_index h(res_, idx);
    std::vector<int64_t> neighbors;
    std::vector<float> distances;
    const auto params = make_search_params();
    run_search(idx, params, kK, neighbors, distances);

    const auto estimates = estimated_scores(idx, h);
    const auto exact     = exact_scores();
    // Neighbors of the queries with tokens: by the exact similarity and as returned.
    std::vector<int64_t> expected_ids;
    std::vector<int64_t> actual_ids;
    for (int64_t q = 0; q < n_queries_; q++) {
      const int64_t* row_ids = neighbors.data() + q * kK;
      const float* row_dists = distances.data() + q * kK;
      const int64_t q_len    = query_offsets_[q + 1] - query_offsets_[q];
      if (q_len == 0) {
        // A query without tokens has no neighbors.
        for (int64_t j = 0; j < kK; j++) {
          EXPECT_EQ(row_ids[j], -1) << "query " << q << " column " << j;
        }
        continue;
      }
      // The error of the estimate on the device against the host grows with the query length.
      const float tolerance = kTolerancePerToken * static_cast<float>(q_len);
      for (int64_t j = 0; j < kK; j++) {
        ASSERT_GE(row_ids[j], 0) << "query " << q << " column " << j;
        ASSERT_LT(row_ids[j], ps_.n_docs) << "query " << q << " column " << j;
        if (j > 0) { EXPECT_GE(row_dists[j - 1], row_dists[j]) << "query " << q; }
        // The reported distance is the estimate of the reported document.
        EXPECT_NEAR(row_dists[j], estimates[q * ps_.n_docs + row_ids[j]], tolerance)
          << "query " << q << " column " << j << " document " << row_ids[j];
      }

      // Rank all documents of this query on the host.
      std::vector<int64_t> order(ps_.n_docs);
      for (int64_t d = 0; d < ps_.n_docs; d++) {
        order[d] = d;
      }
      if (ps_.exhaustive) {
        std::partial_sort(order.begin(), order.begin() + kK, order.end(), [&](auto a, auto b) {
          return estimates[q * ps_.n_docs + a] > estimates[q * ps_.n_docs + b];
        });
        for (int64_t j = 0; j < kK; j++) {
          EXPECT_NEAR(row_dists[j], estimates[q * ps_.n_docs + order[j]], tolerance)
            << "query " << q << " column " << j;
        }
      }
      std::partial_sort(order.begin(), order.begin() + kK, order.end(), [&](auto a, auto b) {
        return exact[q * ps_.n_docs + a] > exact[q * ps_.n_docs + b];
      });
      expected_ids.insert(expected_ids.end(), order.begin(), order.begin() + kK);
      actual_ids.insert(actual_ids.end(), row_ids, row_ids + kK);
    }
    // Recall against the exact Chamfer similarity; the returned documents must also be unique.
    ASSERT_TRUE(cuvs::neighbors::eval_recall(
      expected_ids, actual_ids, expected_ids.size() / kK, kK, kRecallEps, ps_.min_recall));
  }

  /**
   * The search with the dataset: the finalists are the neighbors of the search without it, and
   * their order follows the inner products of the query tokens with the tokens of their bands.
   */
  void run_with_dataset()
  {
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto idx           = build_index();
    const auto exact   = exact_scores();
    auto params        = make_search_params();
    params.n_finalists = std::min<uint32_t>(kFinalists, ps_.n_shortlist);
    std::vector<int64_t> finalists;
    std::vector<float> estimates;
    run_search(idx, params, params.n_finalists, finalists, estimates);

    // Bands of every token of a finalist: the exact similarities of the finalists.
    params.band_epsilon  = 1e6f;
    params.max_band_size = 255;
    std::vector<int64_t> full_neighbors;
    std::vector<float> full_distances;
    run_search_with_dataset(idx, params, kK, full_neighbors, full_distances);
    std::vector<int64_t> full_ids;
    for (int64_t q = 0; q < n_queries_; q++) {
      const int64_t* row_ids = full_neighbors.data() + q * kK;
      const float* row_dists = full_distances.data() + q * kK;
      if (query_offsets_[q] == query_offsets_[q + 1]) {
        for (int64_t j = 0; j < kK; j++) {
          EXPECT_EQ(row_ids[j], -1) << "query " << q << " column " << j;
        }
        continue;
      }
      const float* query_exact = exact.data() + q * ps_.n_docs;
      std::vector<int64_t> order(finalists.begin() + q * params.n_finalists,
                                 finalists.begin() + (q + 1) * params.n_finalists);
      std::sort(order.begin(), order.end(), [query_exact](auto a, auto b) {
        return query_exact[a] > query_exact[b];
      });
      for (int64_t j = 0; j < kK; j++) {
        ASSERT_TRUE(std::find(order.begin(), order.end(), row_ids[j]) != order.end())
          << "query " << q << " column " << j << " document " << row_ids[j];
        const float tolerance = kExactTolerance * (1.0f + std::abs(query_exact[row_ids[j]]));
        EXPECT_NEAR(row_dists[j], query_exact[row_ids[j]], tolerance)
          << "query " << q << " column " << j << " document " << row_ids[j];
        EXPECT_NEAR(row_dists[j], query_exact[order[j]], tolerance)
          << "query " << q << " column " << j;
      }
      full_ids.insert(full_ids.end(), row_ids, row_ids + kK);
    }

    // Narrow bands: a band may miss the best match of a query token, which lowers the similarity
    // of its document.
    const auto run_bands = [&](float epsilon, uint32_t max_band_size, double min_recall) {
      params.band_epsilon  = epsilon;
      params.max_band_size = max_band_size;
      std::vector<int64_t> neighbors;
      std::vector<float> distances;
      run_search_with_dataset(idx, params, kK, neighbors, distances);
      std::vector<int64_t> ids;
      for (int64_t q = 0; q < n_queries_; q++) {
        if (query_offsets_[q] == query_offsets_[q + 1]) { continue; }
        for (int64_t j = 0; j < kK; j++) {
          const int64_t doc = neighbors[q * kK + j];
          ASSERT_GE(doc, 0) << "query " << q << " column " << j;
          ASSERT_LT(doc, ps_.n_docs) << "query " << q << " column " << j;
          const float similarity = exact[q * ps_.n_docs + doc];
          EXPECT_LE(distances[q * kK + j],
                    similarity + kExactTolerance * (1.0f + std::abs(similarity)))
            << "query " << q << " column " << j << " document " << doc;
          if (j > 0) { EXPECT_GE(distances[q * kK + j - 1], distances[q * kK + j]); }
          ids.push_back(doc);
        }
      }
      ASSERT_TRUE(cuvs::neighbors::eval_recall(
        full_ids, ids, full_ids.size() / kK, kK, kRecallEps, min_recall));
    };
    // The bands allow for the error of the codes of the documents, not for the one of query
    // tokens of a few bits.
    run_bands(search_params{}.band_epsilon,
              search_params{}.max_band_size,
              ps_.query_bits >= 4 ? kMinBandRecall : kMinCoarseBandRecall);
    run_bands(0.0f, 1, kMinLeaderRecall);
  }

  void run_invalid_dataset_inputs()
  {
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto idx = build_index();
    std::vector<int64_t> neighbors;
    std::vector<float> distances;

    auto params        = make_search_params();
    params.n_finalists = kK - 1;
    EXPECT_THROW(run_search_with_dataset(idx, params, kK, neighbors, distances), raft::logic_error);
    params.n_finalists = ps_.n_shortlist + 1;
    EXPECT_THROW(run_search_with_dataset(idx, params, kK, neighbors, distances), raft::logic_error);

    params               = make_search_params();
    params.max_band_size = 0;
    EXPECT_THROW(run_search_with_dataset(idx, params, kK, neighbors, distances), raft::logic_error);
    params.max_band_size = 256;
    EXPECT_THROW(run_search_with_dataset(idx, params, kK, neighbors, distances), raft::logic_error);

    params              = make_search_params();
    params.band_epsilon = -1.0f;
    EXPECT_THROW(run_search_with_dataset(idx, params, kK, neighbors, distances), raft::logic_error);

    // A dataset that is not the one of the index.
    params = make_search_params();
    EXPECT_THROW(
      run_search_with_dataset(idx, params, kK, neighbors, distances, docs_.n_tokens() - 1),
      raft::logic_error);
  }

  void run_invalid_inputs()
  {
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto idx = build_index();
    std::vector<int64_t> neighbors;
    std::vector<float> distances;

    auto params     = make_search_params();
    params.n_probes = 0;
    EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);
    params.n_probes = ps_.n_lists + 1;
    EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);

    params             = make_search_params();
    params.n_shortlist = kK - 1;
    EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);

    params            = make_search_params();
    params.query_bits = 0;
    EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);
    params.query_bits = 9;
    EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);

    params = make_search_params();
    std::swap(query_offsets_[2], query_offsets_[3]);
    if (!std::is_sorted(query_offsets_.begin(), query_offsets_.end())) {
      EXPECT_THROW(run_search(idx, params, kK, neighbors, distances), raft::logic_error);
    }
    std::swap(query_offsets_[2], query_offsets_[3]);

    index empty(res_);
    EXPECT_THROW(run_search(empty, params, kK, neighbors, distances), raft::logic_error);
  }

  static constexpr int64_t kQueries = 24;
  // Queries and documents of 1 to 40 tokens: more than 32 tokens need a second pass of a warp.
  static constexpr int64_t kMinLen = 1;
  static constexpr int64_t kMaxLen = 40;
  static constexpr int64_t kTopics = 96;
  static constexpr float kNoise    = 0.05f;
  static constexpr uint64_t kSeed  = 4321;
  static constexpr int64_t kK      = 10;
  // The search rounds the scores of the anchors to 8 bits.
  static constexpr float kTolerancePerToken = 1e-2f;
  static constexpr double kRecallEps        = 0.001;
  static constexpr uint32_t kFinalists      = 30;
  // The inner products of the search with the dataset against the ones of the host.
  static constexpr float kExactTolerance = 1e-4f;
  // Neighbors of the bands of the default parameters, and of bands of one token, among the
  // neighbors of bands that hold every token.
  static constexpr double kMinBandRecall       = 0.95;
  static constexpr double kMinCoarseBandRecall = 0.75;
  static constexpr double kMinLeaderRecall     = 0.5;

  raft::resources res_;
  search_inputs ps_;
  multi_vector_dataset docs_;
  std::vector<float> query_tokens_;
  std::vector<half> half_query_tokens_;
  std::vector<half> half_doc_tokens_;
  std::vector<int64_t> query_offsets_;
  int64_t n_queries_ = 0;
};

inline auto search_test_inputs() -> std::vector<search_inputs>
{
  return {
    // every anchor probed and every document scored with its codes
    {600, 64, 32, 32, 600, 4, 40, int64_t{1} << 14, true, 0.66},
    // the same with batches of a few queries, one bit per query coordinate
    {600, 100, 32, 32, 600, 1, 40, 96, true, 0.48},
    // a few probes and a shortlist
    {1500, 128, 64, 4, 200, 4, 40, int64_t{1} << 14, false, 0.72},
    // a few probes and a shortlist, one query per batch, 8 bits per query coordinate
    {1500, 96, 64, 4, 200, 8, 40, 1, false, 0.73},
    // queries of one block: every anchor probed and every document scored with its codes
    {600, 64, 8, 8, 600, 4, 32, int64_t{1} << 14, true, 0.60},
    // queries of one block: a few probes and a shortlist, a dim that is not a multiple of 32
    {1500, 100, 64, 4, 200, 4, 32, int64_t{1} << 14, false, 0.74},
    // more anchors than the sampling stride, batches of a few queries
    {4000, 128, 1200, 2, 128, 8, 20, 64, false, 0.86},
    // more than 128 dimensions: every anchor probed and every document scored with its codes
    {600, 200, 32, 32, 600, 4, 40, int64_t{1} << 14, true, 0.66},
    // more than 128 dimensions: a few probes and a shortlist, batches of a few queries
    {1500, 300, 64, 4, 200, 4, 40, 96, false, 0.70},
    // half-precision queries: a few probes and a shortlist
    {1500, 128, 64, 4, 200, 4, 40, int64_t{1} << 14, false, 0.72, true},
    // half-precision queries: a dim that is not a multiple of 32, batches of a few queries
    {1500, 100, 64, 4, 200, 4, 32, 96, false, 0.70, true},
  };
}

TEST_P(multi_ivf_rabitq_search_test, search) { run(); }
INSTANTIATE_TEST_SUITE_P(MultiIvfRabitq,
                         multi_ivf_rabitq_search_test,
                         ::testing::ValuesIn(search_test_inputs()));

TEST_P(multi_ivf_rabitq_search_test, search_with_dataset) { run_with_dataset(); }

class multi_ivf_rabitq_search_invalid_test : public multi_ivf_rabitq_search_test {};
TEST_P(multi_ivf_rabitq_search_invalid_test, invalid_inputs) { run_invalid_inputs(); }
TEST_P(multi_ivf_rabitq_search_invalid_test, invalid_dataset_inputs)
{
  run_invalid_dataset_inputs();
}
INSTANTIATE_TEST_SUITE_P(MultiIvfRabitq,
                         multi_ivf_rabitq_search_invalid_test,
                         ::testing::Values(search_inputs{
                           200, 32, 16, 4, 50, 4, 40, int64_t{1} << 14, false, 0.0}));

/**
 * A query whose lists hold more documents than the candidates of a query keeps the documents of
 * the smallest ids.
 */
TEST(MultiIvfRabitqSearch, candidate_limit)
{
  if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
  raft::resources res;
  constexpr int64_t kCandidateLimit = int64_t{1} << 17;
  constexpr int64_t kDocs           = kCandidateLimit + 1000;  // documents of one token
  constexpr int64_t kDim            = 32;
  constexpr int64_t kQueries        = 4;
  constexpr int64_t kK              = 10;
  const auto docs                   = make_multi_vector_dataset(kDocs, 1, 1, kDim, 16, 0.3f, 1234);

  index_params build_params;
  build_params.n_lists = 16;
  const auto idx       = build(
    res,
    build_params,
    raft::make_host_matrix_view<const float, int64_t>(docs.tokens.data(), docs.n_tokens(), kDim),
    raft::make_host_vector_view<const int64_t, int64_t>(docs.offsets.data(),
                                                        static_cast<int64_t>(docs.offsets.size())));

  // The queries are the last documents, which are past the limit, and probe every list.
  auto stream        = raft::resource::get_cuda_stream(res);
  auto query_tokens  = raft::make_device_matrix<float, int64_t>(res, kQueries, kDim);
  auto query_offsets = raft::make_device_vector<int64_t, int64_t>(res, kQueries + 1);
  auto neighbors     = raft::make_device_matrix<int64_t, int64_t>(res, kQueries, kK);
  auto distances     = raft::make_device_matrix<float, int64_t>(res, kQueries, kK);
  const std::vector<int64_t> offsets = {0, 1, 2, 3, 4};
  raft::copy(query_tokens.data_handle(),
             docs.tokens.data() + (kDocs - kQueries) * kDim,
             kQueries * kDim,
             stream);
  raft::copy(query_offsets.data_handle(), offsets.data(), offsets.size(), stream);
  search_params params;
  params.n_probes = build_params.n_lists;
  search(res,
         params,
         idx,
         raft::make_const_mdspan(query_tokens.view()),
         raft::make_const_mdspan(query_offsets.view()),
         neighbors.view(),
         distances.view());

  for (const int64_t neighbor : to_host(res, neighbors.view())) {
    ASSERT_GE(neighbor, 0);
    ASSERT_LT(neighbor, kCandidateLimit);
  }
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
