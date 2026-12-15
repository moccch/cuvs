/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "multi_vector_test_utils.hpp"

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/multi/refine.hpp>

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
#include <random>
#include <vector>

namespace cuvs::neighbors::multi {

struct refine_inputs {
  // A dim that is not a multiple of 16 exercises the loop bounds and the padding of the host path.
  uint32_t dim;
  int64_t n_candidates;
  bool half_input;
};

inline auto operator<<(std::ostream& os, const refine_inputs& p) -> std::ostream&
{
  return os << "refine_inputs {.dim = " << p.dim << ", .n_candidates = " << p.n_candidates
            << ", .half_input = " << p.half_input << "}";
}

class multi_refine_test : public ::testing::TestWithParam<refine_inputs> {
 protected:
  void SetUp() override
  {
    ps_ = GetParam();
    // The documents and the queries share the topics: generate them as one dataset and split it.
    auto all = make_multi_vector_dataset(
      kDocs + kQueries, kMinLen, kMaxLen, ps_.dim, kTopics, kNoise, kSeed);
    const int64_t n_doc_tokens = all.offsets[kDocs];
    doc_offsets_.assign(all.offsets.begin(), all.offsets.begin() + kDocs + 1);
    doc_tokens_.assign(all.tokens.begin(), all.tokens.begin() + n_doc_tokens * ps_.dim);
    query_tokens_.assign(all.tokens.begin() + n_doc_tokens * ps_.dim, all.tokens.end());
    for (int64_t q = 0; q <= kQueries; q++) {
      query_offsets_.push_back(all.offsets[kDocs + q] - n_doc_tokens);
    }
    if (ps_.half_input) {
      // The refinement sees the rounded values, so the reference must use them as well.
      const auto round = [](std::vector<float>& values, std::vector<half>& rounded) {
        rounded.resize(values.size());
        for (size_t i = 0; i < values.size(); i++) {
          rounded[i] = __float2half(values[i]);
          values[i]  = __half2float(rounded[i]);
        }
      };
      round(doc_tokens_, half_tokens_);
      round(query_tokens_, half_query_tokens_);
    }

    // Distinct random candidates per query; the last slot of every other query is empty.
    std::mt19937_64 gen(kSeed);
    std::vector<int64_t> docs(kDocs);
    candidates_.resize(kQueries * ps_.n_candidates);
    for (int64_t q = 0; q < kQueries; q++) {
      for (int64_t d = 0; d < kDocs; d++) {
        docs[d] = d;
      }
      std::shuffle(docs.begin(), docs.end(), gen);
      std::copy_n(docs.begin(), ps_.n_candidates, candidates_.begin() + q * ps_.n_candidates);
      if (q % 2 == 1) { candidates_[(q + 1) * ps_.n_candidates - 1] = -1; }
    }
  }

  auto exact_score(int64_t q, int64_t d) const -> float
  {
    const int64_t dim = ps_.dim;
    float sum         = 0;
    for (int64_t i = query_offsets_[q]; i < query_offsets_[q + 1]; i++) {
      float best = -std::numeric_limits<float>::max();
      for (int64_t t = doc_offsets_[d]; t < doc_offsets_[d + 1]; t++) {
        float ip = 0;
        for (int64_t j = 0; j < dim; j++) {
          ip += query_tokens_[i * dim + j] * doc_tokens_[t * dim + j];
        }
        best = std::max(best, ip);
      }
      sum += best;
    }
    return sum;
  }

  template <typename T>
  void run_refine_device(const std::vector<T>& tokens,
                         const std::vector<T>& queries,
                         int64_t k,
                         std::vector<int64_t>& neighbors,
                         std::vector<float>& distances)
  {
    auto stream             = raft::resource::get_cuda_stream(res_);
    const int64_t dim       = ps_.dim;
    const int64_t n_tokens  = static_cast<int64_t>(tokens.size()) / dim;
    const int64_t n_qtokens = static_cast<int64_t>(queries.size()) / dim;
    auto d_tokens           = raft::make_device_matrix<T, int64_t>(res_, n_tokens, dim);
    auto d_doc_offsets      = raft::make_device_vector<int64_t, int64_t>(res_, kDocs + 1);
    auto d_queries          = raft::make_device_matrix<T, int64_t>(res_, n_qtokens, dim);
    auto d_query_offsets =
      raft::make_device_vector<int64_t, int64_t>(res_, static_cast<int64_t>(query_offsets_.size()));
    auto d_candidates =
      raft::make_device_matrix<int64_t, int64_t>(res_, kQueries, ps_.n_candidates);
    auto d_neighbors = raft::make_device_matrix<int64_t, int64_t>(res_, kQueries, k);
    auto d_distances = raft::make_device_matrix<float, int64_t>(res_, kQueries, k);
    raft::copy(d_tokens.data_handle(), tokens.data(), tokens.size(), stream);
    raft::copy(d_doc_offsets.data_handle(), doc_offsets_.data(), doc_offsets_.size(), stream);
    raft::copy(d_queries.data_handle(), queries.data(), queries.size(), stream);
    raft::copy(d_query_offsets.data_handle(), query_offsets_.data(), query_offsets_.size(), stream);
    raft::copy(d_candidates.data_handle(), candidates_.data(), candidates_.size(), stream);
    refine(res_,
           raft::make_const_mdspan(d_tokens.view()),
           raft::make_const_mdspan(d_doc_offsets.view()),
           raft::make_const_mdspan(d_queries.view()),
           raft::make_const_mdspan(d_query_offsets.view()),
           raft::make_const_mdspan(d_candidates.view()),
           d_neighbors.view(),
           d_distances.view());
    neighbors.resize(kQueries * k);
    distances.resize(kQueries * k);
    raft::copy(neighbors.data(), d_neighbors.data_handle(), neighbors.size(), stream);
    raft::copy(distances.data(), d_distances.data_handle(), distances.size(), stream);
    raft::resource::sync_stream(res_);
  }

  template <typename T>
  void run_refine_host(const std::vector<T>& tokens,
                       const std::vector<T>& queries,
                       int64_t k,
                       std::vector<int64_t>& neighbors,
                       std::vector<float>& distances)
  {
    const int64_t dim = ps_.dim;
    neighbors.resize(kQueries * k);
    distances.resize(kQueries * k);
    refine(res_,
           raft::make_host_matrix_view<const T, int64_t>(
             tokens.data(), static_cast<int64_t>(tokens.size()) / dim, dim),
           raft::make_host_vector_view<const int64_t, int64_t>(doc_offsets_.data(), kDocs + 1),
           raft::make_host_matrix_view<const T, int64_t>(
             queries.data(), static_cast<int64_t>(queries.size()) / dim, dim),
           raft::make_host_vector_view<const int64_t, int64_t>(
             query_offsets_.data(), static_cast<int64_t>(query_offsets_.size())),
           raft::make_host_matrix_view<const int64_t, int64_t>(
             candidates_.data(), kQueries, ps_.n_candidates),
           raft::make_host_matrix_view<int64_t, int64_t>(neighbors.data(), kQueries, k),
           raft::make_host_matrix_view<float, int64_t>(distances.data(), kQueries, k));
  }

  void run_refine(bool host,
                  int64_t k,
                  std::vector<int64_t>& neighbors,
                  std::vector<float>& distances)
  {
    if (host) {
      ps_.half_input ? run_refine_host(half_tokens_, half_query_tokens_, k, neighbors, distances)
                     : run_refine_host(doc_tokens_, query_tokens_, k, neighbors, distances);
    } else {
      ps_.half_input ? run_refine_device(half_tokens_, half_query_tokens_, k, neighbors, distances)
                     : run_refine_device(doc_tokens_, query_tokens_, k, neighbors, distances);
    }
  }

  void run()
  {
    for (const bool host : {false, true}) {
      SCOPED_TRACE(host ? "host" : "device");
      std::vector<int64_t> neighbors;
      std::vector<float> distances;
      run_refine(host, kK, neighbors, distances);

      for (int64_t q = 0; q < kQueries; q++) {
        // Rank the candidates of this query on the host.
        std::vector<float> expected;
        for (int64_t j = 0; j < ps_.n_candidates; j++) {
          const int64_t d = candidates_[q * ps_.n_candidates + j];
          if (d >= 0) { expected.push_back(exact_score(q, d)); }
        }
        std::sort(expected.begin(), expected.end(), std::greater<>());
        const float tolerance =
          kTolerancePerToken * static_cast<float>(query_offsets_[q + 1] - query_offsets_[q]);
        for (int64_t j = 0; j < kK; j++) {
          const int64_t d = neighbors[q * kK + j];
          if (j >= static_cast<int64_t>(expected.size())) {
            EXPECT_EQ(d, -1) << "query " << q << " column " << j;
            continue;
          }
          ASSERT_GE(d, 0) << "query " << q << " column " << j;
          ASSERT_LT(d, kDocs) << "query " << q << " column " << j;
          EXPECT_NEAR(distances[q * kK + j], expected[j], tolerance)
            << "query " << q << " column " << j;
          EXPECT_NEAR(distances[q * kK + j], exact_score(q, d), tolerance)
            << "query " << q << " column " << j << " document " << d;
        }
      }
    }
  }

  void run_invalid_inputs()
  {
    for (const bool host : {false, true}) {
      SCOPED_TRACE(host ? "host" : "device");
      std::vector<int64_t> neighbors;
      std::vector<float> distances;
      EXPECT_THROW(run_refine(host, ps_.n_candidates + 1, neighbors, distances), raft::logic_error);
      const auto query_offsets = query_offsets_;
      query_offsets_.pop_back();
      EXPECT_THROW(run_refine(host, kK, neighbors, distances), raft::logic_error);
      query_offsets_ = query_offsets;

      // Offsets that do not describe the token matrices.
      query_offsets_.back() += 1;
      EXPECT_THROW(run_refine(host, kK, neighbors, distances), raft::logic_error);
      query_offsets_    = query_offsets;
      query_offsets_[1] = query_offsets_.back() + 1;
      EXPECT_THROW(run_refine(host, kK, neighbors, distances), raft::logic_error);
      query_offsets_         = query_offsets;
      const auto doc_offsets = doc_offsets_;
      doc_offsets_.back() += 1;
      EXPECT_THROW(run_refine(host, kK, neighbors, distances), raft::logic_error);
      doc_offsets_         = doc_offsets;
      doc_offsets_.front() = 1;
      EXPECT_THROW(run_refine(host, kK, neighbors, distances), raft::logic_error);
      doc_offsets_ = doc_offsets;
    }
  }

  static constexpr int64_t kDocs    = 300;
  static constexpr int64_t kQueries = 12;
  // Queries and documents of 1 to 40 tokens: more than 32 tokens need a second pass of a warp,
  // and the host path takes the query tokens four at a time.
  static constexpr int64_t kMinLen          = 1;
  static constexpr int64_t kMaxLen          = 40;
  static constexpr int64_t kTopics          = 32;
  static constexpr float kNoise             = 0.05f;
  static constexpr uint64_t kSeed           = 99;
  static constexpr int64_t kK               = 10;
  static constexpr float kTolerancePerToken = 1e-4f;

  raft::resources res_;
  refine_inputs ps_;
  std::vector<float> doc_tokens_;
  std::vector<half> half_tokens_;
  std::vector<int64_t> doc_offsets_;
  std::vector<float> query_tokens_;
  std::vector<half> half_query_tokens_;
  std::vector<int64_t> query_offsets_;
  std::vector<int64_t> candidates_;
};

TEST_P(multi_refine_test, refine) { run(); }
INSTANTIATE_TEST_SUITE_P(MultiRefine,
                         multi_refine_test,
                         ::testing::Values(refine_inputs{64, 40, false},
                                           refine_inputs{100, 40, true},
                                           refine_inputs{36, 12, false},
                                           refine_inputs{64, 12, true},
                                           // every candidate is returned, one slot is empty
                                           refine_inputs{48, 10, false}));

class multi_refine_invalid_test : public multi_refine_test {};
TEST_P(multi_refine_invalid_test, invalid_inputs) { run_invalid_inputs(); }
INSTANTIATE_TEST_SUITE_P(MultiRefine,
                         multi_refine_invalid_test,
                         ::testing::Values(refine_inputs{32, 20, false}));

}  // namespace cuvs::neighbors::multi
