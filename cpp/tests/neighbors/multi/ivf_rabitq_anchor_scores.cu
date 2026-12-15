/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_anchor_scores.cuh"
#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_quantize.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <ostream>
#include <random>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct anchor_scores_inputs {
  // Not a multiple of the anchor tile: the padding rows must stay unmarked.
  int64_t n_anchors;
  // An odd number leaves one warp with a single query.
  int64_t n_queries;
  bool mark;
  // Chunks of a row: more than one makes the kernel load its token operands per piece.
  int64_t n_chunks = 1;
};

inline auto operator<<(std::ostream& os, const anchor_scores_inputs& p) -> std::ostream&
{
  return os << "anchor_scores_inputs {.n_anchors = " << p.n_anchors
            << ", .n_queries = " << p.n_queries << ", .mark = " << p.mark
            << ", .n_chunks = " << p.n_chunks << "}";
}

class anchor_scores_test : public ::testing::TestWithParam<anchor_scores_inputs> {
 protected:
  void run()
  {
    const auto ps = GetParam();
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto stream = raft::resource::get_cuda_stream(res_);

    const int64_t n_rows  = raft::round_up_safe<int64_t>(ps.n_anchors, 32);
    const int64_t n_words = n_rows / 32;
    const int64_t block   = detail::kQueryBlockTokens;
    const int64_t dim     = ps.n_chunks * detail::kScoreDimChunk;
    std::mt19937 gen(1234);
    std::uniform_int_distribution<int> anchor_values(-127, 127);
    // Small token values keep the Euclidean norm of a token row below the bound of the kernel.
    const int max_token_value = ps.n_chunks == 1 ? 20 : 10;
    std::uniform_int_distribution<int> token_values(-max_token_value, max_token_value);
    std::uniform_int_distribution<int> threshold_values(-10, 40);

    std::vector<int8_t> anchors(n_rows * dim, 0);
    double max_norm = 0;
    for (int64_t a = 0; a < ps.n_anchors; a++) {
      double norm = 0;
      for (int64_t j = 0; j < dim; j++) {
        const int v          = anchor_values(gen);
        anchors[a * dim + j] = static_cast<int8_t>(v);
        norm += v * v;
      }
      max_norm = std::max(max_norm, std::sqrt(norm));
    }
    std::vector<int8_t> tokens(ps.n_queries * block * dim);
    for (auto& v : tokens) {
      v = static_cast<int8_t>(token_values(gen));
    }
    std::vector<int8_t> thresholds(ps.n_queries * block);
    for (auto& v : thresholds) {
      v = static_cast<int8_t>(threshold_values(gen));
    }
    const int32_t multiplier = detail::score_multiplier(max_norm);

    auto d_anchors    = raft::make_device_vector<int8_t, int64_t>(res_, anchors.size());
    auto d_tokens     = raft::make_device_vector<int8_t, int64_t>(res_, tokens.size());
    auto d_thresholds = raft::make_device_vector<int8_t, int64_t>(res_, thresholds.size());
    auto d_scores = raft::make_device_vector<int8_t, int64_t>(res_, ps.n_queries * n_rows * block);
    auto d_marks  = raft::make_device_vector<uint32_t, int64_t>(res_, ps.n_queries * n_words);
    raft::update_device(d_anchors.data_handle(), anchors.data(), anchors.size(), stream);
    raft::update_device(d_tokens.data_handle(), tokens.data(), tokens.size(), stream);
    raft::update_device(d_thresholds.data_handle(), thresholds.data(), thresholds.size(), stream);

    detail::compute_anchor_scores(res_,
                                  d_anchors.data_handle(),
                                  ps.n_anchors,
                                  n_rows,
                                  dim,
                                  d_tokens.data_handle(),
                                  ps.n_queries,
                                  multiplier,
                                  ps.mark ? d_thresholds.data_handle() : nullptr,
                                  d_scores.data_handle(),
                                  d_marks.data_handle());

    std::vector<int8_t> scores(d_scores.size());
    std::vector<uint32_t> marks(d_marks.size());
    raft::update_host(scores.data(), d_scores.data_handle(), scores.size(), stream);
    if (ps.mark) { raft::update_host(marks.data(), d_marks.data_handle(), marks.size(), stream); }
    raft::resource::sync_stream(res_);

    int64_t n_wrong_scores = 0;
    int64_t n_wrong_marks  = 0;
    for (int64_t q = 0; q < ps.n_queries; q++) {
      for (int64_t a = 0; a < n_rows; a++) {
        bool reached = false;
        for (int64_t t = 0; t < block; t++) {
          int64_t dot = 0;
          for (int64_t j = 0; j < dim; j++) {
            dot += static_cast<int64_t>(anchors[a * dim + j]) * tokens[(q * block + t) * dim + j];
          }
          const auto expected = static_cast<int8_t>(
            (dot * multiplier + (int64_t{1} << (detail::kScoreShift - 1))) >> detail::kScoreShift);
          n_wrong_scores += scores[(q * n_rows + a) * block + t] != expected;
          reached = reached || expected >= thresholds[q * block + t];
        }
        if (ps.mark) {
          const bool marked = ((marks[q * n_words + a / 32] >> (a % 32)) & 1u) != 0;
          n_wrong_marks += marked != (reached && a < ps.n_anchors);
        }
      }
    }
    EXPECT_EQ(n_wrong_scores, 0);
    EXPECT_EQ(n_wrong_marks, 0);
  }

  raft::resources res_;
};

TEST_P(anchor_scores_test, matches_host) { run(); }

INSTANTIATE_TEST_SUITE_P(MultiIvfRabitqAnchorScores,
                         anchor_scores_test,
                         ::testing::Values(anchor_scores_inputs{1000, 5, true},
                                           anchor_scores_inputs{4096, 2, true},
                                           anchor_scores_inputs{40, 1, true},
                                           anchor_scores_inputs{1000, 5, false},
                                           anchor_scores_inputs{1000, 5, true, 2},
                                           anchor_scores_inputs{200, 3, true, 5},
                                           // Short ranges of anchor tiles per warp that do not
                                           // divide the anchors.
                                           anchor_scores_inputs{1000, 150, true}));

/**
 * The quantized query tokens keep their norm below the bound that the score multiplier assumes.
 * Rounding moves all coordinates of a token of equal magnitudes the same way: at 268 dimensions
 * up, to a norm above the bound unless the scale allows for it.
 */
TEST(MultiIvfRabitqQueryTokens, norm_bound)
{
  raft::resources res;
  auto stream         = raft::resource::get_cuda_stream(res);
  const int64_t block = detail::kQueryBlockTokens;
  std::mt19937 gen(1234);
  std::normal_distribution<float> values;
  for (const int64_t dim : {int64_t{96}, int64_t{268}, int64_t{1000}}) {
    const int64_t score_dim = raft::round_up_safe<int64_t>(dim, detail::kScoreDimChunk);
    // Half of the tokens have coordinates of equal magnitudes.
    std::vector<float> tokens(block * dim);
    for (int64_t i = 0; i < block * dim; i++) {
      const float value = values(gen);
      tokens[i]         = i / dim < block / 2 ? std::copysign(1.0f, value) : value;
    }
    const std::vector<int64_t> offsets = {0, block};
    auto d_tokens                      = raft::make_device_vector<float, int64_t>(res, block * dim);
    auto d_offsets                     = raft::make_device_vector<int64_t, int64_t>(res, 2);
    auto d_rows    = raft::make_device_vector<int8_t, int64_t>(res, block * score_dim);
    auto d_factors = raft::make_device_vector<float, int64_t>(res, block);
    raft::update_device(d_tokens.data_handle(), tokens.data(), tokens.size(), stream);
    raft::update_device(d_offsets.data_handle(), offsets.data(), offsets.size(), stream);
    detail::quantize_query_tokens(res,
                                  d_tokens.data_handle(),
                                  dim,
                                  d_offsets.data_handle(),
                                  1,
                                  d_rows.data_handle(),
                                  score_dim,
                                  d_factors.data_handle());
    std::vector<int8_t> rows(d_rows.size());
    raft::update_host(rows.data(), d_rows.data_handle(), rows.size(), stream);
    raft::resource::sync_stream(res);

    for (int64_t t = 0; t < block; t++) {
      int64_t squared_norm = 0;
      for (int64_t col = 0; col < score_dim; col++) {
        const int64_t value = rows[t * score_dim + col];
        squared_norm += value * value;
      }
      EXPECT_GT(squared_norm, 0) << "dim " << dim << " token " << t;
      EXPECT_LE(squared_norm, detail::kQueryTokenNormBound * detail::kQueryTokenNormBound)
        << "dim " << dim << " token " << t;
    }
  }
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
