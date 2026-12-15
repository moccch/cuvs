/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_anchor_scores.cuh"
#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_bands.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <ostream>
#include <random>
#include <string>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct code_scores_inputs {
  // Words of a token code: the rotated tokens have 32 coordinates per word.
  int n_words;
  int query_bits;
  int64_t n_queries;
  int64_t n_shortlist;
  int64_t k;
  // The bands of the `k` neighbors.
  float epsilon;
  int max_band_size;
};

inline auto operator<<(std::ostream& os, const code_scores_inputs& p) -> std::ostream&
{
  return os << "code_scores_inputs {.n_words = " << p.n_words << ", .query_bits = " << p.query_bits
            << ", .n_queries = " << p.n_queries << ", .n_shortlist = " << p.n_shortlist
            << ", .k = " << p.k << ", .epsilon = " << p.epsilon
            << ", .max_band_size = " << p.max_band_size << "}";
}

class code_scores_test : public ::testing::TestWithParam<code_scores_inputs> {
 protected:
  template <typename T>
  auto to_device(const std::vector<T>& host)
  {
    auto device = raft::make_device_vector<T, int64_t>(res_, host.size());
    raft::update_device(
      device.data_handle(), host.data(), host.size(), raft::resource::get_cuda_stream(res_));
    return device;
  }

  void run()
  {
    const auto ps = GetParam();
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto stream              = raft::resource::get_cuda_stream(res_);
    const int64_t padded_dim = 32 * ps.n_words;
    std::mt19937_64 gen(555);

    // Documents of 0 to 40 tokens: empty ones, and lengths that do not fill the tiles of 16.
    std::vector<int64_t> doc_offsets(kDocs + 1, 0);
    std::uniform_int_distribution<int64_t> doc_len(0, 40);
    for (int64_t d = 0; d < kDocs; d++) {
      doc_offsets[d + 1] = doc_offsets[d] + doc_len(gen);
    }
    const int64_t n_tokens = doc_offsets.back();
    std::vector<uint32_t> labels(n_tokens);
    std::vector<uint32_t> codes(n_tokens * ps.n_words);
    std::vector<float> scales(n_tokens);
    std::vector<float> error_bounds(n_tokens);
    std::uniform_int_distribution<uint32_t> any_row(0, kAnchorRows - 1);
    std::uniform_real_distribution<float> scale_values(0.01f, 0.2f);
    std::uniform_real_distribution<float> error_values(0.005f, 0.03f);
    for (auto& v : labels) {
      v = any_row(gen);
    }
    for (auto& v : codes) {
      v = static_cast<uint32_t>(gen());
    }
    for (auto& v : scales) {
      v = scale_values(gen);
    }
    for (auto& v : error_bounds) {
      v = error_values(gen);
    }

    // Queries of 0 to 32 tokens; a token slot past the length of its query has factor 0.
    std::vector<int64_t> query_offsets(ps.n_queries + 1, 0);
    for (int64_t q = 0; q < ps.n_queries; q++) {
      query_offsets[q + 1] = query_offsets[q] + (q * 7) % (kBlock + 1);
    }
    const int64_t n_query_tokens = query_offsets.back();
    // Rotated coordinates on the grid of the levels, so that rounding cannot move a level; the
    // first two coordinates of a token are its smallest and its largest.
    const int max_level = (1 << ps.query_bits) - 1;
    std::uniform_int_distribution<int> any_level(0, max_level);
    std::vector<int> levels(n_query_tokens * padded_dim);
    std::vector<float> rotated(n_query_tokens * padded_dim);
    for (int64_t i = 0; i < n_query_tokens * padded_dim; i++) {
      levels[i]  = i % padded_dim == 0 ? 0 : (i % padded_dim == 1 ? max_level : any_level(gen));
      rotated[i] = kLevelLo + kLevelWidth * static_cast<float>(levels[i]);
    }
    std::vector<float> score_factors(ps.n_queries * kBlock, 0.0f);
    std::uniform_real_distribution<float> factor_values(0.5f, 2.0f);
    for (int64_t q = 0; q < ps.n_queries; q++) {
      for (int64_t t = 0; t < query_offsets[q + 1] - query_offsets[q]; t++) {
        score_factors[q * kBlock + t] = factor_values(gen);
      }
    }
    std::vector<int8_t> anchor_scores(ps.n_queries * kAnchorRows * kBlock);
    std::uniform_int_distribution<int> score_values(-128, 127);
    for (auto& v : anchor_scores) {
      v = static_cast<int8_t>(score_values(gen));
    }
    // Every fifth slot of the shortlist is empty.
    std::vector<uint32_t> shortlist(ps.n_queries * ps.n_shortlist);
    std::uniform_int_distribution<uint32_t> any_doc(0, kDocs - 1);
    for (size_t i = 0; i < shortlist.size(); i++) {
      shortlist[i] = i % 5 == 4 ? detail::kNoDoc : any_doc(gen);
    }

    auto d_doc_offsets   = to_device(doc_offsets);
    auto d_labels        = to_device(labels);
    auto d_codes         = to_device(codes);
    auto d_scales        = to_device(scales);
    auto d_error_bounds  = to_device(error_bounds);
    auto d_query_offsets = to_device(query_offsets);
    auto d_rotated       = to_device(rotated);
    auto d_score_factors = to_device(score_factors);
    auto d_anchor_scores = to_device(anchor_scores);
    auto d_shortlist     = to_device(shortlist);
    auto d_operands      = raft::make_device_vector<uint32_t, int64_t>(
      res_,
      ps.n_queries * kBlock * raft::round_up_safe<int64_t>(ps.n_words, detail::kCodeWords) *
        detail::kCodeClasses);
    auto d_factors =
      raft::make_device_vector<float, int64_t>(res_, ps.n_queries * kBlock * detail::kCodeFactors);
    auto d_out = raft::make_device_vector<float, int64_t>(res_, ps.n_queries * ps.n_shortlist);
    detail::make_query_code_operands(res_,
                                     d_rotated.data_handle(),
                                     padded_dim,
                                     d_query_offsets.data_handle(),
                                     ps.n_queries,
                                     ps.query_bits,
                                     d_score_factors.data_handle(),
                                     kScoreUnit,
                                     d_operands.data_handle(),
                                     d_factors.data_handle());
    // One query block per query.
    std::vector<int64_t> query_blocks(ps.n_queries + 1);
    std::iota(query_blocks.begin(), query_blocks.end(), int64_t{0});
    auto d_query_blocks = to_device(query_blocks);
    const detail::token_view tokens{d_doc_offsets.data_handle(),
                                    d_labels.data_handle(),
                                    d_codes.data_handle(),
                                    d_scales.data_handle(),
                                    d_error_bounds.data_handle(),
                                    static_cast<int>(ps.n_words)};
    detail::query_block_view queries{};
    queries.query_blocks  = d_query_blocks.data_handle();
    queries.scores        = d_anchor_scores.data_handle();
    queries.n_anchor_rows = kAnchorRows;
    queries.code_operands = d_operands.data_handle();
    queries.code_factors  = d_factors.data_handle();
    detail::compute_code_scores(res_,
                                d_shortlist.data_handle(),
                                ps.n_queries,
                                ps.n_shortlist,
                                tokens,
                                queries,
                                d_out.data_handle());
    auto d_neighbors = raft::make_device_vector<int64_t, int64_t>(res_, ps.n_queries * ps.k);
    auto d_distances = raft::make_device_vector<float, int64_t>(res_, ps.n_queries * ps.k);
    detail::select_neighbors(res_,
                             d_shortlist.data_handle(),
                             d_out.data_handle(),
                             ps.n_queries,
                             ps.n_shortlist,
                             ps.k,
                             d_neighbors.data_handle(),
                             d_distances.data_handle());
    // The bands of the neighbors.
    const int64_t n_finalists = ps.n_queries * ps.k;
    int64_t max_doc_tokens    = 0;
    for (int64_t d = 0; d < kDocs; d++) {
      max_doc_tokens = std::max(max_doc_tokens, doc_offsets[d + 1] - doc_offsets[d]);
    }
    auto d_counters = raft::make_device_vector<uint64_t, int64_t>(res_, detail::kBandCounters);
    auto d_finalist_begins = raft::make_device_vector<int64_t, int64_t>(res_, n_finalists);
    auto d_band_begins     = raft::make_device_vector<uint64_t, int64_t>(res_, n_finalists);
    auto d_band_sizes      = raft::make_device_vector<uint8_t, int64_t>(res_, n_finalists * kBlock);
    auto d_band_tokens =
      raft::make_device_vector<uint32_t, int64_t>(res_, n_finalists * kBlock * ps.max_band_size);
    detail::compute_bands(res_,
                          d_neighbors.data_handle(),
                          ps.n_queries,
                          ps.n_queries,
                          ps.k,
                          tokens,
                          queries,
                          ps.epsilon,
                          ps.max_band_size,
                          max_doc_tokens,
                          detail::band_view{d_finalist_begins.data_handle(),
                                            d_band_begins.data_handle(),
                                            d_band_sizes.data_handle(),
                                            d_band_tokens.data_handle(),
                                            d_counters.data_handle()});

    std::vector<float> out(d_out.size());
    std::vector<int64_t> neighbors(d_neighbors.size());
    std::vector<float> distances(d_distances.size());
    std::vector<uint64_t> counters(3);
    std::vector<int64_t> finalist_begins(n_finalists);
    std::vector<uint64_t> band_begins(n_finalists);
    std::vector<uint8_t> band_sizes(d_band_sizes.size());
    std::vector<uint32_t> band_tokens(d_band_tokens.size());
    raft::update_host(out.data(), d_out.data_handle(), out.size(), stream);
    raft::update_host(neighbors.data(), d_neighbors.data_handle(), neighbors.size(), stream);
    raft::update_host(distances.data(), d_distances.data_handle(), distances.size(), stream);
    raft::update_host(counters.data(), d_counters.data_handle(), counters.size(), stream);
    raft::update_host(
      finalist_begins.data(), d_finalist_begins.data_handle(), finalist_begins.size(), stream);
    raft::update_host(band_begins.data(), d_band_begins.data_handle(), band_begins.size(), stream);
    raft::update_host(band_sizes.data(), d_band_sizes.data_handle(), band_sizes.size(), stream);
    raft::update_host(band_tokens.data(), d_band_tokens.data_handle(), band_tokens.size(), stream);
    raft::resource::sync_stream(res_);

    std::vector<float> half_sum(n_query_tokens);
    for (int64_t t = 0; t < n_query_tokens; t++) {
      const float* x = rotated.data() + t * padded_dim;
      half_sum[t]    = 0.5f * std::accumulate(x, x + padded_dim, 0.0f);
    }
    // Estimate of the inner product of token `t` of query `q` and document token `d`.
    const auto estimate = [&](int64_t q, int64_t t, int64_t d) {
      const int64_t tok = query_offsets[q] + t;
      int ones          = 0;
      int sum           = 0;
      for (int64_t j = 0; j < padded_dim; j++) {
        if ((codes[d * ps.n_words + j / 32] >> (j % 32)) & 1u) {
          ones++;
          sum += levels[tok * padded_dim + j];
        }
      }
      const float anchor =
        static_cast<float>(anchor_scores[(q * kAnchorRows + labels[d]) * kBlock + t]) *
        score_factors[q * kBlock + t] * kScoreUnit;
      return anchor + scales[d] * (kLevelLo * static_cast<float>(ones) +
                                   kLevelWidth * static_cast<float>(sum) - half_sum[tok]);
    };
    for (int64_t q = 0; q < ps.n_queries; q++) {
      const int64_t q_len = query_offsets[q + 1] - query_offsets[q];
      for (int64_t s = 0; s < ps.n_shortlist; s++) {
        const uint32_t doc   = shortlist[q * ps.n_shortlist + s];
        const float actual   = out[q * ps.n_shortlist + s];
        const bool has_score = doc != detail::kNoDoc && doc_offsets[doc] < doc_offsets[doc + 1];
        if (!has_score) {
          ASSERT_EQ(actual, detail::kNoScore) << "query " << q << " slot " << s;
          continue;
        }
        float expected = 0;
        for (int64_t t = 0; t < q_len; t++) {
          float best = detail::kNoScore;
          for (int64_t d = doc_offsets[doc]; d < doc_offsets[doc + 1]; d++) {
            best = std::max(best, estimate(q, t, d));
          }
          expected += best;
        }
        ASSERT_NEAR(actual, expected, 1e-4f * (1.0f + std::abs(expected)))
          << "query " << q << " slot " << s << " document " << doc;
      }

      // The neighbors: the scored slots by descending score, the earlier slot first among ties.
      std::vector<int64_t> order;
      for (int64_t s = 0; s < ps.n_shortlist; s++) {
        if (out[q * ps.n_shortlist + s] != detail::kNoScore) { order.push_back(s); }
      }
      std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return out[q * ps.n_shortlist + a] > out[q * ps.n_shortlist + b];
      });
      for (int64_t j = 0; j < ps.k; j++) {
        const bool found = j < static_cast<int64_t>(order.size());
        ASSERT_EQ(neighbors[q * ps.k + j],
                  found ? static_cast<int64_t>(shortlist[q * ps.n_shortlist + order[j]]) : -1)
          << "query " << q << " neighbor " << j;
        ASSERT_EQ(distances[q * ps.k + j],
                  found ? out[q * ps.n_shortlist + order[j]] : detail::kNoScore)
          << "query " << q << " neighbor " << j;
      }
    }

    // The bands. The rows take consecutive, disjoint ranges of the band tokens.
    uint64_t n_entries = 0;
    for (const auto size : band_sizes) {
      n_entries += size;
    }
    ASSERT_EQ(counters[detail::kBandTokenCounter], n_entries);
    for (int64_t q = 0; q < ps.n_queries; q++) {
      const int64_t q_len = query_offsets[q + 1] - query_offsets[q];
      for (int64_t f = 0; f < ps.k; f++) {
        // One query block per query: the row of finalist `f` of query `q`.
        const int64_t row = q * ps.k + f;
        const int64_t doc = neighbors[row];
        const int64_t n   = doc >= 0 ? doc_offsets[doc + 1] - doc_offsets[doc] : 0;
        if (doc >= 0 && q_len > 0) { ASSERT_EQ(finalist_begins[row], doc_offsets[doc]); }
        uint64_t begin = band_begins[row];
        for (int64_t t = 0; t < kBlock; t++) {
          SCOPED_TRACE("query " + std::to_string(q) + " finalist " + std::to_string(f) + " token " +
                       std::to_string(t));
          const int size = band_sizes[row * kBlock + t];
          if (t >= q_len || n == 0) {
            ASSERT_EQ(size, 0);
            continue;
          }
          ASSERT_LE(begin + size, counters[detail::kBandTokenCounter]);
          const float unit = score_factors[q * kBlock + t] * kScoreUnit;
          std::vector<float> estimates(n);
          int64_t leader = 0;
          for (int64_t i = 0; i < n; i++) {
            estimates[i] = estimate(q, t, doc_offsets[doc] + i);
            if (estimates[i] > estimates[leader]) { leader = i; }
          }
          // By how much the gap of a token to the leader is below what the band allows.
          const auto slack = [&](int64_t i) {
            const float w_l = error_bounds[doc_offsets[doc] + leader];
            const float w_i = error_bounds[doc_offsets[doc] + i];
            return ps.epsilon * std::sqrt(w_l * w_l + w_i * w_i) + unit -
                   (estimates[leader] - estimates[i]);
          };
          const float tolerance = 1e-3f * (1.0f + std::abs(estimates[leader]));
          std::vector<int64_t> members;
          bool clear = true;
          for (int64_t i = 0; i < n; i++) {
            if (slack(i) >= 0.0f) { members.push_back(i); }
            clear = clear && std::abs(slack(i)) > tolerance;
          }
          std::sort(members.begin(), members.end(), [&](int64_t a, int64_t b) {
            return estimates[a] > estimates[b] || (estimates[a] == estimates[b] && a < b);
          });
          const auto band_size = std::min<size_t>(members.size(), ps.max_band_size);
          const uint32_t* band = band_tokens.data() + begin;
          begin += size;
          // Every token of the band passes the test; the band starts with the leader, and its
          // other tokens are in ascending order.
          for (int i = 0; i < size; i++) {
            ASSERT_LT(static_cast<int64_t>(band[i]), n);
            ASSERT_GE(slack(band[i]), -tolerance);
            if (i > 0) { ASSERT_NE(band[i], band[0]); }
            if (i > 1) { ASSERT_LT(band[i - 1], band[i]); }
          }
          ASSERT_GT(size, 0);
          ASSERT_NEAR(estimates[band[0]], estimates[leader], tolerance);
          // Without a token near the boundary of the band, and without near ties of the
          // estimates at the cut, the band is known exactly.
          for (size_t i = 0; i + 1 < members.size() && i < band_size; i++) {
            clear = clear && estimates[members[i]] - estimates[members[i + 1]] > tolerance;
          }
          if (clear) {
            ASSERT_EQ(static_cast<size_t>(size), band_size);
            std::sort(members.begin() + 1, members.begin() + band_size);
            for (size_t i = 0; i < band_size; i++) {
              ASSERT_EQ(static_cast<int64_t>(band[i]), members[i]) << "position " << i;
            }
          } else {
            ASSERT_LE(size, ps.max_band_size);
          }
        }
      }
    }
  }

  static constexpr int64_t kDocs       = 300;
  static constexpr int64_t kAnchorRows = 64;
  static constexpr int64_t kBlock      = detail::kQueryBlockTokens;
  static constexpr float kScoreUnit    = 0.01f;
  static constexpr float kLevelLo      = -1.0f;
  static constexpr float kLevelWidth   = 0.25f;

  raft::resources res_;
};

TEST_P(code_scores_test, matches_host) { run(); }

INSTANTIATE_TEST_SUITE_P(MultiIvfRabitqCodeScores,
                         code_scores_test,
                         ::testing::Values(code_scores_inputs{4, 4, 7, 50, 10, 0.2f, 32},
                                           // bands that reach the largest size
                                           code_scores_inputs{4, 8, 3, 300, 300, 1.0f, 3},
                                           code_scores_inputs{2, 1, 5, 9, 12, 0.5f, 8},
                                           // bands of the leader alone
                                           code_scores_inputs{3, 4, 40, 33, 5, 0.0f, 1},
                                           // codes of more than one pass of the products
                                           code_scores_inputs{6, 4, 7, 50, 10, 0.1f, 255},
                                           code_scores_inputs{12, 8, 3, 40, 10, 0.3f, 16}));

}  // namespace cuvs::neighbors::multi::ivf_rabitq
