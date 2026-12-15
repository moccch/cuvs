/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_probe_select.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <ostream>
#include <random>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct probe_select_inputs {
  // Fewer anchors than 64 times the threshold rank leave the sample short of it.
  int64_t n_anchors;
  int64_t n_queries;
  int n_probes;
};

inline auto operator<<(std::ostream& os, const probe_select_inputs& p) -> std::ostream&
{
  return os << "probe_select_inputs {.n_anchors = " << p.n_anchors
            << ", .n_queries = " << p.n_queries << ", .n_probes = " << p.n_probes << "}";
}

class probe_select_test : public ::testing::TestWithParam<probe_select_inputs> {
 protected:
  template <typename T>
  auto to_device(const std::vector<T>& host)
  {
    auto device = raft::make_device_vector<T, int64_t>(res_, host.size());
    raft::update_device(
      device.data_handle(), host.data(), host.size(), raft::resource::get_cuda_stream(res_));
    return device;
  }

  // Every fourth token slot is padding.
  auto make_factors(std::mt19937& gen) const -> std::vector<float>
  {
    std::uniform_real_distribution<float> values(0.5f, 2.0f);
    std::vector<float> factors(GetParam().n_queries * kBlock);
    for (size_t i = 0; i < factors.size(); i++) {
      factors[i] = i % 4 == 3 ? 0.0f : values(gen);
    }
    return factors;
  }

  void run_thresholds()
  {
    const auto ps           = GetParam();
    auto stream             = raft::resource::get_cuda_stream(res_);
    const int64_t n_samples = raft::div_rounding_up_safe<int64_t>(ps.n_anchors, 64);
    const int64_t n_rows    = raft::round_up_safe<int64_t>(n_samples, 32);
    std::mt19937 gen(99);
    std::uniform_int_distribution<int> values(-128, 127);
    std::vector<int8_t> scores(ps.n_queries * n_rows * kBlock);
    for (auto& v : scores) {
      v = static_cast<int8_t>(values(gen));
    }
    const auto factors = make_factors(gen);

    auto d_scores     = to_device(scores);
    auto d_factors    = to_device(factors);
    auto d_thresholds = raft::make_device_vector<int8_t, int64_t>(res_, ps.n_queries * kBlock);
    auto d_floors     = raft::make_device_vector<int8_t, int64_t>(res_, ps.n_queries * kBlock);
    auto d_probe_thresholds =
      raft::make_device_vector<int8_t, int64_t>(res_, ps.n_queries * kBlock);
    detail::compute_token_thresholds(res_,
                                     d_scores.data_handle(),
                                     n_samples,
                                     n_rows,
                                     d_factors.data_handle(),
                                     ps.n_queries,
                                     ps.n_probes,
                                     d_thresholds.data_handle(),
                                     d_floors.data_handle(),
                                     d_probe_thresholds.data_handle());
    std::vector<int8_t> thresholds(d_thresholds.size());
    std::vector<int8_t> floors(d_floors.size());
    std::vector<int8_t> probe_thresholds(d_probe_thresholds.size());
    raft::update_host(thresholds.data(), d_thresholds.data_handle(), thresholds.size(), stream);
    raft::update_host(floors.data(), d_floors.data_handle(), floors.size(), stream);
    raft::update_host(
      probe_thresholds.data(), d_probe_thresholds.data_handle(), probe_thresholds.size(), stream);
    raft::resource::sync_stream(res_);

    const int rank = detail::threshold_rank(ps.n_probes);
    for (int64_t q = 0; q < ps.n_queries; q++) {
      for (int64_t t = 0; t < kBlock; t++) {
        std::vector<int> sampled(n_samples);
        for (int64_t a = 0; a < n_samples; a++) {
          sampled[a] = scores[(q * n_rows + a) * kBlock + t];
        }
        std::sort(sampled.begin(), sampled.end(), std::greater<>());
        int threshold       = -128;
        int floor           = 0;
        int probe_threshold = -128;
        if (factors[q * kBlock + t] == 0.0f) {
          threshold       = detail::kUnreachableScore;
          probe_threshold = detail::kUnreachableScore;
        } else {
          if (n_samples >= rank) {
            threshold = sampled[rank - 1];
            floor     = std::max(threshold, 0);
          }
          if (n_samples >= ps.n_probes) { probe_threshold = sampled[ps.n_probes - 1]; }
        }
        ASSERT_EQ(thresholds[q * kBlock + t], threshold) << "query " << q << " token " << t;
        ASSERT_EQ(floors[q * kBlock + t], floor) << "query " << q << " token " << t;
        ASSERT_EQ(probe_thresholds[q * kBlock + t], probe_threshold)
          << "query " << q << " token " << t;
      }
    }
  }

  void run_probes()
  {
    const auto ps         = GetParam();
    auto stream           = raft::resource::get_cuda_stream(res_);
    const int64_t n_rows  = raft::round_up_safe<int64_t>(ps.n_anchors, 32);
    const int64_t n_words = n_rows / 32;
    std::mt19937 gen(7);
    // A few score values, so many anchors tie.
    std::uniform_int_distribution<int> values(-6, 6);
    std::uniform_int_distribution<int> threshold_values(2, 6);
    std::vector<int8_t> scores(ps.n_queries * n_rows * kBlock);
    for (auto& v : scores) {
      v = static_cast<int8_t>(values(gen));
    }
    const auto factors = make_factors(gen);
    // An anchor is marked for a query if it reaches the threshold of one of its tokens. Only two
    // anchors reach the thresholds of the last of several queries: its lists end with empty slots.
    std::vector<int8_t> thresholds(ps.n_queries * kBlock);
    for (int64_t i = 0; i < ps.n_queries * kBlock; i++) {
      const bool last = ps.n_queries > 1 && i / kBlock + 1 == ps.n_queries;
      thresholds[i]   = factors[i] == 0.0f ? detail::kUnreachableScore
                                           : static_cast<int8_t>(last ? 7 : threshold_values(gen));
    }
    for (int64_t a = 0; a < 2 && ps.n_queries > 1; a++) {
      for (int64_t t = 0; t < kBlock; t++) {
        scores[((ps.n_queries - 1) * n_rows + a) * kBlock + t] = 7;
      }
    }
    std::vector<uint32_t> marks(ps.n_queries * n_words, 0);
    for (int64_t q = 0; q < ps.n_queries; q++) {
      for (int64_t a = 0; a < ps.n_anchors; a++) {
        for (int64_t t = 0; t < kBlock; t++) {
          if (scores[(q * n_rows + a) * kBlock + t] >= thresholds[q * kBlock + t]) {
            marks[q * n_words + a / 32] |= 1u << (a % 32);
          }
        }
      }
    }

    auto d_scores     = to_device(scores);
    auto d_marks      = to_device(marks);
    auto d_factors    = to_device(factors);
    auto d_thresholds = to_device(thresholds);
    auto d_probes =
      raft::make_device_vector<uint32_t, int64_t>(res_, ps.n_queries * kBlock * ps.n_probes);
    detail::query_block_view queries{};
    queries.scores           = d_scores.data_handle();
    queries.marks            = d_marks.data_handle();
    queries.n_anchor_rows    = n_rows;
    queries.factors          = d_factors.data_handle();
    queries.probe_thresholds = d_thresholds.data_handle();
    detail::select_probes(res_, queries, ps.n_queries, ps.n_probes, d_probes.data_handle());
    std::vector<uint32_t> probes(d_probes.size());
    raft::update_host(probes.data(), d_probes.data_handle(), probes.size(), stream);
    raft::resource::sync_stream(res_);

    for (int64_t q = 0; q < ps.n_queries; q++) {
      for (int64_t t = 0; t < kBlock; t++) {
        std::vector<uint32_t> order;
        if (factors[q * kBlock + t] != 0.0f) {
          for (int64_t a = 0; a < ps.n_anchors; a++) {
            if (scores[(q * n_rows + a) * kBlock + t] >= thresholds[q * kBlock + t]) {
              order.push_back(a);
            }
          }
        }
        // Larger scores first; the anchor ids ascend, and the sort keeps them so among ties.
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
          return scores[(q * n_rows + a) * kBlock + t] > scores[(q * n_rows + b) * kBlock + t];
        });
        order.resize(ps.n_probes, detail::kNoAnchor);
        for (int i = 0; i < ps.n_probes; i++) {
          ASSERT_EQ(probes[(q * kBlock + t) * ps.n_probes + i], order[i])
            << "query " << q << " token " << t << " probe " << i;
        }
      }
    }
  }

  static constexpr int64_t kBlock = detail::kQueryBlockTokens;

  raft::resources res_;
};

TEST_P(probe_select_test, thresholds) { run_thresholds(); }
TEST_P(probe_select_test, probes) { run_probes(); }

INSTANTIATE_TEST_SUITE_P(MultiIvfRabitqProbeSelect,
                         probe_select_test,
                         ::testing::Values(probe_select_inputs{5000, 3, 2},
                                           probe_select_inputs{1024, 2, 8},
                                           probe_select_inputs{9000, 2, 1},
                                           probe_select_inputs{300, 4, 5},
                                           probe_select_inputs{70000, 2, 4},
                                           probe_select_inputs{5000, 2, 32},
                                           probe_select_inputs{3000, 1, 100},
                                           probe_select_inputs{40000, 1, 256}));

}  // namespace cuvs::neighbors::multi::ivf_rabitq
