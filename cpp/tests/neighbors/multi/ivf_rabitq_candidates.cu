/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_anchor_scores.cuh"
#include "../../../src/neighbors/multi/ivf_rabitq/ivf_rabitq_candidates.cuh"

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
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct candidates_inputs {
  // More documents than `candidate_kernels::max_shared_set_docs()` move the set out of shared
  // memory.
  int64_t n_docs;
  int64_t n_lists;
  int64_t max_list_size;
  // A value below the size of the unions cuts them.
  int64_t max_candidates;
  int64_t n_selected;
};

inline auto operator<<(std::ostream& os, const candidates_inputs& p) -> std::ostream&
{
  return os << "candidates_inputs {.n_docs = " << p.n_docs << ", .n_lists = " << p.n_lists
            << ", .max_list_size = " << p.max_list_size
            << ", .max_candidates = " << p.max_candidates << ", .n_selected = " << p.n_selected
            << "}";
}

class candidates_test : public ::testing::TestWithParam<candidates_inputs> {
 protected:
  template <typename T>
  auto to_device(const std::vector<T>& host)
  {
    auto device = raft::make_device_vector<T, int64_t>(res_, host.size());
    raft::update_device(
      device.data_handle(), host.data(), host.size(), raft::resource::get_cuda_stream(res_));
    return device;
  }

  template <typename T>
  auto to_host(const raft::device_vector<T, int64_t>& device) -> std::vector<T>
  {
    std::vector<T> host(device.size());
    raft::update_host(
      host.data(), device.data_handle(), host.size(), raft::resource::get_cuda_stream(res_));
    raft::resource::sync_stream(res_);
    return host;
  }

  void run()
  {
    const auto ps = GetParam();
    if (!detail::search_arch_problem().empty()) { GTEST_SKIP(); }
    auto stream           = raft::resource::get_cuda_stream(res_);
    const int64_t n_rows  = raft::round_up_safe<int64_t>(ps.n_lists, 32);
    const int64_t n_words = n_rows / 32;
    std::mt19937_64 gen(2024);
    std::uniform_int_distribution<int64_t> any_doc(0, ps.n_docs - 1);
    std::uniform_int_distribution<int64_t> any_list(0, ps.n_lists - 1);

    // Posting lists; the documents of a list need not be sorted or unique here.
    std::vector<int64_t> list_offsets(ps.n_lists + 1, 0);
    std::vector<uint32_t> list_docs;
    std::uniform_int_distribution<int64_t> list_size(0, ps.max_list_size);
    for (int64_t l = 0; l < ps.n_lists; l++) {
      const int64_t size = list_size(gen);
      for (int64_t i = 0; i < size; i++) {
        list_docs.push_back(static_cast<uint32_t>(any_doc(gen)));
      }
      list_offsets[l + 1] = static_cast<int64_t>(list_docs.size());
    }
    // Probes with repeated anchors and empty slots; the last query probes nothing.
    std::vector<uint32_t> probes(kQueries * kSlots);
    for (int64_t i = 0; i < kQueries * kSlots; i++) {
      const bool empty = i % 5 == 4 || i / kSlots == kQueries - 1;
      probes[i]        = empty ? detail::kNoAnchor : static_cast<uint32_t>(any_list(gen));
    }

    auto d_probes       = to_device(probes);
    auto d_list_offsets = to_device(list_offsets);
    auto d_list_docs    = to_device(list_docs);
    auto d_candidates =
      raft::make_device_vector<uint32_t, int64_t>(res_, kQueries * ps.max_candidates);
    auto d_counts = raft::make_device_vector<uint32_t, int64_t>(res_, kQueries);
    auto d_n_cut  = to_device(std::vector<uint32_t>{0});
    // One query block per query.
    std::vector<int64_t> query_blocks(kQueries + 1);
    std::iota(query_blocks.begin(), query_blocks.end(), int64_t{0});
    auto d_query_blocks = to_device(query_blocks);
    detail::union_posting_lists(res_,
                                d_probes.data_handle(),
                                kSlots,
                                d_query_blocks.data_handle(),
                                d_list_offsets.data_handle(),
                                d_list_docs.data_handle(),
                                ps.n_docs,
                                kQueries,
                                ps.max_candidates,
                                d_candidates.data_handle(),
                                d_counts.data_handle(),
                                d_n_cut.data_handle());
    const auto candidates = to_host(d_candidates);
    const auto counts     = to_host(d_counts);

    uint32_t n_cut = 0;
    for (int64_t q = 0; q < kQueries; q++) {
      std::vector<uint32_t> expected;
      for (int64_t s = 0; s < kSlots; s++) {
        const uint32_t list = probes[q * kSlots + s];
        if (list == detail::kNoAnchor) { continue; }
        expected.insert(expected.end(),
                        list_docs.begin() + list_offsets[list],
                        list_docs.begin() + list_offsets[list + 1]);
      }
      std::sort(expected.begin(), expected.end());
      expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
      if (static_cast<int64_t>(expected.size()) > ps.max_candidates) {
        expected.resize(ps.max_candidates);
        n_cut++;
      }
      ASSERT_EQ(counts[q], expected.size()) << "query " << q;
      for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_EQ(candidates[q * ps.max_candidates + i], expected[i])
          << "query " << q << " candidate " << i;
      }
    }
    ASSERT_EQ(to_host(d_n_cut)[0], n_cut);

    // Anchors of every document, padded to a multiple of four with the last of them, anchor
    // scores from a few values, and the marks of every query.
    std::vector<int64_t> label_offsets(ps.n_docs + 1, 0);
    std::vector<uint32_t> labels;
    std::uniform_int_distribution<int> n_labels(0, 12);
    for (int64_t d = 0; d < ps.n_docs; d++) {
      const int n = n_labels(gen);
      for (int i = 0; i < n; i++) {
        labels.push_back(static_cast<uint32_t>(any_list(gen)));
      }
      while (labels.size() % 4 != 0) {
        labels.push_back(labels.back());
      }
      label_offsets[d + 1] = static_cast<int64_t>(labels.size());
    }
    std::uniform_int_distribution<int> score_values(-128, 127);
    std::uniform_int_distribution<int> threshold_values(-128, 60);
    std::uniform_int_distribution<int> floor_values(0, 40);
    std::uniform_real_distribution<float> factor_values(0.5f, 2.0f);
    std::bernoulli_distribution marked(0.5);
    std::vector<int8_t> scores(kQueries * n_rows * kBlock);
    for (auto& v : scores) {
      v = static_cast<int8_t>(score_values(gen));
    }
    std::vector<uint32_t> marks(kQueries * n_words, 0);
    for (int64_t i = 0; i < kQueries * n_rows; i++) {
      if (i % n_rows < ps.n_lists && marked(gen)) {
        marks[(i / n_rows) * n_words + (i % n_rows) / 32] |= 1u << (i % 32);
      }
    }
    std::vector<int8_t> thresholds(kQueries * kBlock);
    std::vector<int8_t> floors(kQueries * kBlock);
    std::vector<float> factors(kQueries * kBlock);
    for (int64_t i = 0; i < kQueries * kBlock; i++) {
      const bool padding = i % 7 == 6;
      thresholds[i]      = static_cast<int8_t>(padding ? 127 : threshold_values(gen));
      floors[i]          = static_cast<int8_t>(padding ? 0 : floor_values(gen));
      factors[i]         = padding ? 0.0f : factor_values(gen);
    }

    auto d_label_offsets = to_device(label_offsets);
    auto d_labels        = to_device(labels);
    auto d_scores        = to_device(scores);
    auto d_marks         = to_device(marks);
    auto d_thresholds    = to_device(thresholds);
    auto d_floors        = to_device(floors);
    auto d_factors       = to_device(factors);
    auto d_cand_scores =
      raft::make_device_vector<float, int64_t>(res_, kQueries * ps.max_candidates);
    detail::query_block_view queries{};
    queries.query_blocks  = d_query_blocks.data_handle();
    queries.scores        = d_scores.data_handle();
    queries.marks         = d_marks.data_handle();
    queries.n_anchor_rows = n_rows;
    queries.factors       = d_factors.data_handle();
    queries.thresholds    = d_thresholds.data_handle();
    queries.floors        = d_floors.data_handle();
    detail::score_candidates(res_,
                             d_candidates.data_handle(),
                             d_counts.data_handle(),
                             ps.max_candidates,
                             d_label_offsets.data_handle(),
                             d_labels.data_handle(),
                             queries,
                             1,
                             kQueries,
                             d_cand_scores.data_handle());
    auto cand_scores = to_host(d_cand_scores);

    for (int64_t q = 0; q < kQueries; q++) {
      for (int64_t i = 0; i < counts[q]; i++) {
        const uint32_t doc = candidates[q * ps.max_candidates + i];
        float expected     = 0;
        for (int64_t t = 0; t < kBlock; t++) {
          int best = -128;
          for (int64_t l = label_offsets[doc]; l < label_offsets[doc + 1]; l++) {
            const uint32_t anchor = labels[l];
            if ((marks[q * n_words + anchor / 32] >> (anchor % 32)) & 1u) {
              best = std::max<int>(best, scores[(q * n_rows + anchor) * kBlock + t]);
            }
          }
          const int counted = best >= thresholds[q * kBlock + t] ? best : floors[q * kBlock + t];
          expected += static_cast<float>(counted) * factors[q * kBlock + t];
        }
        ASSERT_NEAR(
          cand_scores[q * ps.max_candidates + i], expected, 1e-4f * (1.0f + std::abs(expected)))
          << "query " << q << " candidate " << i;
      }
    }

    // Scores from a few values make ties at the cut likely.
    std::uniform_int_distribution<int> tied_values(-3, 3);
    for (auto& v : cand_scores) {
      v = 0.5f * static_cast<float>(tied_values(gen));
    }
    raft::update_device(
      d_cand_scores.data_handle(), cand_scores.data(), cand_scores.size(), stream);
    auto d_selected = raft::make_device_vector<uint32_t, int64_t>(res_, kQueries * ps.n_selected);
    detail::select_candidates(res_,
                              d_candidates.data_handle(),
                              d_cand_scores.data_handle(),
                              d_counts.data_handle(),
                              ps.max_candidates,
                              kQueries,
                              ps.n_selected,
                              d_selected.data_handle());
    const auto selected = to_host(d_selected);

    for (int64_t q = 0; q < kQueries; q++) {
      std::vector<int64_t> order(counts[q]);
      std::iota(order.begin(), order.end(), int64_t{0});
      std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return cand_scores[q * ps.max_candidates + a] > cand_scores[q * ps.max_candidates + b];
      });
      order.resize(std::min<int64_t>(counts[q], ps.n_selected));
      std::sort(order.begin(), order.end());
      for (int64_t i = 0; i < ps.n_selected; i++) {
        const uint32_t expected = i < static_cast<int64_t>(order.size())
                                    ? candidates[q * ps.max_candidates + order[i]]
                                    : detail::kNoDoc;
        ASSERT_EQ(selected[q * ps.n_selected + i], expected) << "query " << q << " slot " << i;
      }
    }
  }

  static constexpr int64_t kQueries = 4;
  static constexpr int64_t kBlock   = detail::kQueryBlockTokens;
  // Probed anchors of a query: more than the warps of the union kernel.
  static constexpr int kSlots = 80;

  raft::resources res_;
};

TEST_P(candidates_test, matches_host) { run(); }

INSTANTIATE_TEST_SUITE_P(MultiIvfRabitqCandidates,
                         candidates_test,
                         ::testing::Values(candidates_inputs{3000, 100, 60, 3000, 128},
                                           candidates_inputs{3000, 100, 60, 700, 2000},
                                           candidates_inputs{50000, 300, 400, 50000, 1024},
                                           candidates_inputs{37, 40, 3, 37, 10},
                                           candidates_inputs{3000000, 200, 500, 20000, 256},
                                           // more anchors than the marks of two queries that fit
                                           // the shared memory of any device
                                           candidates_inputs{5000, 400000, 2, 5000, 128}));

}  // namespace cuvs::neighbors::multi::ivf_rabitq
