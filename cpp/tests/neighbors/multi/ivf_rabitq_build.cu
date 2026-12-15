/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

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
#include <raft/core/serialize.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace cuvs::neighbors::multi::ivf_rabitq {

struct build_inputs {
  int64_t n_docs;
  // 0 produces empty documents.
  int64_t min_doc_len;
  int64_t max_doc_len;
  // A dim that is not a multiple of 32 exercises the zero-padding of the rotation.
  uint32_t dim;
  uint32_t n_lists;
  bool host_input;
  bool half_input;
  // A value below the number of tokens exercises the batched encoding.
  int64_t max_tokens_per_batch;
};

inline auto operator<<(std::ostream& os, const build_inputs& p) -> std::ostream&
{
  return os << "build_inputs {.n_docs = " << p.n_docs << ", .min_doc_len = " << p.min_doc_len
            << ", .max_doc_len = " << p.max_doc_len << ", .dim = " << p.dim
            << ", .n_lists = " << p.n_lists << ", .host_input = " << p.host_input
            << ", .half_input = " << p.half_input
            << ", .max_tokens_per_batch = " << p.max_tokens_per_batch << "}";
}

class multi_ivf_rabitq_build_test : public ::testing::TestWithParam<build_inputs> {
 protected:
  void SetUp() override
  {
    ps_      = GetParam();
    dataset_ = make_multi_vector_dataset(
      ps_.n_docs, ps_.min_doc_len, ps_.max_doc_len, ps_.dim, kTopics, kNoise, kSeed);
    if (ps_.half_input) {
      // The index sees the rounded values, so the checks below must use them as well.
      half_tokens_.resize(dataset_.tokens.size());
      for (size_t i = 0; i < half_tokens_.size(); i++) {
        half_tokens_[i]    = __float2half(dataset_.tokens[i]);
        dataset_.tokens[i] = __half2float(half_tokens_[i]);
      }
    }
    params_.n_lists              = ps_.n_lists;
    params_.max_tokens_per_batch = ps_.max_tokens_per_batch;
  }

  template <typename T>
  auto build_from(const std::vector<T>& tokens, const std::vector<int64_t>& offsets) -> index
  {
    const auto n_tokens  = static_cast<int64_t>(tokens.size()) / dataset_.dim;
    const auto n_offsets = static_cast<int64_t>(offsets.size());
    if (ps_.host_input) {
      return build(
        res_,
        params_,
        raft::make_host_matrix_view<const T, int64_t>(tokens.data(), n_tokens, dataset_.dim),
        raft::make_host_vector_view<const int64_t, int64_t>(offsets.data(), n_offsets));
    }
    auto stream    = raft::resource::get_cuda_stream(res_);
    auto d_tokens  = raft::make_device_matrix<T, int64_t>(res_, n_tokens, dataset_.dim);
    auto d_offsets = raft::make_device_vector<int64_t, int64_t>(res_, n_offsets);
    raft::copy(d_tokens.data_handle(), tokens.data(), tokens.size(), stream);
    raft::copy(d_offsets.data_handle(), offsets.data(), offsets.size(), stream);
    return build(res_,
                 params_,
                 raft::make_const_mdspan(d_tokens.view()),
                 raft::make_const_mdspan(d_offsets.view()));
  }

  auto build_index() -> index
  {
    return ps_.half_input ? build_from(half_tokens_, dataset_.offsets)
                          : build_from(dataset_.tokens, dataset_.offsets);
  }

  void check_shape(const index& idx, const host_index& h)
  {
    const int64_t n_tokens = dataset_.n_tokens();
    EXPECT_EQ(idx.metric(), cuvs::distance::DistanceType::InnerProduct);
    EXPECT_EQ(idx.dim(), ps_.dim);
    EXPECT_EQ(idx.n_lists(), ps_.n_lists);
    EXPECT_EQ(idx.size(), ps_.n_docs);
    EXPECT_EQ(idx.n_tokens(), n_tokens);
    EXPECT_EQ(idx.n_code_words(), (ps_.dim + 31) / 32);
    EXPECT_EQ(idx.quantizer().encoder.padded_dim, static_cast<int64_t>(idx.n_code_words()) * 32);
    EXPECT_EQ(h.doc_offsets, dataset_.offsets);
    EXPECT_EQ(h.token_scales.size(), static_cast<size_t>(n_tokens));
    EXPECT_EQ(h.token_error_bounds.size(), static_cast<size_t>(n_tokens));
    EXPECT_GE(h.doc_labels.size(), h.list_docs.size());
    EXPECT_EQ(h.doc_labels.size() % 4, 0u);
  }

  /** Every token is assigned to the anchor of the largest inner product. */
  void check_labels(const host_index& h)
  {
    const int64_t dim      = dataset_.dim;
    const int64_t n_tokens = dataset_.n_tokens();
    int64_t n_bad          = 0;
    for (int64_t t = 0; t < n_tokens; t++) {
      const float* token = dataset_.tokens.data() + t * dim;
      float best         = -std::numeric_limits<float>::max();
      float assigned     = 0;
      ASSERT_LT(h.token_labels[t], ps_.n_lists);
      for (uint32_t c = 0; c < ps_.n_lists; c++) {
        float ip = 0;
        for (int64_t j = 0; j < dim; j++) {
          ip += token[j] * h.centers[c * dim + j];
        }
        best = std::max(best, ip);
        if (c == h.token_labels[t]) { assigned = ip; }
      }
      if (assigned < best - kIpTolerance) { n_bad++; }
    }
    EXPECT_EQ(n_bad, 0) << n_bad << " of " << n_tokens << " tokens are not on their best anchor";
  }

  /** The two inverted structures hold exactly the distinct (document, anchor) pairs. */
  void check_label_lists(const host_index& h)
  {
    std::vector<int64_t> expected_doc_offsets(ps_.n_docs + 1, 0);
    std::vector<uint32_t> expected_doc_labels;
    std::vector<std::vector<uint32_t>> lists(ps_.n_lists);
    for (int64_t d = 0; d < ps_.n_docs; d++) {
      std::set<uint32_t> labels(h.token_labels.begin() + dataset_.offsets[d],
                                h.token_labels.begin() + dataset_.offsets[d + 1]);
      for (uint32_t label : labels) {
        expected_doc_labels.push_back(label);
        lists[label].push_back(static_cast<uint32_t>(d));
      }
      // padded to a multiple of four with the last anchor
      while (expected_doc_labels.size() % 4 != 0) {
        expected_doc_labels.push_back(expected_doc_labels.back());
      }
      expected_doc_offsets[d + 1] = static_cast<int64_t>(expected_doc_labels.size());
    }
    std::vector<int64_t> expected_list_offsets(ps_.n_lists + 1, 0);
    std::vector<uint32_t> expected_list_docs;
    for (uint32_t l = 0; l < ps_.n_lists; l++) {
      expected_list_docs.insert(expected_list_docs.end(), lists[l].begin(), lists[l].end());
      expected_list_offsets[l + 1] = static_cast<int64_t>(expected_list_docs.size());
    }
    EXPECT_EQ(h.doc_label_offsets, expected_doc_offsets);
    EXPECT_EQ(h.doc_labels, expected_doc_labels);
    EXPECT_EQ(h.list_offsets, expected_list_offsets);
    EXPECT_EQ(h.list_docs, expected_list_docs);
  }

  /**
   * The code of a token estimates the inner product of any vector with the token's residual as
   * `delta * (sum(rotated vector at the set bits) - sum(rotated vector) / 2)`.
   */
  void check_codes(const index& idx, const host_index& h)
  {
    const int64_t dim        = dataset_.dim;
    const int64_t n_tokens   = dataset_.n_tokens();
    const int64_t padded_dim = idx.quantizer().encoder.padded_dim;
    const int64_t n_words    = idx.n_code_words();
    const int64_t n_probes   = std::min<int64_t>(kCodeProbes, n_tokens);

    // The probes are the first tokens of the dataset, rotated like the index rotates its tokens.
    auto stream = raft::resource::get_cuda_stream(res_);
    std::vector<float> padded(n_probes * padded_dim, 0.0f);
    for (int64_t p = 0; p < n_probes; p++) {
      std::copy_n(dataset_.tokens.data() + p * dim, dim, padded.data() + p * padded_dim);
    }
    auto d_padded  = raft::make_device_matrix<float, int64_t>(res_, n_probes, padded_dim);
    auto d_rotated = raft::make_device_matrix<float, int64_t>(res_, n_probes, padded_dim);
    raft::copy(d_padded.data_handle(), padded.data(), padded.size(), stream);
    cuvs::preprocessing::quantize::rabitq::rotate(
      res_, idx.quantizer().rotator, raft::make_const_mdspan(d_padded.view()), d_rotated.view());
    auto rotated = to_host(res_, d_rotated.view());

    std::vector<double> probe_norms(n_probes, 0.0);
    for (int64_t p = 0; p < n_probes; p++) {
      for (int64_t j = 0; j < dim; j++) {
        probe_norms[p] +=
          static_cast<double>(dataset_.tokens[p * dim + j]) * dataset_.tokens[p * dim + j];
      }
      probe_norms[p] = std::sqrt(probe_norms[p]);
    }

    double sum_exact = 0, sum_est = 0, sum_exact2 = 0, sum_est2 = 0, sum_cross = 0;
    double sum_ratio2  = 0;
    int64_t n_pairs    = 0;
    int64_t n_bounded  = 0;
    int64_t n_in_bound = 0;
    const int64_t step = std::max<int64_t>(1, n_tokens / kCodeTokens);
    for (int64_t t = 0; t < n_tokens; t += step) {
      const float* token  = dataset_.tokens.data() + t * dim;
      const float* center = h.centers.data() + static_cast<int64_t>(h.token_labels[t]) * dim;
      const float delta   = h.token_scales[t];
      for (int64_t p = 0; p < n_probes; p++) {
        double exact = 0;
        for (int64_t j = 0; j < dim; j++) {
          exact += static_cast<double>(dataset_.tokens[p * dim + j]) * (token[j] - center[j]);
        }
        double at_set_bits = 0, total = 0;
        for (int64_t j = 0; j < padded_dim; j++) {
          const float v = rotated[p * padded_dim + j];
          total += v;
          if ((h.token_codes[t * n_words + j / 32] >> (j % 32)) & 1u) { at_set_bits += v; }
        }
        const double est = delta * (at_set_bits - 0.5 * total);
        sum_exact += exact;
        sum_est += est;
        sum_exact2 += exact * exact;
        sum_est2 += est * est;
        sum_cross += exact * est;
        n_pairs++;
        // The error of an estimate in units of its bound.
        const double bound = static_cast<double>(h.token_error_bounds[t]) * probe_norms[p];
        if (bound > 0) {
          const double ratio = (est - exact) / bound;
          sum_ratio2 += ratio * ratio;
          n_bounded++;
          n_in_bound += std::abs(ratio) <= kErrorBoundMultiple;
        }
      }
    }
    ASSERT_GT(n_pairs, 0);
    const double mean_exact = sum_exact / n_pairs;
    const double mean_est   = sum_est / n_pairs;
    const double var_exact  = sum_exact2 / n_pairs - mean_exact * mean_exact;
    const double var_est    = sum_est2 / n_pairs - mean_est * mean_est;
    const double cov        = sum_cross / n_pairs - mean_exact * mean_est;
    const double corr       = cov / std::sqrt(var_exact * var_est);
    // A one-bit code recovers the inner product up to an error of about 0.75 / sqrt(dim) times
    // the norms, which is a correlation near 0.8 with the exact value. A wrong bit order or a
    // wrong reading of the scale gives a correlation near 0.
    EXPECT_GT(corr, kMinCodeCorrelation) << "over " << n_pairs << " (token, probe) pairs";
    EXPECT_LT(std::abs(mean_est - mean_exact), kMaxCodeBias * std::sqrt(var_exact))
      << "mean estimate " << mean_est << ", mean exact " << mean_exact;
    // The error bound of a code is the scale of the error of its estimates: nearly all errors
    // are within a few bounds, and their root mean square is about one bound.
    ASSERT_GT(n_bounded, 0);
    const double rms_ratio = std::sqrt(sum_ratio2 / n_bounded);
    EXPECT_GT(static_cast<double>(n_in_bound) / n_bounded, kMinInErrorBound);
    EXPECT_GT(rms_ratio, kMinErrorRatio);
    EXPECT_LT(rms_ratio, kMaxErrorRatio);
    RecordProperty("rms_error_ratio", std::to_string(rms_ratio));
    RecordProperty("in_error_bound", std::to_string(static_cast<double>(n_in_bound) / n_bounded));
  }

  void expect_same(const index& a, const index& b)
  {
    EXPECT_EQ(a.metric(), b.metric());
    EXPECT_EQ(a.dim(), b.dim());
    EXPECT_EQ(a.n_lists(), b.n_lists());
    EXPECT_EQ(a.size(), b.size());
    EXPECT_EQ(a.n_tokens(), b.n_tokens());
    EXPECT_EQ(a.n_code_words(), b.n_code_words());
    const auto& qa = a.quantizer();
    const auto& qb = b.quantizer();
    EXPECT_EQ(qa.encoder.dim, qb.encoder.dim);
    EXPECT_EQ(qa.encoder.padded_dim, qb.encoder.padded_dim);
    EXPECT_EQ(qa.encoder.const_scaling_factor, qb.encoder.const_scaling_factor);
    EXPECT_EQ(qa.encoder.params_quantizer.ex_bits, qb.encoder.params_quantizer.ex_bits);
    EXPECT_EQ(qa.encoder.params_quantizer.seed, qb.encoder.params_quantizer.seed);
    EXPECT_EQ(qa.encoder.params_quantizer.delta_mode, qb.encoder.params_quantizer.delta_mode);
    EXPECT_EQ(qa.rotator.kind, qb.rotator.kind);
    EXPECT_EQ(qa.rotator.padded_dim, qb.rotator.padded_dim);
    host_index ha(res_, a);
    host_index hb(res_, b);
    EXPECT_EQ(ha.centers, hb.centers);
    EXPECT_EQ(ha.doc_offsets, hb.doc_offsets);
    EXPECT_EQ(ha.token_labels, hb.token_labels);
    EXPECT_EQ(ha.token_codes, hb.token_codes);
    EXPECT_EQ(ha.token_scales, hb.token_scales);
    EXPECT_EQ(ha.token_error_bounds, hb.token_error_bounds);
    EXPECT_EQ(ha.doc_label_offsets, hb.doc_label_offsets);
    EXPECT_EQ(ha.doc_labels, hb.doc_labels);
    EXPECT_EQ(ha.list_offsets, hb.list_offsets);
    EXPECT_EQ(ha.list_docs, hb.list_docs);
    EXPECT_EQ(ha.rotation_matrix, hb.rotation_matrix);
    EXPECT_EQ(ha.flip_bits, hb.flip_bits);
  }

  void run_build()
  {
    auto idx = build_index();
    host_index h(res_, idx);
    check_shape(idx, h);
    check_labels(h);
    check_label_lists(h);
    check_codes(idx, h);
  }

  void run_serialize()
  {
    auto idx = build_index();

    std::stringstream stream;
    serialize(res_, stream, idx);
    index from_stream(res_);
    deserialize(res_, stream, &from_stream);
    expect_same(idx, from_stream);

    const auto filename = (std::filesystem::temp_directory_path() /
                           ("cuvs_multi_ivf_rabitq_" + std::to_string(getpid()) + ".bin"))
                            .string();
    serialize(res_, filename, idx);
    index from_file(res_);
    deserialize(res_, filename, &from_file);
    std::filesystem::remove(filename);
    expect_same(idx, from_file);
  }

  void run_invalid_inputs()
  {
    auto offsets    = dataset_.offsets;
    offsets.front() = 1;
    EXPECT_THROW(build_from(dataset_.tokens, offsets), raft::logic_error);

    offsets = dataset_.offsets;
    offsets.back() -= 1;
    EXPECT_THROW(build_from(dataset_.tokens, offsets), raft::logic_error);

    offsets = dataset_.offsets;
    std::swap(offsets[1], offsets[offsets.size() - 2]);
    if (!std::is_sorted(offsets.begin(), offsets.end())) {
      EXPECT_THROW(build_from(dataset_.tokens, offsets), raft::logic_error);
    }

    auto valid_params = params_;
    params_.n_lists   = static_cast<uint32_t>(dataset_.n_tokens() + 1);
    EXPECT_THROW(build_from(dataset_.tokens, dataset_.offsets), raft::logic_error);
    params_ = valid_params;
  }

  /** Size of one serialized scalar of type `T`, whose value is the last `sizeof(T)` bytes. */
  template <typename T>
  auto serialized_size() -> size_t
  {
    std::stringstream stream;
    raft::serialize_scalar(res_, stream, T{});
    return stream.str().size();
  }

  void expect_deserialize_throws(const std::string& bytes)
  {
    std::stringstream stream(bytes);
    index idx(res_);
    EXPECT_THROW(deserialize(res_, stream, &idx), raft::logic_error);
  }

  void run_invalid_deserialize()
  {
    std::stringstream stream;
    serialize(res_, stream, build_index());
    const std::string bytes = stream.str();
    EXPECT_THROW(deserialize(res_, stream, nullptr), raft::logic_error);

    // The stream starts with the version, the metric, dim, n_lists, the numbers of documents and
    // of tokens, the number of code words and the number of document anchors.
    const size_t version_end = serialized_size<int>();
    const size_t dim_end =
      version_end + serialized_size<cuvs::distance::DistanceType>() + serialized_size<uint32_t>();
    const size_t n_doc_labels_end =
      dim_end + 2 * serialized_size<uint32_t>() + 3 * serialized_size<int64_t>();

    auto bad_version = bytes;
    bad_version[version_end - sizeof(int)] ^= 0x40;
    expect_deserialize_throws(bad_version);

    auto no_dim = bytes;
    std::fill_n(no_dim.begin() + dim_end - sizeof(uint32_t), sizeof(uint32_t), '\0');
    expect_deserialize_throws(no_dim);

    // The anchors of a document are padded to a multiple of four.
    auto unpadded = bytes;
    unpadded[n_doc_labels_end - sizeof(int64_t)] ^= 0x01;
    expect_deserialize_throws(unpadded);
  }

  static constexpr int64_t kTopics            = 96;
  static constexpr float kNoise               = 0.05f;
  static constexpr uint64_t kSeed             = 1234;
  static constexpr float kIpTolerance         = 1e-4f;
  static constexpr int64_t kCodeProbes        = 32;
  static constexpr int64_t kCodeTokens        = 512;
  static constexpr double kMinCodeCorrelation = 0.6;
  static constexpr double kMaxCodeBias        = 0.2;
  static constexpr double kErrorBoundMultiple = 3.0;
  static constexpr double kMinInErrorBound    = 0.99;
  static constexpr double kMinErrorRatio      = 0.85;
  static constexpr double kMaxErrorRatio      = 1.15;

  raft::resources res_;
  build_inputs ps_;
  multi_vector_dataset dataset_;
  std::vector<half> half_tokens_;
  index_params params_;
};

// One case per input path; the sizes are the smallest that give every anchor tokens.
inline auto build_test_inputs() -> std::vector<build_inputs>
{
  return {
    // device float, one batch
    {2000, 1, 24, 64, 64, false, false, int64_t{1} << 20},
    // host float, padded rotation, empty documents, several batches
    {2000, 0, 24, 100, 64, true, false, 4096},
    // device half, several batches
    {1500, 1, 16, 128, 48, false, true, 5000},
    // host half, padded rotation, empty documents
    {1500, 0, 16, 96, 48, true, true, int64_t{1} << 20},
  };
}

TEST_P(multi_ivf_rabitq_build_test, build) { run_build(); }
TEST_P(multi_ivf_rabitq_build_test, serialize) { run_serialize(); }
INSTANTIATE_TEST_SUITE_P(MultiIvfRabitq,
                         multi_ivf_rabitq_build_test,
                         ::testing::ValuesIn(build_test_inputs()));

// The input checks do not depend on the input path: one float case on the device and one on the
// host cover both copies of the offsets.
class multi_ivf_rabitq_invalid_test : public multi_ivf_rabitq_build_test {};
TEST_P(multi_ivf_rabitq_invalid_test, invalid_inputs) { run_invalid_inputs(); }
TEST_P(multi_ivf_rabitq_invalid_test, invalid_deserialize) { run_invalid_deserialize(); }
INSTANTIATE_TEST_SUITE_P(MultiIvfRabitq,
                         multi_ivf_rabitq_invalid_test,
                         ::testing::Values(build_inputs{200, 1, 8, 32, 16, false, false, 1 << 20},
                                           build_inputs{200, 1, 8, 32, 16, true, false, 1 << 20}));

}  // namespace cuvs::neighbors::multi::ivf_rabitq
