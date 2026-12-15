/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace cuvs::neighbors::multi {

/** A synthetic multi-vector dataset in host memory. */
struct multi_vector_dataset {
  /** Row-major token vectors [n_tokens, dim], each of unit norm. */
  std::vector<float> tokens;
  /** Token range of every document [n_docs + 1]. */
  std::vector<int64_t> offsets;
  int64_t dim = 0;

  [[nodiscard]] auto n_docs() const -> int64_t { return static_cast<int64_t>(offsets.size()) - 1; }
  [[nodiscard]] auto n_tokens() const -> int64_t { return offsets.back(); }
};

/**
 * @brief Generate documents whose tokens are noisy copies of a small set of topic vectors.
 *
 * Every document draws a few topics and each of its tokens is one of these topics plus Gaussian
 * noise, normalized to unit length. Documents that share topics score high against each other,
 * which gives the dataset the clustered token distribution of late-interaction embeddings.
 *
 * @param n_docs number of documents
 * @param min_len smallest number of tokens of a document (0 produces empty documents)
 * @param max_len largest number of tokens of a document
 * @param dim dimensionality of the token vectors
 * @param n_topics number of topic vectors
 * @param noise standard deviation of the per-coordinate noise before normalization
 * @param seed seed of the generator
 */
inline auto make_multi_vector_dataset(int64_t n_docs,
                                      int64_t min_len,
                                      int64_t max_len,
                                      int64_t dim,
                                      int64_t n_topics,
                                      float noise,
                                      uint64_t seed) -> multi_vector_dataset
{
  constexpr int64_t kTopicsPerDoc = 4;
  std::mt19937_64 gen(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int64_t> length(min_len, max_len);
  std::uniform_int_distribution<int64_t> topic(0, n_topics - 1);
  std::uniform_int_distribution<int64_t> pick(0, kTopicsPerDoc - 1);

  auto normalize = [dim](float* v) {
    float norm = 0;
    for (int64_t j = 0; j < dim; j++) {
      norm += v[j] * v[j];
    }
    norm = std::sqrt(std::max(norm, 1e-20f));
    for (int64_t j = 0; j < dim; j++) {
      v[j] /= norm;
    }
  };

  std::vector<float> topics(n_topics * dim);
  for (auto& v : topics) {
    v = normal(gen);
  }
  for (int64_t i = 0; i < n_topics; i++) {
    normalize(topics.data() + i * dim);
  }

  multi_vector_dataset out;
  out.dim = dim;
  out.offsets.resize(n_docs + 1, 0);
  for (int64_t d = 0; d < n_docs; d++) {
    out.offsets[d + 1] = out.offsets[d] + length(gen);
  }
  out.tokens.resize(out.offsets.back() * dim);
  for (int64_t d = 0; d < n_docs; d++) {
    int64_t doc_topics[kTopicsPerDoc];
    for (auto& t : doc_topics) {
      t = topic(gen);
    }
    for (int64_t t = out.offsets[d]; t < out.offsets[d + 1]; t++) {
      const float* center = topics.data() + doc_topics[pick(gen)] * dim;
      float* token        = out.tokens.data() + t * dim;
      for (int64_t j = 0; j < dim; j++) {
        token[j] = center[j] + noise * normal(gen);
      }
      normalize(token);
    }
  }
  return out;
}

}  // namespace cuvs::neighbors::multi
