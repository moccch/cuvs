/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace multi {
namespace ivf_rabitq {

namespace detail {
struct index_access;
}  // namespace detail

/**
 * @defgroup multi_ivf_rabitq_cpp_index_params Multi-vector IVF-RaBitQ index build parameters
 * @{
 */

/**
 * @brief Parameters to build a multi-vector IVF-RaBitQ index.
 *
 * A multi-vector dataset stores every document as a set of token vectors. The similarity of a
 * query (also a set of token vectors) and a document is the sum, over the query tokens, of the
 * largest inner product between that query token and any token of the document (the late
 * interaction score of ColBERT, also called MaxSim or Chamfer similarity).
 *
 * The index clusters all document tokens into `n_lists` anchors (k-means centroids), stores for
 * every token the id of its anchor and a 1-bit RaBitQ code of its residual, and keeps one
 * posting list of document ids per anchor.
 *
 * The similarity of two token vectors is their inner product.
 */
struct index_params {
  /** The number of anchors (k-means centroids of the document tokens), at most 2^24 - 32. */
  uint32_t n_lists = 1024;
  /** The number of iterations of the k-means training of the anchors. */
  uint32_t kmeans_n_iters = 20;
  /**
   * The number of token vectors per anchor used to train the anchors. The training set is a
   * uniform sample of `min(n_tokens, max_train_points_per_cluster * n_lists)` tokens.
   */
  uint32_t max_train_points_per_cluster = 256;
  /**
   * The largest number of token vectors that are assigned and encoded at once. A smaller value
   * lowers the peak device memory of the build.
   */
  int64_t max_tokens_per_batch = int64_t{1} << 20;
  /** Seed of the random rotation of the RaBitQ quantizer and of the training sample. */
  uint64_t seed = 12345ULL;
};
/**
 * @}
 */

/**
 * @defgroup multi_ivf_rabitq_cpp_search_params Multi-vector IVF-RaBitQ index search parameters
 * @{
 */

/**
 * @brief Parameters to search a multi-vector IVF-RaBitQ index.
 */
struct search_params : cuvs::neighbors::search_params {
  /**
   * The number of anchors probed per query token, at most 256. The candidates of a query are the
   * documents in the posting lists of the anchors its tokens probe. A query has at most 131072
   * candidates: when its lists hold more documents, those of the smallest ids are kept and the
   * search logs a warning, so `n_lists` should grow with the number of documents.
   */
  uint32_t n_probes = 2;
  /**
   * The number of candidates of a query that are scored with the token codes. All candidates are
   * first ranked by their anchor-level score, which needs the distinct anchors of a document
   * only; the best `n_shortlist` are scored token by token. It must be at least `k`.
   */
  uint32_t n_shortlist = 128;
  /**
   * The number of bits per coordinate of a query token in the estimate of its inner products with
   * the token codes, in [1, 8].
   */
  uint32_t query_bits = 4;
  /**
   * The number of documents of a query that the search with the dataset reranks with the token
   * vectors: the documents of the largest estimated similarities. It must be in
   * [`k`, `n_shortlist`].
   */
  uint32_t n_finalists = 32;
  /**
   * The width of the bands of the search with the dataset. The band of a query token in a
   * finalist holds the tokens whose estimated inner product is within `band_epsilon` error
   * bounds of the largest one of the document; a larger value makes it less likely that the band
   * misses the best match of the query token and adds tokens to rerank. The error bounds are
   * those of query tokens of unit norm.
   */
  float band_epsilon = 2.0f;
  /**
   * The largest number of tokens of a band, in [1, 255]. A band of more tokens keeps the ones of
   * the largest estimated inner products.
   */
  uint32_t max_band_size = 32;
  /**
   * The largest number of query tokens that are searched at once. The queries are split into
   * batches of whole queries. A batch needs about `n_lists` bytes of workspace per query token
   * and 8 bytes per candidate of a query; it is made smaller when the free workspace does not
   * allow that.
   */
  int64_t max_query_tokens_per_batch = int64_t{1} << 14;
};
/**
 * @}
 */

static_assert(std::is_aggregate_v<index_params>);
static_assert(std::is_aggregate_v<search_params>);

/**
 * @defgroup multi_ivf_rabitq_cpp_index Multi-vector IVF-RaBitQ index
 * @{
 */

/**
 * @brief Multi-vector IVF-RaBitQ index.
 *
 * The index owns the following device arrays (`n_tokens` is the number of token vectors of all
 * documents, `n_words = padded_dim / 32`):
 *  - `centers` [n_lists, dim]: the anchors.
 *  - `doc_offsets` [n_docs + 1]: document `d` owns the tokens `doc_offsets[d] ..
 *    doc_offsets[d + 1] - 1`.
 *  - `token_labels` [n_tokens]: the anchor of every token.
 *  - `token_codes` [n_tokens, n_words]: the 1-bit RaBitQ code of every token's residual in the
 *    rotated space, bit `j % 32` of word `j / 32` is coordinate `j`.
 *  - `token_scales` [n_tokens]: the scale `s` of every code. Coordinate `j` of the rotated
 *    residual is estimated as `s * (bit_j - 0.5)`.
 *  - `token_error_bounds` [n_tokens]: the error bound `w` of every code. The estimate of the
 *    inner product of the residual with a unit vector is unbiased, and its error stays within a
 *    multiple of `w` with high probability.
 *  - `doc_label_offsets` [n_docs + 1], `doc_labels`: the distinct anchors of every document in
 *    ascending order, padded to a multiple of four with the last of them.
 *  - `list_offsets` [n_lists + 1], `list_docs`: the posting list of every anchor, the documents
 *    with at least one token assigned to it in ascending order.
 *
 * The token arrays are in the order of the dataset, not grouped by anchor: the tokens of a
 * document are contiguous, and the search reads the codes of a candidate as one range.
 */
struct index : cuvs::neighbors::index {
  using index_params_type  = ivf_rabitq::index_params;
  using search_params_type = ivf_rabitq::search_params;

 public:
  index(const index&)            = delete;
  index(index&&)                 = default;
  index& operator=(const index&) = delete;
  index& operator=(index&&)      = default;
  ~index()                       = default;

  /** @brief Construct an empty index. It needs to be populated by `build` or `deserialize`. */
  explicit index(raft::resources const& res);

  /** Distance metric used for the token similarity. */
  cuvs::distance::DistanceType metric() const noexcept;
  /** Dimensionality of the token vectors. */
  uint32_t dim() const noexcept;
  /** Number of anchors. */
  uint32_t n_lists() const noexcept;
  /** Number of documents. */
  int64_t size() const noexcept;
  /** Number of token vectors of all documents. */
  int64_t n_tokens() const noexcept;
  /** Number of 32-bit words of one token code. */
  uint32_t n_code_words() const noexcept;

  /** The RaBitQ quantizer (random rotation and encoder) of the token codes. */
  const cuvs::preprocessing::quantize::rabitq::quantizer<float>& quantizer() const noexcept;
  /** Anchors [n_lists, dim]. */
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers() const noexcept;
  /** Token range of every document [n_docs + 1]. */
  raft::device_vector_view<const int64_t, int64_t> doc_offsets() const noexcept;
  /** Anchor of every token [n_tokens]. */
  raft::device_vector_view<const uint32_t, int64_t> token_labels() const noexcept;
  /** 1-bit RaBitQ code of every token [n_tokens, n_code_words]. */
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> token_codes() const noexcept;
  /** Scale of every token code [n_tokens]. */
  raft::device_vector_view<const float, int64_t> token_scales() const noexcept;
  /** Error bound of every token code [n_tokens]. */
  raft::device_vector_view<const float, int64_t> token_error_bounds() const noexcept;
  /** Range of every document in `doc_labels` [n_docs + 1]. */
  raft::device_vector_view<const int64_t, int64_t> doc_label_offsets() const noexcept;
  /**
   * Distinct anchors of every document, ascending inside a document and padded to a multiple of
   * four with the last of them.
   */
  raft::device_vector_view<const uint32_t, int64_t> doc_labels() const noexcept;
  /** Range of every anchor in `list_docs` [n_lists + 1]. */
  raft::device_vector_view<const int64_t, int64_t> list_offsets() const noexcept;
  /** Documents of every posting list, ascending inside a list. */
  raft::device_vector_view<const uint32_t, int64_t> list_docs() const noexcept;

 private:
  friend struct detail::index_access;

  cuvs::preprocessing::quantize::rabitq::quantizer<float> quantizer_;
  raft::device_matrix<float, int64_t, raft::row_major> centers_;
  raft::device_vector<int64_t, int64_t> doc_offsets_;
  raft::device_vector<uint32_t, int64_t> token_labels_;
  raft::device_matrix<uint32_t, int64_t, raft::row_major> token_codes_;
  raft::device_vector<float, int64_t> token_scales_;
  raft::device_vector<float, int64_t> token_error_bounds_;
  raft::device_vector<int64_t, int64_t> doc_label_offsets_;
  raft::device_vector<uint32_t, int64_t> doc_labels_;
  raft::device_vector<int64_t, int64_t> list_offsets_;
  raft::device_vector<uint32_t, int64_t> list_docs_;
  // 8-bit rows of the anchors for the integer scoring kernels, derived from `centers_`.
  raft::device_matrix<int8_t, int64_t, raft::row_major> anchor_codes_;
  raft::device_matrix<int8_t, int64_t, raft::row_major> anchor_sample_codes_;
  float anchor_code_scale_{1.0f};
  int32_t anchor_score_multiplier_{0};
  // Number of tokens of the longest document, derived from `doc_offsets_`.
  int64_t max_doc_tokens_{0};
};
/**
 * @}
 */

/**
 * @defgroup multi_ivf_rabitq_cpp_index_build Multi-vector IVF-RaBitQ index build
 * @{
 */

/**
 * @brief Build the index from a multi-vector dataset.
 *
 * The dataset is one matrix of token vectors and one vector of offsets: document `d` owns the
 * rows `doc_offsets[d] .. doc_offsets[d + 1] - 1` of `tokens`. `doc_offsets` is the row pointer
 * array (`indptr`) of a CSR matrix whose rows are the documents and whose values are the token
 * vectors: it has one element more than the number of documents, starts at 0, ends at the number
 * of rows of `tokens`, and does not decrease. A document may be empty.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // use default index parameters
 *   multi::ivf_rabitq::index_params index_params;
 *   // create and fill the index from [n_tokens, dim] token vectors of n_docs documents
 *   auto index = multi::ivf_rabitq::build(res, index_params, tokens, doc_offsets);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params configure the index building
 * @param[in] tokens a device matrix view to the row-major token vectors [n_tokens, dim]
 * @param[in] doc_offsets a device vector view to the token range of every document [n_docs + 1]
 * @return the constructed multi-vector IVF-RaBitQ index
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
           raft::device_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index;

/**
 * @brief Build the index from a multi-vector dataset of half-precision token vectors.
 *
 * See the float overload for the description of the dataset format.
 *
 * @param[in] res raft resources
 * @param[in] params configure the index building
 * @param[in] tokens a device matrix view to the row-major token vectors [n_tokens, dim]
 * @param[in] doc_offsets a device vector view to the token range of every document [n_docs + 1]
 * @return the constructed multi-vector IVF-RaBitQ index
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
           raft::device_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index;

/**
 * @brief Build the index from a multi-vector dataset in host memory.
 *
 * The token vectors are copied to the device `index_params::max_tokens_per_batch` rows at a time,
 * so the dataset does not need to fit in device memory. See the device overload for the
 * description of the dataset format.
 *
 * @param[in] res raft resources
 * @param[in] params configure the index building
 * @param[in] tokens a host matrix view to the row-major token vectors [n_tokens, dim]
 * @param[in] doc_offsets a host vector view to the token range of every document [n_docs + 1]
 * @return the constructed multi-vector IVF-RaBitQ index
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
           raft::host_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index;

/**
 * @brief Build the index from a multi-vector dataset of half-precision token vectors in host
 * memory.
 *
 * See the float host overload for the batching and the device overload for the description of the
 * dataset format.
 *
 * @param[in] res raft resources
 * @param[in] params configure the index building
 * @param[in] tokens a host matrix view to the row-major token vectors [n_tokens, dim]
 * @param[in] doc_offsets a host vector view to the token range of every document [n_docs + 1]
 * @return the constructed multi-vector IVF-RaBitQ index
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
           raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
           raft::host_vector_view<const int64_t, int64_t> doc_offsets)
  -> cuvs::neighbors::multi::ivf_rabitq::index;
/**
 * @}
 */

/**
 * @defgroup multi_ivf_rabitq_cpp_serialize Multi-vector IVF-RaBitQ index serialize
 * @{
 */

/**
 * @brief Save the index to a file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <cuvs/neighbors/multi/ivf_rabitq.hpp>
 *
 * raft::resources res;
 * // create an index with `auto index = multi::ivf_rabitq::build(...);`
 * cuvs::neighbors::multi::ivf_rabitq::serialize(res, "/path/to/index", index);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] filename the file name for saving the index
 * @param[in] index multi-vector IVF-RaBitQ index
 */
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::multi::ivf_rabitq::index& index);

/**
 * @brief Write the index to an output stream.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res raft resources
 * @param[in] os output stream
 * @param[in] index multi-vector IVF-RaBitQ index
 */
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::multi::ivf_rabitq::index& index);

/**
 * @brief Load an index from a file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <cuvs/neighbors/multi/ivf_rabitq.hpp>
 *
 * raft::resources res;
 * cuvs::neighbors::multi::ivf_rabitq::index index(res);
 * cuvs::neighbors::multi::ivf_rabitq::deserialize(res, "/path/to/index", &index);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] filename the name of the file that stores the index
 * @param[out] index multi-vector IVF-RaBitQ index
 */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::multi::ivf_rabitq::index* index);

/**
 * @brief Load an index from an input stream.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res raft resources
 * @param[in] is input stream
 * @param[out] index multi-vector IVF-RaBitQ index
 */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::multi::ivf_rabitq::index* index);
/**
 * @}
 */

/**
 * @defgroup multi_ivf_rabitq_cpp_index_search Multi-vector IVF-RaBitQ index search
 * @{
 */

/**
 * @brief Search the index with multi-vector queries.
 *
 * The queries are one matrix of token vectors and one vector of offsets, like the dataset of
 * build(): query `q` owns the rows `query_offsets[q] .. query_offsets[q + 1] - 1` of
 * `query_tokens`. The queries may have different numbers of tokens.
 *
 * The returned `distances` are estimates of the Chamfer similarity from the token codes of the
 * index, larger is more similar, and every row is sorted from the most similar document. A query
 * with fewer than `k` candidates gets the neighbor `-1` in its last columns. Re-score the
 * neighbors with the original token vectors when exact similarities are needed.
 *
 * The search computes its scores as 8-bit matrix products on the tensor cores: it requires a GPU
 * of compute capability 8.0 or newer.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   multi::ivf_rabitq::search_params search_params;
 *   search_params.n_probes = 4;
 *   auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
 *   auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
 *   multi::ivf_rabitq::search(res, search_params, index, query_tokens, query_offsets,
 *                             neighbors.view(), distances.view());
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index multi-vector IVF-RaBitQ index
 * @param[in] query_tokens a device matrix view to the row-major query token vectors
 *            [n_query_tokens, index.dim()]
 * @param[in] query_offsets a device vector view to the token range of every query [n_queries + 1]
 * @param[out] neighbors a device matrix view to the documents of the neighbors [n_queries, k]
 * @param[out] distances a device matrix view to the estimated similarities of the neighbors
 *             [n_queries, k]
 */
void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Search the index with multi-vector queries of half-precision token vectors.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index multi-vector IVF-RaBitQ index
 * @param[in] query_tokens a device matrix view to the row-major query token vectors
 *            [n_query_tokens, index.dim()]
 * @param[in] query_offsets a device vector view to the token range of every query [n_queries + 1]
 * @param[out] neighbors a device matrix view to the documents of the neighbors [n_queries, k]
 * @param[out] distances a device matrix view to the estimated similarities of the neighbors
 *             [n_queries, k]
 */
void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Search the index and rerank the best documents with the token vectors of the dataset in
 * host memory.
 *
 * The search first estimates the Chamfer similarities from the token codes of the index like the
 * search without a dataset and keeps the `params.n_finalists` documents of the largest estimates
 * of every query, its finalists. The Chamfer similarity of a query and a finalist is the sum,
 * over the query tokens, of the largest inner product with a token of the document, so the token
 * vectors are needed only where this best match can be. The estimate of an inner product from a
 * token code has an error bound that is stored with the code. For a query token `q` and a
 * finalist whose token `l` has the largest estimate `est(q, l)`, the band of `q` holds the tokens
 * `j` of the document with
 *
 *   est(q, l) - est(q, j) <= band_epsilon * sqrt(w_l^2 + w_j^2) + delta_l + delta_j
 *
 * where `w` is the error bound of a code and `delta` covers the rounding of the stored score of
 * `q` with the anchor of a token. A token outside of the band has a smaller inner product with
 * `q` than `l` with high probability. A band of more than `params.max_band_size` tokens keeps the
 * ones of the largest estimates.
 *
 * The bands are found on the device and go to the host as token ids. The host computes the inner
 * products of every query token with the tokens of its band from `dataset`, and the neighbors
 * are the `k` finalists of the largest sums of the best inner products. A best match that its
 * band misses lowers the similarity of its document and never raises one. The host works on the
 * bands of one batch of queries while the device searches the next batch (see
 * `params.max_query_tokens_per_batch`), with the OpenMP threads of the caller.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // `dataset` is the host matrix of the token vectors the index was built from
 *   multi::ivf_rabitq::search_params search_params;
 *   search_params.n_finalists = 32;
 *   auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
 *   auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
 *   multi::ivf_rabitq::search(res, search_params, index, dataset, query_tokens, query_offsets,
 *                             neighbors.view(), distances.view());
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index multi-vector IVF-RaBitQ index
 * @param[in] dataset a host matrix view to the row-major token vectors the index was built from
 *            [n_tokens, index.dim()]
 * @param[in] query_tokens a device matrix view to the row-major query token vectors
 *            [n_query_tokens, index.dim()]
 * @param[in] query_offsets a device vector view to the token range of every query [n_queries + 1]
 * @param[out] neighbors a device matrix view to the documents of the neighbors [n_queries, k]
 * @param[out] distances a device matrix view to the similarities of the neighbors [n_queries, k]
 */
void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/**
 * @brief Search the index and rerank the best documents with the half-precision token vectors of
 * the dataset in host memory.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index multi-vector IVF-RaBitQ index
 * @param[in] dataset a host matrix view to the row-major token vectors the index was built from
 *            [n_tokens, index.dim()]
 * @param[in] query_tokens a device matrix view to the row-major query token vectors
 *            [n_query_tokens, index.dim()]
 * @param[in] query_offsets a device vector view to the token range of every query [n_queries + 1]
 * @param[out] neighbors a device matrix view to the documents of the neighbors [n_queries, k]
 * @param[out] distances a device matrix view to the similarities of the neighbors [n_queries, k]
 */
void search(raft::resources const& res,
            const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
            const cuvs::neighbors::multi::ivf_rabitq::index& index,
            raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
            raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
            raft::device_vector_view<const int64_t, int64_t> query_offsets,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);
/**
 * @}
 */

}  // namespace ivf_rabitq
}  // namespace multi
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
