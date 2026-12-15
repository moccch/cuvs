---
slug: api-reference/cpp-api-neighbors-multi-ivf-rabitq
---

# IVF Rabitq

_Source header: `cuvs/neighbors/multi/ivf_rabitq.hpp`_

## Multi-vector IVF-RaBitQ index build parameters

<a id="neighbors-multi-ivf-rabitq-index-params"></a>
### neighbors::multi::ivf_rabitq::index_params

Parameters to build a multi-vector IVF-RaBitQ index.

A multi-vector dataset stores every document as a set of token vectors. The similarity of a query (also a set of token vectors) and a document is the sum, over the query tokens, of the largest inner product between that query token and any token of the document (the late interaction score of ColBERT, also called MaxSim or Chamfer similarity).

The index clusters all document tokens into `n_lists` anchors (k-means centroids), stores for every token the id of its anchor and a 1-bit RaBitQ code of its residual, and keeps one posting list of document ids per anchor.

The similarity of two token vectors is their inner product.

```cpp
struct index_params {
  uint32_t n_lists;
  uint32_t kmeans_n_iters;
  uint32_t max_train_points_per_cluster;
  int64_t max_tokens_per_batch;
  uint64_t seed;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `uint32_t` | The number of anchors (k-means centroids of the document tokens), at most 2^24 - 32. |
| `kmeans_n_iters` | `uint32_t` | The number of iterations of the k-means training of the anchors. |
| `max_train_points_per_cluster` | `uint32_t` | The number of token vectors per anchor used to train the anchors. The training set is a uniform sample of `min(n_tokens, max_train_points_per_cluster * n_lists)` tokens. |
| `max_tokens_per_batch` | `int64_t` | The largest number of token vectors that are assigned and encoded at once. A smaller value lowers the peak device memory of the build. |
| `seed` | `uint64_t` | Seed of the random rotation of the RaBitQ quantizer and of the training sample. |

## Multi-vector IVF-RaBitQ index search parameters

<a id="neighbors-multi-ivf-rabitq-search-params"></a>
### neighbors::multi::ivf_rabitq::search_params

Parameters to search a multi-vector IVF-RaBitQ index.

```cpp
struct search_params : cuvs::neighbors::search_params {
  uint32_t n_probes;
  uint32_t n_shortlist;
  uint32_t query_bits;
  uint32_t n_finalists;
  float band_epsilon;
  uint32_t max_band_size;
  int64_t max_query_tokens_per_batch;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_probes` | `uint32_t` | The number of anchors probed per query token, at most 256. The candidates of a query are the documents in the posting lists of the anchors its tokens probe. A query has at most 131072 candidates: when its lists hold more documents, those of the smallest ids are kept and the search logs a warning, so `n_lists` should grow with the number of documents. |
| `n_shortlist` | `uint32_t` | The number of candidates of a query that are scored with the token codes. All candidates are first ranked by their anchor-level score, which needs the distinct anchors of a document only; the best `n_shortlist` are scored token by token. It must be at least `k`. |
| `query_bits` | `uint32_t` | The number of bits per coordinate of a query token in the estimate of its inner products with the token codes, in [1, 8]. |
| `n_finalists` | `uint32_t` | The number of documents of a query that the search with the dataset reranks with the token vectors: the documents of the largest estimated similarities. It must be in [`k`, `n_shortlist`]. |
| `band_epsilon` | `float` | The width of the bands of the search with the dataset. The band of a query token in a finalist holds the tokens whose estimated inner product is within `band_epsilon` error bounds of the largest one of the document; a larger value makes it less likely that the band misses the best match of the query token and adds tokens to rerank. The error bounds are those of query tokens of unit norm. |
| `max_band_size` | `uint32_t` | The largest number of tokens of a band, in [1, 255]. A band of more tokens keeps the ones of the largest estimated inner products. |
| `max_query_tokens_per_batch` | `int64_t` | The largest number of query tokens that are searched at once. The queries are split into batches of whole queries. A batch needs about `n_lists` bytes of workspace per query token and 8 bytes per candidate of a query; it is made smaller when the free workspace does not allow that. |

## Multi-vector IVF-RaBitQ index

<a id="neighbors-multi-ivf-rabitq-index"></a>
### neighbors::multi::ivf_rabitq::index

Multi-vector IVF-RaBitQ index.

The index owns the following device arrays (`n_tokens` is the number of token vectors of all documents, `n_words = padded_dim / 32`):

- `centers` [n_lists, dim]: the anchors.
- `doc_offsets` [n_docs + 1]: document `d` owns the tokens `doc_offsets[d] .. doc_offsets[d + 1] - 1`.
- `token_labels` [n_tokens]: the anchor of every token.
- `token_codes` [n_tokens, n_words]: the 1-bit RaBitQ code of every token's residual in the rotated space, bit `j % 32` of word `j / 32` is coordinate `j`.
- `token_scales` [n_tokens]: the scale `s` of every code. Coordinate `j` of the rotated residual is estimated as `s * (bit_j - 0.5)`.
- `token_error_bounds` [n_tokens]: the error bound `w` of every code. The estimate of the inner product of the residual with a unit vector is unbiased, and its error stays within a multiple of `w` with high probability.
- `doc_label_offsets` [n_docs + 1], `doc_labels`: the distinct anchors of every document in ascending order, padded to a multiple of four with the last of them.
- `list_offsets` [n_lists + 1], `list_docs`: the posting list of every anchor, the documents with at least one token assigned to it in ascending order.

The token arrays are in the order of the dataset, not grouped by anchor: the tokens of a document are contiguous, and the search reads the codes of a candidate as one range.

```cpp
struct index;
```

<a id="neighbors-multi-ivf-rabitq-index-index"></a>
### neighbors::multi::ivf_rabitq::index::index

Construct an empty index. It needs to be populated by `build` or `deserialize`.

```cpp
explicit index(raft::resources const& res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`explicit`

<a id="neighbors-multi-ivf-rabitq-index-metric"></a>
### neighbors::multi::ivf_rabitq::index::metric

Distance metric used for the token similarity.

```cpp
cuvs::distance::DistanceType metric() const noexcept;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-multi-ivf-rabitq-index-dim"></a>
### neighbors::multi::ivf_rabitq::index::dim

Dimensionality of the token vectors.

```cpp
uint32_t dim() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-multi-ivf-rabitq-index-n-lists"></a>
### neighbors::multi::ivf_rabitq::index::n_lists

Number of anchors.

```cpp
uint32_t n_lists() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-multi-ivf-rabitq-index-size"></a>
### neighbors::multi::ivf_rabitq::index::size

Number of documents.

```cpp
int64_t size() const noexcept;
```

**Returns**

`int64_t`

<a id="neighbors-multi-ivf-rabitq-index-n-tokens"></a>
### neighbors::multi::ivf_rabitq::index::n_tokens

Number of token vectors of all documents.

```cpp
int64_t n_tokens() const noexcept;
```

**Returns**

`int64_t`

<a id="neighbors-multi-ivf-rabitq-index-n-code-words"></a>
### neighbors::multi::ivf_rabitq::index::n_code_words

Number of 32-bit words of one token code.

```cpp
uint32_t n_code_words() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-multi-ivf-rabitq-index-quantizer"></a>
### neighbors::multi::ivf_rabitq::index::quantizer

The RaBitQ quantizer (random rotation and encoder) of the token codes.

```cpp
const cuvs::preprocessing::quantize::rabitq::quantizer<float>& quantizer() const noexcept;
```

**Returns**

[`const cuvs::preprocessing::quantize::rabitq::quantizer<float>&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-quantizer)

<a id="neighbors-multi-ivf-rabitq-index-centers"></a>
### neighbors::multi::ivf_rabitq::index::centers

Anchors [n_lists, dim].

```cpp
raft::device_matrix_view<const float, int64_t, raft::row_major> centers() const noexcept;
```

**Returns**

`raft::device_matrix_view<const float, int64_t, raft::row_major>`

<a id="neighbors-multi-ivf-rabitq-index-doc-offsets"></a>
### neighbors::multi::ivf_rabitq::index::doc_offsets

Token range of every document [n_docs + 1].

```cpp
raft::device_vector_view<const int64_t, int64_t> doc_offsets() const noexcept;
```

**Returns**

`raft::device_vector_view<const int64_t, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-token-labels"></a>
### neighbors::multi::ivf_rabitq::index::token_labels

Anchor of every token [n_tokens].

```cpp
raft::device_vector_view<const uint32_t, int64_t> token_labels() const noexcept;
```

**Returns**

`raft::device_vector_view<const uint32_t, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-token-codes"></a>
### neighbors::multi::ivf_rabitq::index::token_codes

1-bit RaBitQ code of every token [n_tokens, n_code_words].

```cpp
raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> token_codes() const noexcept;
```

**Returns**

`raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>`

<a id="neighbors-multi-ivf-rabitq-index-token-scales"></a>
### neighbors::multi::ivf_rabitq::index::token_scales

Scale of every token code [n_tokens].

```cpp
raft::device_vector_view<const float, int64_t> token_scales() const noexcept;
```

**Returns**

`raft::device_vector_view<const float, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-token-error-bounds"></a>
### neighbors::multi::ivf_rabitq::index::token_error_bounds

Error bound of every token code [n_tokens].

```cpp
raft::device_vector_view<const float, int64_t> token_error_bounds() const noexcept;
```

**Returns**

`raft::device_vector_view<const float, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-doc-label-offsets"></a>
### neighbors::multi::ivf_rabitq::index::doc_label_offsets

Range of every document in `doc_labels` [n_docs + 1].

```cpp
raft::device_vector_view<const int64_t, int64_t> doc_label_offsets() const noexcept;
```

**Returns**

`raft::device_vector_view<const int64_t, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-doc-labels"></a>
### neighbors::multi::ivf_rabitq::index::doc_labels

Distinct anchors of every document, ascending inside a document and padded to a multiple of

```cpp
raft::device_vector_view<const uint32_t, int64_t> doc_labels() const noexcept;
```

four with the last of them.

**Returns**

`raft::device_vector_view<const uint32_t, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-list-offsets"></a>
### neighbors::multi::ivf_rabitq::index::list_offsets

Range of every anchor in `list_docs` [n_lists + 1].

```cpp
raft::device_vector_view<const int64_t, int64_t> list_offsets() const noexcept;
```

**Returns**

`raft::device_vector_view<const int64_t, int64_t>`

<a id="neighbors-multi-ivf-rabitq-index-list-docs"></a>
### neighbors::multi::ivf_rabitq::index::list_docs

Documents of every posting list, ascending inside a list.

```cpp
raft::device_vector_view<const uint32_t, int64_t> list_docs() const noexcept;
```

**Returns**

`raft::device_vector_view<const uint32_t, int64_t>`

## Multi-vector IVF-RaBitQ index build

<a id="neighbors-multi-ivf-rabitq-build"></a>
### neighbors::multi::ivf_rabitq::build

Build the index from a multi-vector dataset.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
raft::device_vector_view<const int64_t, int64_t> doc_offsets)
-> cuvs::neighbors::multi::ivf_rabitq::index;
```

The dataset is one matrix of token vectors and one vector of offsets: document `d` owns the rows `doc_offsets[d] .. doc_offsets[d + 1] - 1` of `tokens`. `doc_offsets` is the row pointer array (`indptr`) of a CSR matrix whose rows are the documents and whose values are the token vectors: it has one element more than the number of documents, starts at 0, ends at the number of rows of `tokens`, and does not decrease. A document may be empty.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index-params) | configure the index building |
| `tokens` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a device matrix view to the row-major token vectors [n_tokens, dim] |
| `doc_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every document [n_docs + 1] |

**Returns**

[`cuvs::neighbors::multi::ivf_rabitq::index`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index)

**Additional overload:** `neighbors::multi::ivf_rabitq::build`

Build the index from a multi-vector dataset of half-precision token vectors.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
raft::device_vector_view<const int64_t, int64_t> doc_offsets)
-> cuvs::neighbors::multi::ivf_rabitq::index;
```

See the float overload for the description of the dataset format.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index-params) | configure the index building |
| `tokens` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | a device matrix view to the row-major token vectors [n_tokens, dim] |
| `doc_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every document [n_docs + 1] |

**Returns**

[`cuvs::neighbors::multi::ivf_rabitq::index`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index)

**Additional overload:** `neighbors::multi::ivf_rabitq::build`

Build the index from a multi-vector dataset in host memory.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
raft::host_vector_view<const int64_t, int64_t> doc_offsets)
-> cuvs::neighbors::multi::ivf_rabitq::index;
```

The token vectors are copied to the device `index_params::max_tokens_per_batch` rows at a time, so the dataset does not need to fit in device memory. See the device overload for the description of the dataset format.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index-params) | configure the index building |
| `tokens` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | a host matrix view to the row-major token vectors [n_tokens, dim] |
| `doc_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | a host vector view to the token range of every document [n_docs + 1] |

**Returns**

[`cuvs::neighbors::multi::ivf_rabitq::index`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index)

**Additional overload:** `neighbors::multi::ivf_rabitq::build`

Build the index from a multi-vector dataset of half-precision token vectors in host memory.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::index_params& params,
raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
raft::host_vector_view<const int64_t, int64_t> doc_offsets)
-> cuvs::neighbors::multi::ivf_rabitq::index;
```

See the float host overload for the batching and the device overload for the description of the dataset format.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index-params) | configure the index building |
| `tokens` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | a host matrix view to the row-major token vectors [n_tokens, dim] |
| `doc_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | a host vector view to the token range of every document [n_docs + 1] |

**Returns**

[`cuvs::neighbors::multi::ivf_rabitq::index`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index)

## Multi-vector IVF-RaBitQ index serialize

<a id="neighbors-multi-ivf-rabitq-serialize"></a>
### neighbors::multi::ivf_rabitq::serialize

Save the index to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const cuvs::neighbors::multi::ivf_rabitq::index& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |

**Returns**

`void`

**Additional overload:** `neighbors::multi::ivf_rabitq::serialize`

Write the index to an output stream.

```cpp
void serialize(raft::resources const& res,
std::ostream& os,
const cuvs::neighbors::multi::ivf_rabitq::index& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |

**Returns**

`void`

<a id="neighbors-multi-ivf-rabitq-deserialize"></a>
### neighbors::multi::ivf_rabitq::deserialize

Load an index from a file.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
cuvs::neighbors::multi::ivf_rabitq::index* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | out | [`cuvs::neighbors::multi::ivf_rabitq::index*`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |

**Returns**

`void`

**Additional overload:** `neighbors::multi::ivf_rabitq::deserialize`

Load an index from an input stream.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
cuvs::neighbors::multi::ivf_rabitq::index* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | input stream |
| `index` | out | [`cuvs::neighbors::multi::ivf_rabitq::index*`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |

**Returns**

`void`

## Multi-vector IVF-RaBitQ index search

<a id="neighbors-multi-ivf-rabitq-search"></a>
### neighbors::multi::ivf_rabitq::search

Search the index with multi-vector queries.

```cpp
void search(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
const cuvs::neighbors::multi::ivf_rabitq::index& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

The queries are one matrix of token vectors and one vector of offsets, like the dataset of build(): query `q` owns the rows `query_offsets[q] .. query_offsets[q + 1] - 1` of `query_tokens`. The queries may have different numbers of tokens.

The returned `distances` are estimates of the Chamfer similarity from the token codes of the index, larger is more similar, and every row is sorted from the most similar document. A query with fewer than `k` candidates gets the neighbor `-1` in its last columns. Re-score the neighbors with the original token vectors when exact similarities are needed.

The search computes its scores as 8-bit matrix products on the tensor cores: it requires a GPU of compute capability 8.0 or newer.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::search_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-search-params) | configure the search |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |
| `query_tokens` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a device matrix view to the row-major query token vectors [n_query_tokens, index.dim()] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every query [n_queries + 1] |
| `neighbors` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | a device matrix view to the documents of the neighbors [n_queries, k] |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a device matrix view to the estimated similarities of the neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::ivf_rabitq::search`

Search the index with multi-vector queries of half-precision token vectors.

```cpp
void search(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
const cuvs::neighbors::multi::ivf_rabitq::index& index,
raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::search_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-search-params) | configure the search |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |
| `query_tokens` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | a device matrix view to the row-major query token vectors [n_query_tokens, index.dim()] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every query [n_queries + 1] |
| `neighbors` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | a device matrix view to the documents of the neighbors [n_queries, k] |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a device matrix view to the estimated similarities of the neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::ivf_rabitq::search`

Search the index and rerank the best documents with the token vectors of the dataset in host memory.

```cpp
void search(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
const cuvs::neighbors::multi::ivf_rabitq::index& index,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

The search first estimates the Chamfer similarities from the token codes of the index like the search without a dataset and keeps the `params.n_finalists` documents of the largest estimates of every query, its finalists. The Chamfer similarity of a query and a finalist is the sum, over the query tokens, of the largest inner product with a token of the document, so the token vectors are needed only where this best match can be. The estimate of an inner product from a token code has an error bound that is stored with the code. For a query token `q` and a finalist whose token `l` has the largest estimate `est(q, l)`, the band of `q` holds the tokens `j` of the document with

est(q, l) - est(q, j) &lt;= band_epsilon * sqrt(w_l^2 + w_j^2) + delta_l + delta_j

where `w` is the error bound of a code and `delta` covers the rounding of the stored score of `q` with the anchor of a token. A token outside of the band has a smaller inner product with `q` than `l` with high probability. A band of more than `params.max_band_size` tokens keeps the ones of the largest estimates.

The bands are found on the device and go to the host as token ids. The host computes the inner products of every query token with the tokens of its band from `dataset`, and the neighbors are the `k` finalists of the largest sums of the best inner products. A best match that its band misses lowers the similarity of its document and never raises one. The host works on the bands of one batch of queries while the device searches the next batch (see `params.max_query_tokens_per_batch`), with the OpenMP threads of the caller.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::search_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-search-params) | configure the search |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | a host matrix view to the row-major token vectors the index was built from [n_tokens, index.dim()] |
| `query_tokens` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a device matrix view to the row-major query token vectors [n_query_tokens, index.dim()] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every query [n_queries + 1] |
| `neighbors` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | a device matrix view to the documents of the neighbors [n_queries, k] |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a device matrix view to the similarities of the neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::ivf_rabitq::search`

Search the index and rerank the best documents with the half-precision token vectors of the dataset in host memory.

```cpp
void search(raft::resources const& res,
const cuvs::neighbors::multi::ivf_rabitq::search_params& params,
const cuvs::neighbors::multi::ivf_rabitq::index& index,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::multi::ivf_rabitq::search_params&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-search-params) | configure the search |
| `index` | in | [`const cuvs::neighbors::multi::ivf_rabitq::index&`](/api-reference/cpp-api-neighbors-multi-ivf-rabitq#neighbors-multi-ivf-rabitq-index) | multi-vector IVF-RaBitQ index |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | a host matrix view to the row-major token vectors the index was built from [n_tokens, index.dim()] |
| `query_tokens` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | a device matrix view to the row-major query token vectors [n_query_tokens, index.dim()] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | a device vector view to the token range of every query [n_queries + 1] |
| `neighbors` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | a device matrix view to the documents of the neighbors [n_queries, k] |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a device matrix view to the similarities of the neighbors [n_queries, k] |

**Returns**

`void`
