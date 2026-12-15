---
slug: api-reference/cpp-api-neighbors-multi-refine
---

# Refine

_Source header: `cuvs/neighbors/multi/refine.hpp`_

## Multi-vector refinement

<a id="neighbors-multi-refine"></a>
### neighbors::multi::refine

Re-rank the candidates of multi-vector queries by their exact Chamfer similarity.

```cpp
void refine(raft::resources const& res,
raft::device_matrix_view<const float, int64_t, raft::row_major> tokens,
raft::device_vector_view<const int64_t, int64_t> doc_offsets,
raft::device_matrix_view<const float, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

The similarity of a query and a document is the sum, over the query tokens, of the largest inner product between that query token and any token of the document. For every query the similarity to each of its `n_candidates` candidates is computed from the original token vectors and the `k` most similar documents are returned, sorted from the most similar one.

Example usage

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `tokens` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | device matrix of the token vectors of the dataset [n_tokens, dim] |
| `doc_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | token range of every document in `tokens` [n_docs + 1] |
| `query_tokens` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | device matrix of the token vectors of the queries [n_query_tokens, dim] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | token range of every query in `query_tokens` [n_queries + 1] |
| `neighbor_candidates` | in | `raft::device_matrix_view<const int64_t, int64_t, raft::row_major>` | documents of the candidates [n_queries, n_candidates], where n_candidates &gt;= k. A value outside of `[0, n_docs)` marks an empty slot. Empty slots and documents without tokens get the lowest similarity. |
| `indices` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | documents of the refined neighbors [n_queries, k]: the candidates in the order of their exact similarity |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | exact similarities of the refined neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::refine`

Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, for half precision token vectors.

```cpp
void refine(raft::resources const& res,
raft::device_matrix_view<const half, int64_t, raft::row_major> tokens,
raft::device_vector_view<const int64_t, int64_t> doc_offsets,
raft::device_matrix_view<const half, int64_t, raft::row_major> query_tokens,
raft::device_vector_view<const int64_t, int64_t> query_offsets,
raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

The inner products are accumulated in single precision.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `tokens` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | device matrix of the token vectors of the dataset [n_tokens, dim] |
| `doc_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | token range of every document in `tokens` [n_docs + 1] |
| `query_tokens` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | device matrix of the token vectors of the queries [n_query_tokens, dim] |
| `query_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | token range of every query in `query_tokens` [n_queries + 1] |
| `neighbor_candidates` | in | `raft::device_matrix_view<const int64_t, int64_t, raft::row_major>` | documents of the candidates [n_queries, n_candidates], where n_candidates &gt;= k. A value outside of `[0, n_docs)` marks an empty slot. Empty slots and documents without tokens get the lowest similarity. |
| `indices` | out | `raft::device_matrix_view<int64_t, int64_t, raft::row_major>` | documents of the refined neighbors [n_queries, k]: the candidates in the order of their exact similarity |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | exact similarities of the refined neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::refine`

Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, with the dataset in host memory.

```cpp
void refine(raft::resources const& res,
raft::host_matrix_view<const float, int64_t, raft::row_major> tokens,
raft::host_vector_view<const int64_t, int64_t> doc_offsets,
raft::host_matrix_view<const float, int64_t, raft::row_major> query_tokens,
raft::host_vector_view<const int64_t, int64_t> query_offsets,
raft::host_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
raft::host_matrix_view<int64_t, int64_t, raft::row_major> indices,
raft::host_matrix_view<float, int64_t, raft::row_major> distances);
```

The same refinement as the one of the device overloads, computed on the host with OpenMP threads. This is the overload for a dataset whose token vectors do not fit in device memory: every candidate takes one sequential read of its tokens.

Example usage

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `tokens` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | host matrix of the token vectors of the dataset [n_tokens, dim] |
| `doc_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | token range of every document in `tokens` [n_docs + 1] |
| `query_tokens` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | host matrix of the token vectors of the queries [n_query_tokens, dim] |
| `query_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | token range of every query in `query_tokens` [n_queries + 1] |
| `neighbor_candidates` | in | `raft::host_matrix_view<const int64_t, int64_t, raft::row_major>` | documents of the candidates [n_queries, n_candidates], where n_candidates &gt;= k. A value outside of `[0, n_docs)` marks an empty slot. Empty slots and documents without tokens get the lowest similarity. |
| `indices` | out | `raft::host_matrix_view<int64_t, int64_t, raft::row_major>` | documents of the refined neighbors [n_queries, k]: the candidates in the order of their exact similarity |
| `distances` | out | `raft::host_matrix_view<float, int64_t, raft::row_major>` | exact similarities of the refined neighbors [n_queries, k] |

**Returns**

`void`

**Additional overload:** `neighbors::multi::refine`

Re-rank the candidates of multi-vector queries by their exact Chamfer similarity, with half precision token vectors in host memory.

```cpp
void refine(raft::resources const& res,
raft::host_matrix_view<const half, int64_t, raft::row_major> tokens,
raft::host_vector_view<const int64_t, int64_t> doc_offsets,
raft::host_matrix_view<const half, int64_t, raft::row_major> query_tokens,
raft::host_vector_view<const int64_t, int64_t> query_offsets,
raft::host_matrix_view<const int64_t, int64_t, raft::row_major> neighbor_candidates,
raft::host_matrix_view<int64_t, int64_t, raft::row_major> indices,
raft::host_matrix_view<float, int64_t, raft::row_major> distances);
```

The inner products are accumulated in single precision.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `tokens` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | host matrix of the token vectors of the dataset [n_tokens, dim] |
| `doc_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | token range of every document in `tokens` [n_docs + 1] |
| `query_tokens` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | host matrix of the token vectors of the queries [n_query_tokens, dim] |
| `query_offsets` | in | `raft::host_vector_view<const int64_t, int64_t>` | token range of every query in `query_tokens` [n_queries + 1] |
| `neighbor_candidates` | in | `raft::host_matrix_view<const int64_t, int64_t, raft::row_major>` | documents of the candidates [n_queries, n_candidates], where n_candidates &gt;= k. A value outside of `[0, n_docs)` marks an empty slot. Empty slots and documents without tokens get the lowest similarity. |
| `indices` | out | `raft::host_matrix_view<int64_t, int64_t, raft::row_major>` | documents of the refined neighbors [n_queries, k]: the candidates in the order of their exact similarity |
| `distances` | out | `raft::host_matrix_view<float, int64_t, raft::row_major>` | exact similarities of the refined neighbors [n_queries, k] |

**Returns**

`void`
