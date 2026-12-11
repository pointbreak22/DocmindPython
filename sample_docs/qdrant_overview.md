# Qdrant Overview

Qdrant is an open-source vector database written in Rust. It stores vectors together with a JSON payload
and supports filtering on payload fields during search.

## Distance metrics

Qdrant supports cosine similarity, dot product, Euclidean and Manhattan distance.
Cosine similarity is the usual choice for normalized sentence embeddings.

## Indexing

Qdrant uses the HNSW graph algorithm for approximate nearest neighbour search.
HNSW trades a small amount of recall for a large speed-up compared with brute-force search.
