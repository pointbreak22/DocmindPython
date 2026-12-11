# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) combines a search step with a language model.
First, the question is turned into an embedding and the most similar document chunks are retrieved.
Then the language model writes an answer using only those chunks, which reduces hallucinations
and lets the answer cite its sources.

## Why chunking matters

Documents are split into overlapping chunks of a few hundred characters.
Chunks that are too large dilute the embedding; chunks that are too small lose context.
An overlap between neighbouring chunks keeps sentences that cross a boundary searchable.
