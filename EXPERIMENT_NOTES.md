# Experiment notes

## Pipeline

- Query/document/judgment loading is implemented in the original notebook.
- Documents are chunked with a maximum token length of 512 and stride 100.
- BM25 indexes lowercased whitespace-tokenized chunks.
- InLegalBERT embeddings are produced by mean pooling transformer hidden states and normalizing vectors.
- Candidate retrieval unions the top 300 BM25 chunks and top 300 dense chunks in the final demo path.
- Chunk scores are aggregated to document scores by retaining the highest-scoring chunk per document.
- The combined score uses 0.6 × normalized BM25 + 0.4 × dense similarity.

## Evaluation cautions

The notebook reports:
- A full 50-query evaluation for the baseline hybrid pipeline (MRR 0.129, P@5 0.028).
- A separate 10-query held-out comparison between InLegalBERT and E5-Large (MRR 0.145 vs 0.138; P@5 0.040 for both).

These figures come from different notebook evaluation cells and must be labelled separately. Do not present them as a single controlled comparison across the same sample.

## Fine-tuning

The notebook creates query/positive/negative triplets from the first 40 queries, uses triplet margin loss, and saves checkpoints to Kaggle's working directory. The notebook's output includes a recorded best loss of 0.1143. This loss is an optimization metric, not evidence that retrieval quality improved; compare held-out retrieval metrics before claiming a quality gain.
