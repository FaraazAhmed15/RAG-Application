# Cross-encoder reranking (note 2)

This document discusses cross-encoder reranking as used in the TraceRAG engine. Cross-encoder reranking matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements cross-encoder reranking with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how cross-encoder reranking interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for cross-encoder reranking are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
