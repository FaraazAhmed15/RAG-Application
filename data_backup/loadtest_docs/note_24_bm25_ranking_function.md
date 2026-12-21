# Bm25 ranking function (note 2)

This document discusses bm25 ranking function as used in the TraceRAG engine. Bm25 ranking function matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements bm25 ranking function with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how bm25 ranking function interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for bm25 ranking function are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
