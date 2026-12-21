# Embedding models (note 1)

This document discusses embedding models as used in the TraceRAG engine. Embedding models matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements embedding models with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how embedding models interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for embedding models are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
