# Vector similarity search (note 1)

This document discusses vector similarity search as used in the TraceRAG engine. Vector similarity search matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements vector similarity search with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how vector similarity search interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for vector similarity search are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
