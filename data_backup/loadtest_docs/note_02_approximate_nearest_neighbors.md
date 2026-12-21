# Approximate nearest neighbors (note 1)

This document discusses approximate nearest neighbors as used in the TraceRAG engine. Approximate nearest neighbors matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements approximate nearest neighbors with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how approximate nearest neighbors interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for approximate nearest neighbors are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
