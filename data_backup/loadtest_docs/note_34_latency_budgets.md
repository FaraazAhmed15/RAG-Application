# Latency budgets (note 2)

This document discusses latency budgets as used in the TraceRAG engine. Latency budgets matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements latency budgets with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how latency budgets interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for latency budgets are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
