# Reciprocal rank fusion (note 1)

This document discusses reciprocal rank fusion as used in the TraceRAG engine. Reciprocal rank fusion matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements reciprocal rank fusion with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how reciprocal rank fusion interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for reciprocal rank fusion are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
