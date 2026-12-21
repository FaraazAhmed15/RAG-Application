# Failure attribution (note 2)

This document discusses failure attribution as used in the TraceRAG engine. Failure attribution matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements failure attribution with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how failure attribution interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for failure attribution are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
