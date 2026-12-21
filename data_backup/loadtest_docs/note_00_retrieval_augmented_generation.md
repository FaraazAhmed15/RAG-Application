# Retrieval augmented generation (note 1)

This document discusses retrieval augmented generation as used in the TraceRAG engine. Retrieval augmented generation matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements retrieval augmented generation with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how retrieval augmented generation interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for retrieval augmented generation are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
