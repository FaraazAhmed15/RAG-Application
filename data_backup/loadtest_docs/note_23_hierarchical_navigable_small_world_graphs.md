# Hierarchical navigable small world graphs (note 2)

This document discusses hierarchical navigable small world graphs as used in the TraceRAG engine. Hierarchical navigable small world graphs matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements hierarchical navigable small world graphs with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how hierarchical navigable small world graphs interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for hierarchical navigable small world graphs are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
