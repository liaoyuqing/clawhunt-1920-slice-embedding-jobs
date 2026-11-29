"""Slice embedding pipeline.

Public entry points:
    embed_job.run_embed_job        incremental vectorisation of pending slices
    reembed_command.run_reembed    resumable full recompute after a model switch
    gateway_stub.StubEmbeddingGateway   deterministic adapter used by tests
"""