"""Bootstrap a mechanism network from an allowlisted remote source.

This is an explicit operator action: it performs one approved fetch, induces a
mechanism from the evidence, and registers the mechanism in the network and in
memory.  After that, the deterministic agenda can ask for fresh evidence and
the scheduler resolves the matching source through the registry.
"""
from __future__ import annotations

import numpy as np

from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from .pipeline import DataResearchPipeline, DataResearchResult
from .remote import HttpTransport
from .sources import SourceRegistry


def bootstrap_from_source(
    registry: SourceRegistry,
    source_name: str,
    network: MechanismNetwork,
    memory: MemoryStore,
    *,
    transport: HttpTransport | None = None,
    rng: np.random.Generator | None = None,
    stratify_by: str | None = None,
    max_nodes: int = 3,
    cap: int = 400,
    correlation_threshold: float = 0.999,
) -> DataResearchResult:
    """Fetch one source, induce a mechanism, and register it."""
    remote = registry.fetch(source_name, transport=transport)
    pipeline = DataResearchPipeline(
        remote.dataset, rng=rng, memory=memory,
        dataset_path=f"remote:{remote.snapshot.url}",
        stratify_by=stratify_by, max_nodes=max_nodes, cap=cap,
        correlation_threshold=correlation_threshold)
    result = pipeline.run()
    mechanism = result.mechanism
    if mechanism is None:
        raise RuntimeError(f"source {source_name!r} produced no mechanism")
    try:
        network.get(mechanism.id)
    except KeyError:
        network.add(mechanism)
    else:
        network.replace(mechanism.id, mechanism, reason="remote bootstrap")
    memory.put_mechanism(mechanism, tier=3, salience=1.0,
                         provenance=mechanism.domain)
    return result
