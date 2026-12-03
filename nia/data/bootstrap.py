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
from .dataset import Dataset
from .pipeline import DataResearchPipeline, DataResearchResult
from .remote import HttpTransport
from .sources import SourceRegistry, retarget_sources


def _register_result(result: DataResearchResult, network: MechanismNetwork,
                     memory: MemoryStore, reason: str) -> None:
    mechanism = result.mechanism
    if mechanism is None:
        raise RuntimeError("source produced no mechanism")
    try:
        network.get(mechanism.id)
    except KeyError:
        network.add(mechanism)
    else:
        network.replace(mechanism.id, mechanism, reason=reason)
    memory.put_mechanism(mechanism, tier=3, salience=1.0,
                         provenance=mechanism.domain)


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
    _register_result(result, network, memory, "remote bootstrap")
    return result


def bootstrap_targets_from_source(
    registry: SourceRegistry,
    source_name: str,
    network: MechanismNetwork,
    memory: MemoryStore,
    targets: tuple[str, ...] | None = None,
    *,
    transport: HttpTransport | None = None,
    rng: np.random.Generator | None = None,
    stratify_by: str | None = None,
    max_nodes: int = 3,
    cap: int = 400,
    correlation_threshold: float = 0.999,
) -> tuple[list[DataResearchResult], list[dict[str, str]]]:
    """Induce one mechanism per measured target of a source.

    Each target gets its own derived schema (same URL and layout), so one
    structured source can yield many mechanisms instead of exactly one.
    Failures are returned per target and do not abort the other targets.
    """
    source = registry.source(source_name)
    remote = registry.fetch(source_name, transport=transport)
    results: list[DataResearchResult] = []
    errors: list[dict[str, str]] = []
    for candidate in retarget_sources(source, targets):
        try:
            dataset = Dataset(
                name=candidate.schema.name,
                schema=candidate.schema,
                data=dict(remote.dataset.data),
                provenance=remote.dataset.provenance,
                metadata=dict(remote.dataset.metadata))
            pipeline = DataResearchPipeline(
                dataset, rng=rng, memory=memory,
                dataset_path=f"remote:{remote.snapshot.url}",
                stratify_by=stratify_by, max_nodes=max_nodes, cap=cap,
                correlation_threshold=correlation_threshold)
            result = pipeline.run()
            _register_result(
                result, network, memory,
                f"remote bootstrap {candidate.name}")
            results.append(result)
        except Exception as exc:
            errors.append({
                "source": candidate.name,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return results, errors
