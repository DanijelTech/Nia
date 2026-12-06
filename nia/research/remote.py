"""Resolve research questions to allowlisted remote evidence sources.

The resolver is the bridge between the deterministic agenda and the source
registry.  It selects a source only when the source schema covers the
mechanism's inputs and produces its output, so evidence is never gathered from
a source that measures different quantities.  When several sources qualify,
the one with the fewest extra columns wins, then the name.  Adapters are
created lazily and cached; ``refresh_all`` invalidates their snapshots so the
next observation fetches fresh evidence.
"""
from __future__ import annotations

from ..core.mechanism import Mechanism
from ..data.adapters import RemoteDatasetAdapter
from ..data.remote import HttpTransport, RemoteDataset
from ..data.sources import SourceRegistry
from .agenda import ResearchQuestion
from .execution import ExperimentAdapter


class RemoteSourceResolver:
    """Select the allowlisted source whose schema matches a mechanism."""

    _KINDS = {"gather_evidence", "test_prediction", "repair",
              "reduce_uncertainty", "falsify_aggressively",
              "probe_validity_boundary"}

    def __init__(self, registry: SourceRegistry,
                 transport: HttpTransport | None = None) -> None:
        self.registry = registry
        self.transport = transport
        self._adapters: dict[str, RemoteDatasetAdapter] = {}
        self._cache: dict[str, RemoteDataset] = {}

    @staticmethod
    def _signature(mechanism: Mechanism) -> tuple[tuple[str, ...], tuple[str, ...]]:
        inputs = tuple(sorted({name for law in mechanism.laws
                               for name in law.inputs}))
        outputs = tuple(sorted({name for law in mechanism.laws
                                for name in law.outputs}))
        return inputs, outputs

    def resolve(self, question: ResearchQuestion,
                mechanism: Mechanism) -> ExperimentAdapter | None:
        if question.kind not in self._KINDS:
            return None
        inputs, outputs = self._signature(mechanism)
        if len(outputs) != 1:
            return None
        required = set(inputs)
        candidates: list[tuple[int, str]] = []
        for name in self.registry.names():
            source = self.registry.source(name)
            source_inputs = set(source.schema.inputs())
            if (required <= source_inputs
                    and source.schema.target == outputs[0]):
                candidates.append((len(source_inputs - required), name))
        if not candidates:
            return None
        _, name = min(candidates)
        adapter = self._adapters.get(name)
        if adapter is None:
            adapter = RemoteDatasetAdapter(
                self.registry.source(name), transport=self.transport,
                cache=self._cache)
            self._adapters[name] = adapter
        return adapter

    def refresh_all(self) -> None:
        self._cache.clear()
        for adapter in self._adapters.values():
            adapter.refresh()

    def adapters(self) -> dict[str, RemoteDatasetAdapter]:
        return dict(self._adapters)
