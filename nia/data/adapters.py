"""Experiment adapters: simulation, historical data and callable experiments.

The adapter is the boundary between NIA and the source of observations.  A
simulation can generate new points, a historical dataset can only be sampled,
and a callable experiment can actually execute a requested point.  The
capability is explicit in ``can_intervene`` rather than silently assumed.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping

import numpy as np

from ..domains.base import TabularDomain
from .dataset import Dataset
from .remote import HttpTransport, RemoteDataset, RemoteSnapshot, fetch_dataset
from .sources import RemoteSource


class ExperimentAdapter(ABC):
    """Common interface for all observation sources."""

    @property
    def is_external(self) -> bool:
        """Whether ``run`` has effects outside this process."""
        return False

    @property
    @abstractmethod
    def inputs(self) -> list[str]:
        """Names of the controllable input columns."""

    @property
    @abstractmethod
    def output(self) -> str:
        """Name of the measured output column."""

    @property
    @abstractmethod
    def can_intervene(self) -> bool:
        """Whether ``run`` can execute a new experiment at a chosen point."""

    @abstractmethod
    def observe(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Collect ``n`` observations."""

    @abstractmethod
    def run(self, point: Mapping[str, float]) -> dict[str, float]:
        """Execute or look up one point and return the measured output."""


class SimulationAdapter(ExperimentAdapter):
    """Adapter over a :class:`TabularDomain` simulation."""

    def __init__(self, domain: TabularDomain) -> None:
        self.domain = domain

    @property
    def inputs(self) -> list[str]:
        return list(self.domain.inputs)

    @property
    def output(self) -> str:
        return self.domain.output

    @property
    def can_intervene(self) -> bool:
        return True

    def observe(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        return self.domain.sample(n, rng or np.random.default_rng(0))

    def run(self, point: Mapping[str, float]) -> dict[str, float]:
        values = {key: np.array([float(point[key])]) for key in self.domain.inputs}
        result = self.domain.predict_true(values)
        return {self.domain.output: float(np.asarray(result).reshape(-1)[0])}


class HistoricalDatasetAdapter(ExperimentAdapter):
    """Adapter over a fixed historical dataset.

    ``observe`` samples rows with replacement when ``n`` exceeds the number of
    available rows.  ``run`` is intentionally unsupported: a historical table
    cannot execute a counterfactual point.
    """

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    @property
    def inputs(self) -> list[str]:
        return self.dataset.inputs()

    @property
    def output(self) -> str:
        return self.dataset.schema.target

    @property
    def can_intervene(self) -> bool:
        return False

    def observe(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        rng = rng or np.random.default_rng(0)
        replace = n > self.dataset.n_rows
        index = rng.choice(self.dataset.n_rows, size=n, replace=replace)
        return {key: values[index].copy() for key, values in self.dataset.data.items()}

    def run(self, point: Mapping[str, float]) -> dict[str, float]:
        raise RuntimeError("a historical dataset cannot execute a new experiment")


class RemoteDatasetAdapter(ExperimentAdapter):
    """Lazy, read-only adapter over an allowlisted remote structured source.

    ``observe`` performs the network fetch on first use, so the approval gate
    runs before any request is made.  The adapter is external and cannot
    intervene: remote historical data supports evidence gathering, not ``do``.
    """

    def __init__(self, source: RemoteSource,
                 transport: HttpTransport | None = None,
                 cache: dict[str, RemoteDataset] | None = None) -> None:
        self.source = source
        self.transport = transport
        self._cache = cache
        self._dataset: Dataset | None = None
        self._snapshot: RemoteSnapshot | None = None

    @property
    def inputs(self) -> list[str]:
        return self.source.schema.inputs()

    @property
    def output(self) -> str:
        return self.source.schema.target

    @property
    def can_intervene(self) -> bool:
        return False

    @property
    def is_external(self) -> bool:
        return True

    @property
    def snapshot(self) -> RemoteSnapshot | None:
        return self._snapshot

    def load(self) -> Dataset:
        if self._dataset is None:
            remote = (self._cache.get(self.source.url)
                      if self._cache is not None else None)
            if remote is None:
                remote = fetch_dataset(
                    self.source.url, self.source.schema, self.source.policy(),
                    transport=self.transport, layout=self.source.layout,
                    suffix=self.source.format_suffix,
                    json_layout=self.source.json_layout)
                if self._cache is not None:
                    self._cache[self.source.url] = remote
            self._snapshot = remote.snapshot
            self._dataset = Dataset(
                name=self.source.schema.name,
                schema=self.source.schema,
                data=dict(remote.dataset.data),
                provenance=remote.dataset.provenance,
                metadata=dict(remote.dataset.metadata))
        return self._dataset

    def refresh(self) -> None:
        self._dataset = None
        self._snapshot = None

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        return HistoricalDatasetAdapter(self.load()).observe(n, rng)

    def run(self, point: Mapping[str, float]) -> dict[str, float]:
        raise RuntimeError(
            "a remote historical source cannot execute a new experiment")


class CallableExperimentAdapter(ExperimentAdapter):
    """Adapter around a user-supplied experiment function.

    The function receives a point with all input names and returns the measured
    output value.  ``observe`` samples uniform design points from the declared
    bounds and executes them, so this adapter performs real experiments.
    """

    def __init__(
        self,
        inputs: list[str],
        output: str,
        bounds: dict[str, tuple[float, float]],
        run_fn: Callable[[Mapping[str, float]], float],
    ) -> None:
        if not inputs:
            raise ValueError("an experiment needs at least one input")
        if set(bounds) != set(inputs):
            raise ValueError("bounds must provide exactly the declared inputs")
        self._inputs = list(inputs)
        self._output = output
        self._bounds = dict(bounds)
        self._run_fn = run_fn

    @property
    def inputs(self) -> list[str]:
        return list(self._inputs)

    @property
    def output(self) -> str:
        return self._output

    @property
    def can_intervene(self) -> bool:
        return True

    @property
    def is_external(self) -> bool:
        return True

    def observe(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        rng = rng or np.random.default_rng(0)
        columns: dict[str, np.ndarray] = {
            name: rng.uniform(*self._bounds[name], size=n) for name in self._inputs
        }
        measured = np.empty(n, dtype=float)
        for i in range(n):
            point = {name: float(columns[name][i]) for name in self._inputs}
            measured[i] = float(self._run_fn(point))
        columns[self._output] = measured
        return columns

    def run(self, point: Mapping[str, float]) -> dict[str, float]:
        missing = set(self._inputs) - set(point)
        if missing:
            raise KeyError(f"missing experiment inputs: {sorted(missing)}")
        return {self._output: float(self._run_fn(point))}
