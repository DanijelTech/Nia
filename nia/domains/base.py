"""Reference-domain interface used by the closed research loop."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..core.mechanism import Mechanism


@dataclass
class TabularDomain(ABC):
    """A domain exposing a true law, sampling and shifted environments."""

    name: str
    inputs: list[str]
    output: str
    bounds: dict[str, tuple[float, float]]
    noise_sd: float = 0.0

    @abstractmethod
    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """The domain's true law (used only to generate observations)."""

    @abstractmethod
    def ground_truth_mechanism(self) -> Mechanism:
        """The reference mechanism used for evaluation, never by the learner."""

    def sample(self, n: int, rng: np.random.Generator,
               bounds: dict[str, tuple[float, float]] | None = None) -> dict[str, np.ndarray]:
        if n < 0:
            raise ValueError("n must be non-negative")
        if bounds is None:
            b = self.bounds
        else:
            if set(bounds) != set(self.inputs):
                raise ValueError("bounds must provide exactly the domain inputs")
            b = bounds
        data = {k: rng.uniform(lo, hi, size=n) for k, (lo, hi) in b.items()}
        data[self.output] = self._true(data) + rng.normal(0.0, self.noise_sd, size=n)
        return data

    def environments(self, n_per_env: int, rng: np.random.Generator,
                     n_envs: int = 4) -> list[dict[str, np.ndarray]]:
        """Shift and rescale each input range to create distinct environments."""
        envs = []
        factors = np.linspace(0.6, 1.6, n_envs)
        for i, f in enumerate(factors):
            bounds = {}
            for k, (lo, hi) in self.bounds.items():
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * (0.5 + 0.35 * i)
                bounds[k] = (max(lo, mid - half * f), min(hi, mid + half * f))
            envs.append(self.sample(n_per_env, rng, bounds))
        return envs

    def design_grid(self, per_dim: int = 5) -> list[dict[str, float]]:
        if per_dim < 1:
            raise ValueError("per_dim must be at least 1")
        axes = [np.linspace(lo, hi, per_dim) for lo, hi in (self.bounds[k] for k in self.inputs)]
        mesh = np.meshgrid(*axes, indexing="ij")
        points = np.stack([m.ravel() for m in mesh], axis=1)
        return [{k: float(v) for k, v in zip(self.inputs, row)} for row in points]

    def predict_true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return self._true(inputs)
