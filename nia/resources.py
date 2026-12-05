"""Explicit resource budgets and admission checks.

The vision fixes the operating envelope at 32 GB RAM, 5 TB disk and 4 GB VRAM.
This module makes those limits executable: callers reserve against a budget,
and a memory store can check its on-disk footprint before a run proceeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

GIB = 1024 ** 3
TIB = 1024 ** 4


class ResourceError(RuntimeError):
    """Raised when a reservation would exceed the configured budget."""


@dataclass(frozen=True)
class ResourceBudget:
    ram_bytes: int = 32 * GIB
    disk_bytes: int = 5 * TIB
    vram_bytes: int = 4 * GIB

    def __post_init__(self) -> None:
        for name in ("ram_bytes", "disk_bytes", "vram_bytes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class BranchLimit:
    """Per-research-branch ceiling.

    A branch is a mechanism or question target.  When its step or time budget
    is exhausted, the scheduler stops funding it and the system reallocates
    effort instead of looping on one branch forever.
    """

    max_steps: int | None = 100
    max_seconds: float | None = 1800.0

    def __post_init__(self) -> None:
        if self.max_steps is not None and self.max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if self.max_seconds is not None and self.max_seconds <= 0.0:
            raise ValueError("max_seconds must be positive")


@dataclass
class ResourceGovernor:
    budget: ResourceBudget = field(default_factory=ResourceBudget)
    branch_limit: BranchLimit = field(default_factory=BranchLimit)
    _ram: int = 0
    _disk: int = 0
    _vram: int = 0
    _branches: dict[str, dict[str, float]] = field(default_factory=dict)

    def _check(self, ram_bytes: int = 0, disk_bytes: int = 0,
               vram_bytes: int = 0) -> None:
        if ram_bytes < 0 or disk_bytes < 0 or vram_bytes < 0:
            raise ValueError("resource reservations must be non-negative")
        if self._ram + ram_bytes > self.budget.ram_bytes:
            raise ResourceError("RAM budget exceeded")
        if self._disk + disk_bytes > self.budget.disk_bytes:
            raise ResourceError("disk budget exceeded")
        if self._vram + vram_bytes > self.budget.vram_bytes:
            raise ResourceError("VRAM budget exceeded")

    def check(self, ram_bytes: int = 0, disk_bytes: int = 0,
              vram_bytes: int = 0) -> None:
        """Check a hypothetical usage without committing it."""
        self._check(ram_bytes, disk_bytes, vram_bytes)

    def reserve(self, ram_bytes: int = 0, disk_bytes: int = 0,
                vram_bytes: int = 0) -> None:
        self._check(ram_bytes, disk_bytes, vram_bytes)
        self._ram += ram_bytes
        self._disk += disk_bytes
        self._vram += vram_bytes

    def release(self, ram_bytes: int = 0, disk_bytes: int = 0,
                vram_bytes: int = 0) -> None:
        if ram_bytes < 0 or disk_bytes < 0 or vram_bytes < 0:
            raise ValueError("resource releases must be non-negative")
        self._ram = max(0, self._ram - ram_bytes)
        self._disk = max(0, self._disk - disk_bytes)
        self._vram = max(0, self._vram - vram_bytes)

    def usage(self) -> dict[str, int]:
        return {"ram_bytes": self._ram, "disk_bytes": self._disk,
                "vram_bytes": self._vram}

    def check_path(self, path: str | Path) -> int:
        """Check that a file's size fits the disk budget and return it."""
        size = Path(path).stat().st_size
        self.check(disk_bytes=size)
        return size

    # -- research-branch budgets --------------------------------------------
    def branch_usage(self, branch: str) -> dict[str, float]:
        return dict(self._branches.get(
            branch, {"steps": 0.0, "seconds": 0.0}))

    def affordable(self, branch: str, steps: int = 1,
                   seconds: float = 0.0) -> bool:
        if steps < 0 or seconds < 0.0:
            raise ValueError("branch charges must be non-negative")
        usage = self.branch_usage(branch)
        limit = self.branch_limit
        if (limit.max_steps is not None
                and usage["steps"] + steps > limit.max_steps):
            return False
        if (limit.max_seconds is not None
                and usage["seconds"] + seconds > limit.max_seconds):
            return False
        return True

    def charge_branch(self, branch: str, steps: int = 1,
                      seconds: float = 0.0) -> dict[str, float]:
        if not self.affordable(branch, steps, seconds):
            raise ResourceError(
                f"research branch {branch!r} exhausted its budget: "
                f"{self.branch_usage(branch)} with limit "
                f"{self.branch_limit}")
        usage = self.branch_usage(branch)
        usage["steps"] += float(steps)
        usage["seconds"] += float(seconds)
        self._branches[branch] = usage
        return dict(usage)

    def record_branch_cost(self, branch: str, seconds: float) -> bool:
        """Record elapsed time after a step and report whether the branch is still affordable."""
        if seconds < 0.0:
            raise ValueError("branch cost must be non-negative")
        usage = self.branch_usage(branch)
        usage["seconds"] += float(seconds)
        self._branches[branch] = usage
        return self.affordable(branch, steps=0)

    def release_branch(self, branch: str) -> dict[str, float]:
        return self._branches.pop(branch, {})

    def branch_usage_all(self) -> dict[str, dict[str, float]]:
        return {branch: dict(usage) for branch, usage in self._branches.items()}
