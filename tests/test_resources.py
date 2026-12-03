import pytest

from nia.memory import MemoryStore
from nia.resources import ResourceBudget, ResourceError, ResourceGovernor


def test_budget_validation_and_reservation():
    budget = ResourceBudget(ram_bytes=100, disk_bytes=200, vram_bytes=50)
    governor = ResourceGovernor(budget)
    governor.reserve(ram_bytes=60, disk_bytes=100, vram_bytes=20)
    assert governor.usage() == {"ram_bytes": 60, "disk_bytes": 100, "vram_bytes": 20}
    with pytest.raises(ResourceError):
        governor.reserve(ram_bytes=50)
    governor.release(ram_bytes=60)
    governor.reserve(ram_bytes=40)
    assert governor.usage()["ram_bytes"] == 40
    with pytest.raises(ValueError):
        ResourceBudget(ram_bytes=0)
    with pytest.raises(ValueError):
        governor.reserve(ram_bytes=-1)


def test_memory_store_enforces_disk_budget(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.put("a", 1, "mechanism", "a", {"payload": "x" * 100})
    size = store.disk_bytes()
    assert size > 0
    governor = ResourceGovernor(ResourceBudget(
        ram_bytes=1000, disk_bytes=max(size, 1), vram_bytes=1000))
    assert store.enforce_budget(governor) == size
    tiny = ResourceGovernor(ResourceBudget(
        ram_bytes=1000, disk_bytes=1, vram_bytes=1000))
    with pytest.raises(ResourceError):
        store.enforce_budget(tiny)
