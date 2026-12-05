"""Security regression tests for the release 1.0 trust boundaries."""
import pytest

from nia.data import (
    ColumnSpec, DatasetSchema, RemotePolicy, RemoteSource, validate_url,
)
from nia.data.remote import RemoteFetchError
from nia.expression import Expr
from nia.memory import MemoryStore
from nia.research import DenyExternalActions
from nia.research.agenda import ResearchQuestion


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="security_toy",
        columns=[ColumnSpec("x", "m", role="input"),
                 ColumnSpec("y", "m", role="target")],
        target="y", source="test", license="test", citation="test")


@pytest.mark.parametrize("host", [
    "127.0.0.1", "localhost", "localhost.localdomain",
    "10.0.0.1", "192.168.1.5", "169.254.1.1", "::1", "0.0.0.0",
])
def test_remote_policy_rejects_private_and_loopback_hosts_by_default(host):
    with pytest.raises(ValueError):
        RemotePolicy(allowed_hosts=frozenset({host}))


def test_private_hosts_require_an_explicit_opt_in():
    policy = RemotePolicy(
        allowed_hosts=frozenset({"127.0.0.1"}), allow_private_hosts=True)
    parsed = validate_url("https://127.0.0.1/data.csv", policy)
    assert parsed.hostname == "127.0.0.1"


def test_validate_url_rejects_a_private_host_even_with_a_public_allowlist():
    policy = RemotePolicy(allowed_hosts=frozenset({"data.example.org"}))
    with pytest.raises(RemoteFetchError):
        validate_url("https://127.0.0.1/data.csv", policy)


def test_manifest_private_host_is_rejected_when_the_policy_is_built():
    source = RemoteSource(
        name="private", url="https://127.0.0.1/data.csv", schema=_schema(),
        license="test", citation="test")
    with pytest.raises(ValueError):
        source.policy()


def test_expression_deserialisation_rejects_unknown_operations():
    with pytest.raises(ValueError):
        Expr.from_dict({
            "kind": "binary", "op": "__import__",
            "left": {"kind": "const", "value": 1},
            "right": {"kind": "const", "value": 2},
        })
    with pytest.raises(KeyError):
        Expr.from_dict({"kind": "call", "name": "eval"})


def test_memory_search_is_parameterised_and_cannot_inject_sql():
    store = MemoryStore()
    store.put("a", 3, "mechanism", "ideal gas pressure",
              {"text": "thermodynamics"})
    results = store.search("' OR 1=1 --")
    assert store.stats()["total_items"] == 1
    assert all(item.id == "a" for item in results)


def test_default_approval_policy_denies_external_actions():
    class ExternalAdapter:
        is_external = True

    decision = DenyExternalActions().decide(
        ResearchQuestion("gather_evidence", "m", 1.0, ""),
        ExternalAdapter())
    assert not decision.approved
