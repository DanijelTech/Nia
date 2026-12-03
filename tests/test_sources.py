import urllib.parse
from typing import Any

import numpy as np
import pytest

from nia.data import ColumnSpec, DatasetSchema
from nia.data.io import CsvLayout
from nia.data.sources import (
    RemoteSource,
    SourceRegistry,
    nasa_power_daily_source,
)


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", "input", 0.0, 10.0),
                 ColumnSpec("y", "m", "target")],
        target="y",
    )


def _source(**overrides: Any) -> RemoteSource:
    values: dict[str, Any] = {
        "name": "toy",
        "url": "https://data.example.org/toy.csv",
        "schema": _schema(),
        "license": "CC BY 4.0",
        "citation": "Toy dataset.",
        "layout": CsvLayout(),
    }
    values.update(overrides)
    return RemoteSource(**values)


class FakeTransport:
    def __init__(self, body: bytes, content_type: str = "text/csv") -> None:
        self.body = body
        self.content_type = content_type
        self.calls: list[str] = []

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, dict[str, str], bytes]:
        self.calls.append(url)
        return url, {"content-type": self.content_type}, self.body


def test_source_requires_license_citation_and_a_host():
    with pytest.raises(ValueError):
        _source(license="")
    with pytest.raises(ValueError):
        _source(citation="")
    with pytest.raises(ValueError):
        _source(url="not-a-url")
    with pytest.raises(ValueError):
        _source(max_bytes=0)


def test_registry_rejects_empty_and_duplicate_sources():
    with pytest.raises(ValueError):
        SourceRegistry([])
    with pytest.raises(ValueError):
        SourceRegistry([_source(), _source()])


def test_registry_derives_the_allowlist_and_fetches():
    source = _source()
    registry = SourceRegistry([source])
    assert registry.names() == ["toy"]
    assert source.host == "data.example.org"
    assert source.policy().allowed_hosts == frozenset({"data.example.org"})
    transport = FakeTransport(b"x,y\n1,2\n3,4\n")
    result = registry.fetch("toy", transport=transport)
    assert np.allclose(result.dataset.column("y"), [2.0, 4.0])
    assert transport.calls == ["https://data.example.org/toy.csv"]
    described = registry.describe()
    assert described[0]["license"] == "CC BY 4.0"
    assert described[0]["host"] == "data.example.org"


def test_registry_unknown_source_raises():
    registry = SourceRegistry([_source()])
    with pytest.raises(KeyError):
        registry.source("missing")


def test_nasa_power_source_declares_units_bounds_and_layout():
    source = nasa_power_daily_source(
        52.52, 13.4, "20240101", "20240110",
        parameters=("T2M", "RH2M", "WS10M", "ALLSKY_SFC_SW_DWN"),
        target="T2M")
    assert source.host == "power.larc.nasa.gov"
    assert source.schema.target == "T2M"
    assert source.schema.column("T2M").unit == "degC"
    assert source.schema.column("T2M").role == "target"
    assert source.schema.column("RH2M").unit == "%"
    assert source.schema.column("RH2M").role == "input"
    assert source.layout is not None
    assert source.layout.header_marker == "-END HEADER-"
    assert "-999" in source.layout.missing_values
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(source.url).query)
    assert query["parameters"] == ["T2M,RH2M,WS10M,ALLSKY_SFC_SW_DWN"]
    assert query["start"] == ["20240101"]
    assert query["end"] == ["20240110"]
    assert query["format"] == ["CSV"]
    assert query["header"] == ["true"]


def test_nasa_power_source_supports_verified_wind_levels():
    source = nasa_power_daily_source(
        52.52, 13.4, "20240101", "20240103",
        parameters=("WS2M", "WS10M", "WS50M"), target="WS10M")
    assert source.schema.column("WS2M").unit == "m/s"
    assert source.schema.column("WS50M").unit == "m/s"
    assert source.schema.column("WS2M").role == "input"
    assert source.schema.column("WS50M").role == "input"


def test_nasa_power_source_rejects_unknown_parameter_and_bad_dates():
    with pytest.raises(ValueError):
        nasa_power_daily_source(
            0.0, 0.0, "20240101", "20240110", parameters=("NOT_A_PARAM",))
    with pytest.raises(ValueError):
        nasa_power_daily_source(0.0, 0.0, "2024-01-01", "20240110")
    with pytest.raises(ValueError):
        nasa_power_daily_source(0.0, 0.0, "20240110", "20240101")
    with pytest.raises(ValueError):
        nasa_power_daily_source(
            0.0, 0.0, "20240101", "20240110",
            parameters=("T2M",), target="RH2M")
