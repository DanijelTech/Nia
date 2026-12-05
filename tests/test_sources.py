import json
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nia.data import (
    ColumnSpec,
    DatasetSchema,
    RemoteDatasetAdapter,
    SourceRegistry,
)
from nia.data.io import CsvLayout
from nia.data.sources import (
    RemoteSource,
    load_source_manifest,
    nasa_power_daily_source,
    open_meteo_archive_source,
    retarget_source,
    usgs_water_source,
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
    assert source.layout.skip_missing_rows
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


def test_open_meteo_source_declares_canonical_names_and_layout():
    source = open_meteo_archive_source(52.52, 13.41, "2024-01-01", "2024-01-03")
    assert source.host == "archive-api.open-meteo.com"
    assert source.schema.target == "T2M"
    assert source.schema.column("T2M").unit == "degC"
    assert source.schema.column("T2M").role == "target"
    assert source.schema.column("RH2M").role == "input"
    assert source.schema.column("WS10M").unit == "m/s"
    assert source.layout is not None
    assert source.layout.header_prefix == "time,"
    assert source.layout.strip_header_units is True
    assert source.layout.keep_columns == ("T2M", "RH2M", "WS10M")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(source.url).query)
    assert query["hourly"] == [
        "temperature_2m,relative_humidity_2m,wind_speed_10m"]
    assert query["format"] == ["csv"]
    assert query["wind_speed_unit"] == ["ms"]


def test_open_meteo_source_rejects_unknown_variable_and_target():
    with pytest.raises(ValueError):
        open_meteo_archive_source(
            0.0, 0.0, "2024-01-01", "2024-01-02", hourly=("bogus",))
    with pytest.raises(ValueError):
        open_meteo_archive_source(
            0.0, 0.0, "2024-01-01", "2024-01-02", target="WS100M")


def test_usgs_source_declares_rdb_layout_and_rating_curve_schema():
    source = usgs_water_source(parameter_codes=("00060", "00065"))
    assert source.host == "waterservices.usgs.gov"
    assert source.schema.target == "discharge_cfs"
    assert source.schema.column("gage_height_ft").role == "input"
    assert source.layout is not None
    assert source.layout.delimiter == "\t"
    assert source.layout.header_prefix == "agency_cd"
    assert source.layout.skip_rows == 1
    assert source.layout.keep_columns == ("discharge_cfs", "gage_height_ft")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(source.url).query)
    assert query["format"] == ["rdb"]
    assert query["sites"] == ["01646500"]


def test_usgs_source_default_includes_multiple_parameters():
    source = usgs_water_source()
    names = [column.name for column in source.schema.columns]
    assert names == [
        "water_temp_c", "discharge_cfs", "gage_height_ft",
        "specific_conductance_us_cm"]
    assert source.schema.target == "discharge_cfs"
    assert source.layout is not None
    assert source.layout.keep_columns == tuple(names)


def test_usgs_source_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        usgs_water_source(parameter_codes=("00060",))
    with pytest.raises(ValueError):
        usgs_water_source(parameter_codes=("00060", "00060"))
    with pytest.raises(ValueError):
        usgs_water_source(parameter_codes=("00065", "00065"))
    with pytest.raises(ValueError):
        usgs_water_source(period="7D")


def test_retarget_source_changes_only_the_target_role():
    source = RemoteSource(
        name="toy",
        url="https://data.example.org/toy.csv",
        schema=DatasetSchema(
            name="toy", target="y",
            columns=[ColumnSpec("x", "m", "input"),
                     ColumnSpec("y", "m", "target"),
                     ColumnSpec("z", "m", "input")]),
        license="test",
        citation="test",
        layout=CsvLayout())
    derived = retarget_source(source, "z")
    assert derived.name == "toy__z"
    assert derived.schema.name == "toy__z"
    assert derived.schema.target == "z"
    assert derived.schema.column("z").role == "target"
    assert derived.schema.column("y").role == "input"
    assert derived.url == source.url
    assert derived.license == source.license


def test_load_source_manifest_declares_arbitrary_sources(tmp_path):
    manifest = {
        "sources": [{
            "name": "toy",
            "url": "https://data.example.org/toy.csv",
            "license": "test",
            "citation": "test",
            "schema": {
                "name": "toy",
                "target": "y",
                "columns": [
                    {"name": "x", "unit": "m", "role": "input",
                     "minimum": 0.0, "maximum": 10.0},
                    {"name": "y", "unit": "m", "role": "target"},
                ],
            },
            "layout": {"missing_values": ["-999"],
                       "keep_columns": ["x", "y"]},
        }],
    }
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    sources = load_source_manifest(path)
    assert len(sources) == 1
    source = sources[0]
    assert source.name == "toy"
    assert source.schema.target == "y"
    assert source.layout is not None
    assert source.layout.missing_values == frozenset({"-999"})
    assert source.layout.keep_columns == ("x", "y")


def test_catalog_manifest_loads_cross_domain_sources():
    path = (Path(__file__).resolve().parents[1]
            / "deploy" / "sources.catalog.json")
    sources = load_source_manifest(path)
    names = {source.name for source in sources}
    assert {"nasa_exoplanet", "noaa_co2", "owid_life_expectancy",
            "uniprot_human", "owid_gdp_per_capita", "owid_population",
            "who_life_expectancy", "pubchem_compounds", "uniprot_json",
            "owid_air_passengers"} <= names
    for source in sources:
        assert source.license
        assert source.citation
        assert source.layout is not None or source.json_layout is not None
        assert source.schema.columns
    who = next(source for source in sources
               if source.name == "who_life_expectancy")
    assert who.json_layout is not None
    assert who.json_layout.record_path == "value"


def test_remote_dataset_adapter_fetches_lazily_and_refreshes():
    transport = FakeTransport(b"x,y\n1,2\n3,4\n")
    adapter = RemoteDatasetAdapter(_source(), transport=transport)
    assert adapter.is_external is True
    assert adapter.can_intervene is False
    assert adapter.inputs == ["x"]
    assert adapter.output == "y"
    assert adapter.snapshot is None
    observed = adapter.observe(4, np.random.default_rng(0))
    assert len(observed["x"]) == 4
    assert transport.calls == ["https://data.example.org/toy.csv"]
    assert adapter.snapshot is not None
    adapter.refresh()
    assert adapter.snapshot is None
    adapter.observe(2, np.random.default_rng(1))
    assert len(transport.calls) == 2
    with pytest.raises(RuntimeError):
        adapter.run({"x": 1.0})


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
