"""Allowlisted structured evidence sources.

A source is data, not code: it declares its URL, schema, units, licence,
citation and text layout.  The registry derives the host allowlist from those
declarations, so adding a source is an explicit, auditable act rather than a
change to a global allowlist.

The NASA POWER factory builds a daily point source with the parameter names,
units and bounds published by the POWER API.  It does not invent units for an
unknown parameter: an unsupported name raises.
"""
from __future__ import annotations

import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .io import CsvLayout
from .remote import HttpTransport, RemoteDataset, RemotePolicy, fetch_dataset
from .schema import ColumnSpec, DatasetSchema

DEFAULT_MAX_BYTES = 64 * 1024 * 1024

_NASA_POWER_UNITS: dict[str, str] = {
    "T2M": "degC",
    "T2M_MAX": "degC",
    "T2M_MIN": "degC",
    "T2MDEW": "degC",
    "RH2M": "%",
    "WS2M": "m/s",
    "WS10M": "m/s",
    "WS50M": "m/s",
    "ALLSKY_SFC_SW_DWN": "kW-hr/m^2/day",
    "PRECTOTCORR": "mm/day",
}

_NASA_POWER_BOUNDS: dict[str, tuple[float, float]] = {
    "T2M": (-90.0, 60.0),
    "T2M_MAX": (-90.0, 60.0),
    "T2M_MIN": (-90.0, 60.0),
    "T2MDEW": (-90.0, 60.0),
    "RH2M": (0.0, 100.0),
    "WS2M": (0.0, 100.0),
    "WS10M": (0.0, 100.0),
    "WS50M": (0.0, 100.0),
    "ALLSKY_SFC_SW_DWN": (0.0, 12.0),
    "PRECTOTCORR": (0.0, 2000.0),
}


@dataclass(frozen=True)
class RemoteSource:
    """One allowlisted structured source with its licence and layout."""

    name: str
    url: str
    schema: DatasetSchema
    license: str
    citation: str
    layout: CsvLayout | None = None
    max_bytes: int = DEFAULT_MAX_BYTES
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("source name must not be empty")
        if not self.license:
            raise ValueError(f"source {self.name!r} must declare a license")
        if not self.citation:
            raise ValueError(f"source {self.name!r} must declare a citation")
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if urllib.parse.urlsplit(self.url).hostname is None:
            raise ValueError(f"source {self.name!r} has no host in its URL")

    @property
    def host(self) -> str:
        parsed = urllib.parse.urlsplit(self.url)
        if parsed.hostname is None:
            raise ValueError(f"source {self.name!r} has no host in its URL")
        return parsed.hostname.lower()

    def policy(self) -> RemotePolicy:
        return RemotePolicy(
            allowed_hosts=frozenset({self.host}), max_bytes=self.max_bytes)


class SourceRegistry:
    """A named, allowlisted set of structured evidence sources."""

    def __init__(self, sources: Iterable[RemoteSource]) -> None:
        self._sources: dict[str, RemoteSource] = {}
        for source in sources:
            if source.name in self._sources:
                raise ValueError(f"duplicate source {source.name!r}")
            self._sources[source.name] = source
        if not self._sources:
            raise ValueError("registry needs at least one source")

    def names(self) -> list[str]:
        return sorted(self._sources)

    def source(self, name: str) -> RemoteSource:
        try:
            return self._sources[name]
        except KeyError as exc:
            raise KeyError(f"unknown source {name!r}") from exc

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": source.name,
                "host": source.host,
                "license": source.license,
                "citation": source.citation,
                "description": source.description,
            }
            for source in self._sources.values()
        ]

    def fetch(self, name: str,
              transport: HttpTransport | None = None) -> RemoteDataset:
        source = self.source(name)
        return fetch_dataset(
            source.url, source.schema, source.policy(),
            transport=transport, layout=source.layout)


def _validate_date(value: str, label: str) -> None:
    if len(value) != 8 or not value.isdigit():
        raise ValueError(f"{label} must use YYYYMMDD, got {value!r}")
    try:
        datetime.strptime(value, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid date: {value!r}") from exc


def nasa_power_daily_source(
    latitude: float,
    longitude: float,
    start: str,
    end: str,
    parameters: tuple[str, ...] = (
        "T2M", "RH2M", "WS10M", "ALLSKY_SFC_SW_DWN"),
    target: str = "T2M",
) -> RemoteSource:
    """Build a NASA POWER daily point source with declared units and bounds."""
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("latitude must be in [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("longitude must be in [-180, 180]")
    _validate_date(start, "start")
    _validate_date(end, "end")
    if start > end:
        raise ValueError("start must not be after end")
    if not parameters:
        raise ValueError("parameters must not be empty")
    if len(set(parameters)) != len(parameters):
        raise ValueError("parameters must be unique")
    for name in parameters:
        if name not in _NASA_POWER_UNITS:
            raise ValueError(f"unsupported NASA POWER parameter {name!r}")
    if target not in parameters:
        raise ValueError(f"target {target!r} is not one of the parameters")

    columns: list[ColumnSpec] = [
        ColumnSpec("YEAR", "year", role="context",
                   minimum=1980.0, maximum=2100.0),
        ColumnSpec("MO", "month", role="context", minimum=1.0, maximum=12.0),
        ColumnSpec("DY", "day", role="context", minimum=1.0, maximum=31.0),
    ]
    for name in parameters:
        low, high = _NASA_POWER_BOUNDS[name]
        columns.append(ColumnSpec(
            name, _NASA_POWER_UNITS[name],
            role="target" if name == target else "input",
            minimum=low, maximum=high))
    schema = DatasetSchema(
        name="nasa_power_daily",
        columns=columns,
        target=target,
        description="NASA POWER daily point measurements",
        source="https://power.larc.nasa.gov/",
        license="NASA POWER open data; verify terms at https://power.larc.nasa.gov/",
        citation=(
            "NASA Prediction Of Worldwide Energy Resources (POWER), "
            "NASA Langley Research Center."),
    )
    query = urllib.parse.urlencode(
        {
            "parameters": ",".join(parameters),
            "community": "RE",
            "longitude": f"{longitude:g}",
            "latitude": f"{latitude:g}",
            "start": start,
            "end": end,
            "format": "CSV",
            "header": "true",
            "units": "METRIC",
            "time-standard": "UTC",
        },
        safe=",",
    )
    return RemoteSource(
        name="nasa_power_daily",
        url=f"https://power.larc.nasa.gov/api/temporal/daily/point?{query}",
        schema=schema,
        license=schema.license,
        citation=schema.citation,
        layout=CsvLayout(
            header_marker="-END HEADER-",
            missing_values=frozenset({"-999"})),
        description=(
            f"NASA POWER daily point at lat={latitude:g}, lon={longitude:g}, "
            f"{start}..{end}"),
    )
