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

import json
import urllib.parse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .io import CsvLayout
from .json_records import JsonRecordsLayout
from .remote import HttpTransport, RemoteDataset, RemotePolicy, fetch_dataset
from .schema import ColumnSpec, DatasetSchema

DEFAULT_MAX_BYTES = 64 * 1024 * 1024

_NASA_POWER_UNITS: dict[str, str] = {
    "T2M": "degC",
    "T2M_MAX": "degC",
    "T2M_MIN": "degC",
    "T2MDEW": "degC",
    "T2MWET": "degC",
    "RH2M": "%",
    "QV2M": "g/kg",
    "PS": "kPa",
    "WS2M": "m/s",
    "WS10M": "m/s",
    "WS50M": "m/s",
    "ALLSKY_SFC_SW_DWN": "kW-hr/m^2/day",
    "CLRSKY_SFC_SW_DWN": "kW-hr/m^2/day",
    "PRECTOTCORR": "mm/day",
}

_NASA_POWER_BOUNDS: dict[str, tuple[float, float]] = {
    "T2M": (-90.0, 60.0),
    "T2M_MAX": (-90.0, 60.0),
    "T2M_MIN": (-90.0, 60.0),
    "T2MDEW": (-90.0, 60.0),
    "T2MWET": (-90.0, 60.0),
    "RH2M": (0.0, 100.0),
    "QV2M": (0.0, 50.0),
    "PS": (50.0, 110.0),
    "WS2M": (0.0, 100.0),
    "WS10M": (0.0, 100.0),
    "WS50M": (0.0, 100.0),
    "ALLSKY_SFC_SW_DWN": (-10.0, 12.0),
    "CLRSKY_SFC_SW_DWN": (-10.0, 12.0),
    "PRECTOTCORR": (-10.0, 2000.0),
}

# Open-Meteo hourly names are mapped to the same canonical names as NASA POWER
# so a mechanism induced on one source can be evaluated on the other.
_OPEN_METEO_CANONICAL: dict[str, tuple[str, str, tuple[float, float]]] = {
    "temperature_2m": ("T2M", "degC", (-90.0, 60.0)),
    "relative_humidity_2m": ("RH2M", "%", (0.0, 100.0)),
    "dew_point_2m": ("T2MDEW", "degC", (-90.0, 60.0)),
    "apparent_temperature": ("TAPP", "degC", (-90.0, 70.0)),
    "precipitation": ("PRECIP", "mm", (0.0, 1000.0)),
    "rain": ("RAIN", "mm", (0.0, 1000.0)),
    "snowfall": ("SNOW", "cm", (0.0, 1000.0)),
    "cloud_cover": ("CLOUD", "%", (0.0, 100.0)),
    "pressure_msl": ("PS", "hPa", (800.0, 1100.0)),
    "surface_pressure": ("PSFC", "hPa", (500.0, 1100.0)),
    "wind_speed_10m": ("WS10M", "m/s", (0.0, 100.0)),
    "wind_speed_100m": ("WS100M", "m/s", (0.0, 100.0)),
    "wind_gusts_10m": ("WSG10M", "m/s", (0.0, 150.0)),
    "shortwave_radiation": ("SWRAD", "W/m^2", (0.0, 1500.0)),
    "direct_radiation": ("DIRRAD", "W/m^2", (0.0, 1500.0)),
    "diffuse_radiation": ("DIFRAD", "W/m^2", (0.0, 1500.0)),
    "et0_fao_evapotranspiration": ("ET0", "mm", (0.0, 50.0)),
    "soil_temperature_0_to_7cm": ("SOILT", "degC", (-50.0, 60.0)),
    "soil_moisture_0_to_7cm": ("SOILM", "m^3/m^3", (0.0, 1.0)),
}

# USGS parameter codes supported by the water-services source.
_USGS_PARAMETERS: dict[str, tuple[str, str, tuple[float, float]]] = {
    "00010": ("water_temp_c", "degC", (-5.0, 50.0)),
    "00060": ("discharge_cfs", "ft^3/s", (0.0, 1.0e7)),
    "00065": ("gage_height_ft", "ft", (0.0, 100.0)),
    "00095": ("specific_conductance_us_cm", "uS/cm", (0.0, 100000.0)),
    "00300": ("dissolved_oxygen_mg_l", "mg/L", (0.0, 30.0)),
    "00400": ("ph", "pH", (0.0, 14.0)),
    "63680": ("turbidity_fnu", "FNU", (0.0, 10000.0)),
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
    json_layout: JsonRecordsLayout | None = None
    format_suffix: str | None = None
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
        if self.layout is not None and self.json_layout is not None:
            raise ValueError("layout and json_layout are mutually exclusive")
        if self.format_suffix is not None and not self.format_suffix.startswith("."):
            raise ValueError("format_suffix must start with a dot")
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

    @classmethod
    def from_manifest(cls, path: str | Path) -> "SourceRegistry":
        return cls(load_source_manifest(path))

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
            transport=transport, layout=source.layout,
            suffix=source.format_suffix, json_layout=source.json_layout)


def _layout_from_dict(data: Mapping[str, Any]) -> CsvLayout:
    values = dict(data)
    if "missing_values" in values:
        values["missing_values"] = frozenset(
            str(value) for value in values["missing_values"])
    if "column_patterns" in values:
        values["column_patterns"] = tuple(
            tuple(pair) for pair in values["column_patterns"])
    if "keep_columns" in values:
        values["keep_columns"] = tuple(values["keep_columns"])
    return CsvLayout(**values)


def load_source_manifest(path: str | Path) -> list[RemoteSource]:
    """Load arbitrary structured sources from a JSON manifest.

    The manifest is data, not code.  Each entry declares its URL, schema,
    units, licence, citation and text layout, so adding a new domain does not
    require changing the engine.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = raw.get("sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain a non-empty 'sources' list")
    sources: list[RemoteSource] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each manifest source must be an object")
        schema = DatasetSchema.from_dict(entry["schema"])
        layout_data = entry.get("layout")
        layout = (_layout_from_dict(layout_data)
                  if isinstance(layout_data, dict) else None)
        json_data = entry.get("json_layout")
        json_layout = None
        if isinstance(json_data, dict):
            json_layout = JsonRecordsLayout(
                record_path=str(json_data.get("record_path", "")),
                field_map={str(key): str(value)
                           for key, value in json_data.get("field_map", {}).items()},
                missing_values=frozenset(
                    str(value)
                    for value in json_data.get("missing_values", [])),
                skip_missing_rows=bool(
                    json_data.get("skip_missing_rows", False)))
        sources.append(RemoteSource(
            name=str(entry["name"]),
            url=str(entry["url"]),
            schema=schema,
            license=str(entry["license"]),
            citation=str(entry["citation"]),
            layout=layout,
            json_layout=json_layout,
            format_suffix=(None if entry.get("format_suffix") is None
                           else str(entry["format_suffix"])),
            max_bytes=int(entry.get("max_bytes", DEFAULT_MAX_BYTES)),
            description=str(entry.get("description", "")),
        ))
    return sources


def retarget_source(source: RemoteSource, target: str) -> RemoteSource:
    """Derive a source whose target is another measured column."""
    available = [column.name for column in source.schema.columns
                 if column.role in {"input", "target"}]
    if target not in available:
        raise ValueError(f"target {target!r} is not a measured column")
    columns = []
    for column in source.schema.columns:
        if column.role in {"context", "time"}:
            columns.append(column)
        else:
            columns.append(ColumnSpec(
                column.name, column.unit,
                role="target" if column.name == target else "input",
                minimum=column.minimum, maximum=column.maximum,
                allow_nonfinite=column.allow_nonfinite))
    schema = DatasetSchema(
        name=f"{source.schema.name}__{target}",
        columns=columns,
        target=target,
        description=source.schema.description,
        source=source.schema.source,
        license=source.schema.license,
        citation=source.schema.citation,
        metadata=dict(source.schema.metadata),
    )
    return RemoteSource(
        name=f"{source.name}__{target}",
        url=source.url,
        schema=schema,
        license=source.license,
        citation=source.citation,
        layout=source.layout,
        json_layout=source.json_layout,
        format_suffix=source.format_suffix,
        max_bytes=source.max_bytes,
        description=f"{source.description} [target={target}]",
    )


def retarget_sources(source: RemoteSource,
                     targets: Iterable[str] | None = None) -> list[RemoteSource]:
    available = [column.name for column in source.schema.columns
                 if column.role in {"input", "target"}]
    selected = list(available if targets is None else targets)
    if not selected:
        raise ValueError("at least one target is required")
    for target in selected:
        if target not in available:
            raise ValueError(f"target {target!r} is not a measured column")
    return [retarget_source(source, target) for target in selected]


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
        "T2M", "RH2M", "WS10M", "PRECTOTCORR"),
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
            missing_values=frozenset({"-999", "-999.0", "-999.00"}),
            skip_missing_rows=True),
        description=(
            f"NASA POWER daily point at lat={latitude:g}, lon={longitude:g}, "
            f"{start}..{end}"),
    )


def _validate_iso_date(value: str, label: str) -> None:
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{label} must use YYYY-MM-DD, got {value!r}") from exc


def open_meteo_archive_source(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    hourly: tuple[str, ...] = (
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m"),
    target: str = "T2M",
) -> RemoteSource:
    """Build an Open-Meteo historical archive source with canonical names."""
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("latitude must be in [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("longitude must be in [-180, 180]")
    _validate_iso_date(start_date, "start_date")
    _validate_iso_date(end_date, "end_date")
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    if not hourly:
        raise ValueError("hourly must not be empty")
    if len(set(hourly)) != len(hourly):
        raise ValueError("hourly variables must be unique")
    for name in hourly:
        if name not in _OPEN_METEO_CANONICAL:
            raise ValueError(f"unsupported Open-Meteo variable {name!r}")
    canonical = [_OPEN_METEO_CANONICAL[name][0] for name in hourly]
    if target not in canonical:
        raise ValueError(f"target {target!r} is not one of the hourly variables")

    columns: list[ColumnSpec] = []
    for name in hourly:
        canonical_name, unit, (low, high) = _OPEN_METEO_CANONICAL[name]
        columns.append(ColumnSpec(
            canonical_name, unit,
            role="target" if canonical_name == target else "input",
            minimum=low, maximum=high))
    schema = DatasetSchema(
        name="open_meteo_archive",
        columns=columns,
        target=target,
        description="Open-Meteo historical weather archive",
        source="https://open-meteo.com/",
        license=(
            "CC BY 4.0; free for non-commercial use with attribution "
            "(Open-Meteo)"),
        citation="Open-Meteo.com historical weather API (CC BY 4.0).",
    )
    query = urllib.parse.urlencode(
        {
            "latitude": f"{latitude:g}",
            "longitude": f"{longitude:g}",
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly),
            "format": "csv",
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
        },
        safe=",",
    )
    return RemoteSource(
        name="open_meteo_archive",
        url=f"https://archive-api.open-meteo.com/v1/archive?{query}",
        schema=schema,
        license=schema.license,
        citation=schema.citation,
        layout=CsvLayout(
            header_prefix="time,",
            strip_header_units=True,
            header_renames={name: _OPEN_METEO_CANONICAL[name][0]
                            for name in hourly},
            keep_columns=tuple(canonical),
            missing_values=frozenset({"", "nan", "NaN"})),
        description=(
            f"Open-Meteo archive at lat={latitude:g}, lon={longitude:g}, "
            f"{start_date}..{end_date}"),
    )


def usgs_water_source(
    site: str = "01646500",
    parameter_codes: tuple[str, ...] = ("00010", "00060", "00065", "00095"),
    period: str = "P1D",
) -> RemoteSource:
    """Build a USGS NWIS instantaneous-values source (RDB tab-separated)."""
    if not site.isdigit():
        raise ValueError("site must be a numeric USGS site number")
    if len(parameter_codes) < 2:
        raise ValueError("at least two parameters are needed for input and target")
    if len(set(parameter_codes)) != len(parameter_codes):
        raise ValueError("parameter codes must be unique")
    for code in parameter_codes:
        if code not in _USGS_PARAMETERS:
            raise ValueError(f"unsupported USGS parameter code {code!r}")
    if "00060" not in parameter_codes:
        raise ValueError("parameter 00060 (discharge) is required as the target")
    if (not period.startswith("P") or not period[1:-1].isdigit()
            or period[-1] not in {"D", "H"}):
        raise ValueError(f"period must look like P1D or P24H, got {period!r}")

    columns: list[ColumnSpec] = []
    canonical: list[str] = []
    for code in parameter_codes:
        name, unit, (low, high) = _USGS_PARAMETERS[code]
        canonical.append(name)
        columns.append(ColumnSpec(
            name, unit,
            role="target" if code == "00060" else "input",
            minimum=low, maximum=high))
    schema = DatasetSchema(
        name="usgs_water",
        columns=columns,
        target="discharge_cfs",
        description="USGS NWIS instantaneous water measurements",
        source="https://waterservices.usgs.gov/",
        license=(
            "USGS Water Services data are provisional and subject to revision; "
            "public domain (U.S. Government)"),
        citation=(
            f"U.S. Geological Survey, National Water Information System "
            f"(NWIS), site {site}."),
    )
    query = urllib.parse.urlencode(
        {
            "format": "rdb",
            "sites": site,
            "parameterCd": ",".join(parameter_codes),
            "period": period,
        },
        safe=",",
    )
    return RemoteSource(
        name="usgs_water",
        url=f"https://waterservices.usgs.gov/nwis/iv/?{query}",
        schema=schema,
        license=schema.license,
        citation=schema.citation,
        layout=CsvLayout(
            delimiter="\t",
            header_prefix="agency_cd",
            comment_prefix="#",
            column_patterns=tuple(
                (rf"^\d+_{code}$", name)
                for code, (name, _, _) in _USGS_PARAMETERS.items()),
            keep_columns=tuple(canonical),
            skip_rows=1,
            skip_missing_rows=True,
            missing_values=frozenset({
                "", "-999", "Ice", "Eqp", "Ssn", "Bkw", "Fld", "Mnt",
                "Rat", "Zfl"}),
        ),
        format_suffix=".rdb",
        description=f"USGS NWIS site {site} over {period}",
    )
