"""Real-data ingestion, validation, provenance and the data-only pipeline."""
from .adapters import (
    CallableExperimentAdapter,
    ExperimentAdapter,
    HistoricalDatasetAdapter,
    RemoteDatasetAdapter,
    SimulationAdapter,
)
from .bootstrap import bootstrap_from_source, bootstrap_targets_from_source
from .crosscheck import transfer_error
from .dataset import Dataset
from .io import (
    CsvLayout,
    read_arrow,
    read_csv,
    read_dataset,
    read_delimited,
    read_parquet,
    read_whitespace,
)
from .json_records import (
    JsonRecordsLayout,
    read_json_records,
    read_json_records_bytes,
)
from .leakage import (
    LeakageFinding,
    LeakageReport,
    check_perfect_correlation,
    check_schema_leakage,
    check_temporal_leakage,
    run_leakage_checks,
)
from .pipeline import DataResearchPipeline, DataResearchResult, DataResearchStep
from .reference import (
    airfoil_schema, available_datasets, load_airfoil_dataset, load_dataset,
    load_trees_dataset, trees_schema,
)
from .registry import DatasetRecord, DatasetRegistry
from .remote import (
    HttpClientTransport,
    HttpTransport,
    RemoteDataset,
    RemoteFetchError,
    RemotePolicy,
    RemoteSnapshot,
    fetch_dataset,
    validate_url,
)
from .schema import ColumnSpec, DatasetSchema
from .sources import (
    RemoteSource,
    SourceRegistry,
    load_source_manifest,
    nasa_power_daily_source,
    open_meteo_archive_source,
    retarget_source,
    retarget_sources,
    usgs_water_source,
)

__all__ = [
    "CallableExperimentAdapter", "ExperimentAdapter", "HistoricalDatasetAdapter",
    "RemoteDatasetAdapter", "SimulationAdapter", "Dataset",
    "bootstrap_from_source", "bootstrap_targets_from_source",
    "transfer_error", "read_arrow", "read_csv", "read_dataset",
    "read_parquet", "read_whitespace", "LeakageFinding", "LeakageReport",
    "check_perfect_correlation", "check_schema_leakage", "check_temporal_leakage",
    "run_leakage_checks", "DataResearchPipeline", "DataResearchResult",
    "DataResearchStep", "airfoil_schema", "available_datasets",
    "load_airfoil_dataset", "load_dataset", "load_trees_dataset", "trees_schema",
    "DatasetRecord", "DatasetRegistry", "ColumnSpec", "DatasetSchema",
    "HttpClientTransport", "HttpTransport", "RemoteDataset",
    "RemoteFetchError", "RemotePolicy", "RemoteSnapshot", "fetch_dataset",
    "validate_url", "CsvLayout", "read_delimited", "RemoteSource",
    "SourceRegistry", "load_source_manifest", "retarget_source",
    "retarget_sources", "nasa_power_daily_source",
    "open_meteo_archive_source", "usgs_water_source", "JsonRecordsLayout",
    "read_json_records", "read_json_records_bytes",
]
