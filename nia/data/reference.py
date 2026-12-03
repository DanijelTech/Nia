"""Bundled real reference datasets and their schemas."""
from __future__ import annotations

from collections.abc import Callable
from importlib.resources import as_file, files

from .dataset import Dataset
from .io import read_csv, read_whitespace
from .schema import ColumnSpec, DatasetSchema

_AIRFOIL_PROVENANCE = (
    "UCI Machine Learning Repository: Airfoil Self-Noise "
    "(https://archive.ics.uci.edu/dataset/291/airfoil+self+noise); "
    "Brooks, Pope & Marcolini (1989), NASA RP-1218"
)

_TREES_PROVENANCE = (
    "R datasets::trees (Black Cherry Trees), mirrored at "
    "https://github.com/vincentarelbundock/Rdatasets; "
    "Atkinson (1985), Plots, Transformations and Regression"
)


def airfoil_schema() -> DatasetSchema:
    return DatasetSchema(
        name="airfoil_self_noise",
        columns=[
            ColumnSpec("frequency", "Hz", "input", 0.0, 20000.0),
            ColumnSpec("angle_of_attack", "deg", "input", -10.0, 30.0),
            ColumnSpec("chord_length", "m", "input", 0.0, 1.0),
            ColumnSpec("free_stream_velocity", "m/s", "input", 0.0, 100.0),
            ColumnSpec("displacement_thickness", "m", "input", 0.0, 1.0),
            ColumnSpec("sound_pressure_level", "dB", "target", 0.0, 200.0),
        ],
        target="sound_pressure_level",
        description="Measured airfoil self-noise as a function of flow and geometry.",
        source="https://archive.ics.uci.edu/dataset/291/airfoil+self+noise",
        license="UCI dataset; see the repository page for terms",
        citation=("Brooks, T. F., Pope, D. S., and Marcolini, M. A. (1989). "
                  "Airfoil Self-Noise and Prediction. NASA RP-1218."),
        metadata={"rows": 1503, "task": "regression", "stratify_by": "frequency"},
    )


def load_airfoil_dataset() -> Dataset:
    """Load the bundled, unchanged UCI Airfoil Self-Noise measurements."""
    resource = files("nia.data").joinpath("files/airfoil_self_noise.dat")
    with as_file(resource) as path:
        return read_whitespace(path, airfoil_schema(), provenance=_AIRFOIL_PROVENANCE)


def trees_schema() -> DatasetSchema:
    return DatasetSchema(
        name="trees",
        columns=[
            ColumnSpec("Girth", "in", "input", 0.0, 100.0),
            ColumnSpec("Height", "ft", "input", 0.0, 200.0),
            ColumnSpec("Volume", "ft^3", "target", 0.0, 1000.0),
        ],
        target="Volume",
        description="Black cherry tree girth, height and timber volume measurements.",
        source="R datasets::trees (mirrored by R Datasets)",
        license="R datasets distribution; see the source repository",
        citation=("Atkinson, A. C. (1985). Plots, Transformations and Regression. "
                  "Oxford University Press."),
        metadata={"rows": 31, "task": "regression", "stratify_by": "Girth"},
    )


def load_trees_dataset() -> Dataset:
    """Load the bundled Black Cherry Trees measurements."""
    resource = files("nia.data").joinpath("files/trees.csv")
    with as_file(resource) as path:
        return read_csv(path, trees_schema(), provenance=_TREES_PROVENANCE)


def available_datasets() -> dict[str, Callable[[], Dataset]]:
    return {"airfoil": load_airfoil_dataset, "trees": load_trees_dataset}


def load_dataset(name: str) -> Dataset:
    loaders = available_datasets()
    if name not in loaders:
        raise KeyError(f"unknown bundled dataset {name!r}; choose from {sorted(loaders)}")
    return loaders[name]()
