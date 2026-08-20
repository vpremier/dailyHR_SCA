#!/usr/bin/env python3
"""Compare daily SCA reconstructions with raw LR/HR inputs and provenance."""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr

# Some scientific Python installations default to the non-interactive Agg
# backend even in a desktop session. Prefer Tk for this explicitly interactive
# viewer, while retaining Agg on genuinely headless systems.
if os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    try:
        matplotlib.use("TkAgg")
    except ImportError:
        pass

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Slider
from osgeo import gdal


DEFAULT_FILE = Path(
    "/mnt/CEPH_PROJECTS/PROSNOW/Careser/daily_MOD10A1_new/Careser_hy2526.nc"
)
SPECIAL_COLORS = {
    200: "#f4a261",
    205: "#808080",
    210: "#00cfe8",
    215: "#90e0ef",
    254: "#4a4e69",
    255: "#222222",
}
SPECIAL_LABELS = {
    200: "Special class",
    205: "Cloud",
    210: "Water",
    215: "Glacier",
    254: "Fill value",
    255: "No data",
}
NO_SNOW_COLOR = "#6b4f35"
# Positive SCF values run from dark blue just above zero to white at 100%.
# Exact zero is applied separately as a categorical brown class in colorize().
SNOW_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "positive_scf",
    ["#08306b", "#f7fbff"],
)
METHODS = {
    0: ("Not applicable", "#d9d9d9"),
    1: ("High-resolution SCA", "#2ca25f"),
    2: ("Downscaled observed low-resolution SCA", "#3182bd"),
    3: ("Interpolated low-resolution SCA", "#feb24c"),
    4: ("GAM gap fill", "#de2d26"),
    5: ("Historical HR gap fill", "#756bb1"),
    6: ("Event-driven snowline adjustment", "#e7298a"),
    7: ("Historical-shape adjustment", "#00a6a6"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare reconstructed daily SCA with corresponding low- and "
            "high-resolution snow maps."
        )
    )
    parser.add_argument(
        "netcdf",
        nargs="?",
        type=Path,
        help=(
            "Reconstructed NetCDF file. If omitted, an interactive dataset "
            "selector is shown."
        ),
    )
    parser.add_argument(
        "--variable", default="SCA", help="NetCDF raster variable (default: SCA)"
    )
    parser.add_argument(
        "--compare-netcdf",
        type=Path,
        help="Second reconstruction, for example the pixel-based interpolation",
    )
    parser.add_argument(
        "--compare-variable",
        help="Raster variable in --compare-netcdf (default: --variable)",
    )
    parser.add_argument(
        "--label",
        help="Display label for the first reconstruction (default: filename)",
    )
    parser.add_argument(
        "--compare-label",
        help="Display label for the second reconstruction (default: filename)",
    )
    parser.add_argument(
        "--method-variable",
        default="reconstruction_method",
        help="Per-pixel provenance variable (default: reconstruction_method)",
    )
    parser.add_argument(
        "--lr-dir",
        type=Path,
        help=(
            "Low-resolution input directory, for example MOD10A1 or Sentinel3 "
            "(default: inferred from the output location)"
        ),
    )
    parser.add_argument(
        "--modis-dir",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--hr-dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "High-resolution input directory. Repeat this option to include "
            "multiple sources such as Sentinel2, Landsat8 and Landsat9. "
            "If omitted, common sibling folders are autodetected."
        ),
    )
    parser.add_argument(
        "--s2-dir",
        action="append",
        type=Path,
        default=[],
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def configured_directory(value: object) -> Path | None:
    """Extract a directory from either legacy or per-sensor config syntax."""
    if isinstance(value, str) and value:
        return Path(value).expanduser()
    if isinstance(value, dict):
        directory = value.get("directory")
        if isinstance(directory, str) and directory:
            return Path(directory).expanduser()
    return None


def configured_output_path(
    value: object, config_path: Path, project_root: Path
) -> Path | None:
    """Resolve an output path using the project's historical path conventions."""
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path

    # Most configs store paths relative to the repository root, including
    # configs located in a subdirectory. A few older configs use paths relative
    # to the config itself, so retain that as a fallback.
    root_relative = project_root / path
    config_relative = config_path.parent / path
    if root_relative.exists() or not config_relative.exists():
        return root_relative
    return config_relative


def discover_dataset_choices(
    project_root: Path,
) -> tuple[
    list[Path],
    list[Path],
    list[Path],
    dict[Path, tuple[Path | None, list[Path]]],
]:
    """Discover selectable reconstruction, LR, and HR datasets from configs."""
    reconstructions: set[Path] = set()
    lr_directories: set[Path] = set()
    hr_directories: set[Path] = set()
    related_inputs: dict[Path, tuple[Path | None, list[Path]]] = {}

    for config_path in sorted(project_root.glob("**/config*.json")):
        try:
            config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(config, dict):
            continue

        lr_directory = configured_directory(
            config.get("LR_directory") or config.get("modis_directory")
        )
        if lr_directory is not None and lr_directory.is_dir():
            lr_directory = lr_directory.resolve()
            lr_directories.add(lr_directory)
        else:
            lr_directory = None

        config_hr: list[Path] = []
        configured_hr = config.get("HR_directories", {})
        if isinstance(configured_hr, dict):
            hr_values = configured_hr.values()
        elif isinstance(configured_hr, list):
            hr_values = configured_hr
        else:
            hr_values = []
        sentinel_directory = config.get("sentinel2_directory")
        if sentinel_directory:
            hr_values = [*hr_values, sentinel_directory]
        for value in hr_values:
            directory = configured_directory(value)
            if directory is not None and directory.is_dir():
                directory = directory.resolve()
                hr_directories.add(directory)
                config_hr.append(directory)
        config_hr = list(dict.fromkeys(config_hr))

        input_netcdf = configured_output_path(
            config.get("input_netcdf"), config_path, project_root
        )
        if lr_directory is None and input_netcdf is not None and input_netcdf.is_file():
            inferred_lr, inferred_hr = infer_input_directories(input_netcdf)
            if inferred_lr.is_dir():
                lr_directory = inferred_lr.resolve()
                lr_directories.add(lr_directory)
            for directory in inferred_hr:
                resolved = directory.resolve()
                hr_directories.add(resolved)
                if resolved not in config_hr:
                    config_hr.append(resolved)
        if lr_directory is None and config_hr:
            sibling_lr = config_hr[0].parent / "MOD10A1"
            if sibling_lr.is_dir():
                lr_directory = sibling_lr.resolve()
                lr_directories.add(lr_directory)

        config_outputs: set[Path] = set()
        output_directory = configured_output_path(
            config.get("outfld"), config_path, project_root
        )
        if output_directory is not None and output_directory.is_dir():
            config_outputs.update(
                path.resolve() for path in output_directory.glob("*.nc")
            )
        for key in ("output_netcdf", "output_path"):
            output = configured_output_path(config.get(key), config_path, project_root)
            if output is not None and output.is_file():
                config_outputs.add(output.resolve())

        for output in config_outputs:
            reconstructions.add(output)
            related_inputs[output] = (lr_directory, config_hr)

    return (
        sorted(reconstructions, key=lambda path: str(path).lower()),
        sorted(lr_directories, key=lambda path: str(path).lower()),
        sorted(hr_directories, key=lambda path: str(path).lower()),
        related_inputs,
    )


def choose_datasets(
    project_root: Path,
) -> tuple[Path, Path, list[Path]] | None:
    """Show the startup dataset picker and return the selected paths."""
    if not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "No graphical display is available for the dataset selector. "
            "Provide NETCDF, --lr-dir and one or more --hr-dir arguments."
        )

    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    reconstructions, lr_directories, hr_directories, related_inputs = (
        discover_dataset_choices(project_root)
    )

    root = tk.Tk()
    root.title("Daily HR SCA dataset selection")
    root.minsize(760, 260)
    root.columnconfigure(1, weight=1)

    result: tuple[Path, Path, list[Path]] | None = None
    default_reconstruction = (
        DEFAULT_FILE.resolve()
        if DEFAULT_FILE.is_file() and DEFAULT_FILE.resolve() in reconstructions
        else reconstructions[0]
        if reconstructions
        else None
    )
    reconstruction_var = tk.StringVar(
        value=str(default_reconstruction) if default_reconstruction else ""
    )
    lr_var = tk.StringVar(value=str(lr_directories[0]) if lr_directories else "")
    hr_summary_var = tk.StringVar(value="No HR datasets selected")
    hr_selected: dict[Path, tk.BooleanVar] = {
        path: tk.BooleanVar(value=False) for path in hr_directories
    }

    ttk.Label(
        root,
        text="Select the datasets to display",
        font=("TkDefaultFont", 12, "bold"),
    ).grid(row=0, column=0, columnspan=3, padx=14, pady=(14, 12), sticky="w")

    ttk.Label(root, text="Reconstructed daily HR SCA").grid(
        row=1, column=0, padx=(14, 8), pady=6, sticky="w"
    )
    reconstruction_combo = ttk.Combobox(
        root,
        textvariable=reconstruction_var,
        values=[str(path) for path in reconstructions],
    )
    reconstruction_combo.grid(row=1, column=1, padx=4, pady=6, sticky="ew")

    ttk.Label(root, text="Low-resolution dataset").grid(
        row=2, column=0, padx=(14, 8), pady=6, sticky="w"
    )
    lr_combo = ttk.Combobox(
        root,
        textvariable=lr_var,
        values=[str(path) for path in lr_directories],
    )
    lr_combo.grid(row=2, column=1, padx=4, pady=6, sticky="ew")

    ttk.Label(root, text="High-resolution dataset(s)").grid(
        row=3, column=0, padx=(14, 8), pady=6, sticky="w"
    )
    hr_button = ttk.Menubutton(root, textvariable=hr_summary_var)
    hr_button.grid(row=3, column=1, padx=4, pady=6, sticky="ew")
    hr_menu = tk.Menu(hr_button, tearoff=False)
    hr_button["menu"] = hr_menu

    def update_hr_summary() -> None:
        selected = [path.name for path, variable in hr_selected.items() if variable.get()]
        if not selected:
            hr_summary_var.set("No HR datasets selected")
        elif len(selected) <= 2:
            hr_summary_var.set(", ".join(selected))
        else:
            hr_summary_var.set(f"{len(selected)} datasets selected")

    def rebuild_hr_menu() -> None:
        hr_menu.delete(0, "end")
        for path, variable in hr_selected.items():
            hr_menu.add_checkbutton(
                label=str(path),
                variable=variable,
                command=update_hr_summary,
            )
        if hr_selected:
            hr_menu.add_separator()
        hr_menu.add_command(label="Browse for another directory…", command=browse_hr)

    def browse_reconstruction() -> None:
        filename = filedialog.askopenfilename(
            parent=root,
            title="Select reconstructed daily HR SCA",
            filetypes=[("NetCDF datasets", "*.nc"), ("All files", "*")],
        )
        if filename:
            reconstruction_var.set(filename)
            apply_related_inputs()

    def browse_lr() -> None:
        directory = filedialog.askdirectory(
            parent=root, title="Select low-resolution dataset directory"
        )
        if directory:
            lr_var.set(directory)

    def browse_hr() -> None:
        directory = filedialog.askdirectory(
            parent=root, title="Select high-resolution dataset directory"
        )
        if not directory:
            return
        path = Path(directory).resolve()
        if path not in hr_selected:
            hr_selected[path] = tk.BooleanVar(value=True)
            rebuild_hr_menu()
        else:
            hr_selected[path].set(True)
        update_hr_summary()

    def apply_related_inputs(event=None) -> None:
        try:
            reconstruction = Path(reconstruction_var.get()).expanduser().resolve()
        except (OSError, RuntimeError):
            return
        related = related_inputs.get(reconstruction)
        if related is None:
            return
        related_lr, related_hr = related
        if related_lr is not None:
            lr_var.set(str(related_lr))
        for variable in hr_selected.values():
            variable.set(False)
        for path in related_hr:
            if path not in hr_selected:
                hr_selected[path] = tk.BooleanVar(value=True)
            else:
                hr_selected[path].set(True)
        rebuild_hr_menu()
        update_hr_summary()

    def open_viewer() -> None:
        nonlocal result
        reconstruction = Path(reconstruction_var.get()).expanduser()
        lr_directory = Path(lr_var.get()).expanduser()
        selected_hr = [
            path for path, variable in hr_selected.items() if variable.get()
        ]
        errors = []
        if not reconstruction.is_file():
            errors.append("Select an existing reconstructed NetCDF file.")
        if not lr_directory.is_dir():
            errors.append("Select an existing low-resolution dataset directory.")
        if not selected_hr:
            errors.append("Select at least one high-resolution dataset directory.")
        missing_hr = [path for path in selected_hr if not path.is_dir()]
        if missing_hr:
            errors.append("One or more selected high-resolution directories are missing.")
        if errors:
            messagebox.showerror(
                "Invalid dataset selection", "\n".join(errors), parent=root
            )
            return
        result = (
            reconstruction.resolve(),
            lr_directory.resolve(),
            [path.resolve() for path in selected_hr],
        )
        root.destroy()

    ttk.Button(root, text="Browse…", command=browse_reconstruction).grid(
        row=1, column=2, padx=(8, 14), pady=6
    )
    ttk.Button(root, text="Browse…", command=browse_lr).grid(
        row=2, column=2, padx=(8, 14), pady=6
    )
    ttk.Button(root, text="Browse…", command=browse_hr).grid(
        row=3, column=2, padx=(8, 14), pady=6
    )

    button_frame = ttk.Frame(root)
    button_frame.grid(row=4, column=0, columnspan=3, padx=14, pady=16, sticky="e")
    ttk.Button(button_frame, text="Cancel", command=root.destroy).pack(
        side="left", padx=(0, 8)
    )
    ttk.Button(button_frame, text="Open viewer", command=open_viewer).pack(side="left")

    reconstruction_combo.bind("<<ComboboxSelected>>", apply_related_inputs)
    root.bind("<Return>", lambda event: open_viewer())
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    rebuild_hr_menu()
    apply_related_inputs()
    root.mainloop()
    return result


def pixel_extent(coordinates: np.ndarray) -> tuple[float, float]:
    """Return outer pixel edges for regularly spaced cell-centre coordinates."""
    if coordinates.size < 2:
        return float(coordinates[0] - 0.5), float(coordinates[0] + 0.5)
    half_step = abs(float(coordinates[1] - coordinates[0])) / 2
    return float(coordinates.min() - half_step), float(coordinates.max() + half_step)


def infer_input_directories(netcdf: Path) -> tuple[Path, list[Path]]:
    """Infer sibling raw-data directories from the repository's usual layout."""
    catchment_dir = netcdf.parent.parent
    lr_candidates = [
        catchment_dir / "MOD10A1",
        catchment_dir / "Sentinel3",
    ]
    hr_candidates = [
        catchment_dir / "Sentinel2",
        catchment_dir / "Landsat8",
        catchment_dir / "Landsat9",
    ]
    lr_dir = next((path for path in lr_candidates if path.is_dir()), lr_candidates[0])
    hr_dirs = [path for path in hr_candidates if path.is_dir()]
    return lr_dir, hr_dirs


def extract_date_key(path: Path) -> str | None:
    match = re.search(r"(20\d{6})", path.name)
    if match:
        return match.group(1)
    return None


def infer_lr_label(path: Path) -> str:
    """Return the sensor name for a low-resolution source raster."""
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    if "sentinel3" in parts or "scf_s3_" in name or "_s3_" in name:
        return "Sentinel-3"
    if "mod10" in name or "mod10a1" in parts:
        return "MODIS"
    if "myd10" in name or "myd10a1" in parts:
        return "MODIS Aqua"
    return "Unknown sensor"


def infer_hr_label(paths: tuple[Path, ...]) -> str:
    """Return the sensor name(s) represented by same-day HR rasters."""
    labels: list[str] = []
    for path in paths:
        parts = {part.lower() for part in path.parts}
        if "sentinel2" in parts:
            labels.append("Sentinel-2")
        elif "landsat8" in parts:
            labels.append("Landsat-8")
        elif "landsat9" in parts:
            labels.append("Landsat-9")
        else:
            labels.append(path.parents[1].name if len(path.parents) > 1 else path.parent.name)

    unique_labels = list(dict.fromkeys(labels))
    if not unique_labels:
        return "Unknown sensor"
    if len(unique_labels) == 1:
        return unique_labels[0]
    return " + ".join(unique_labels)


def index_low_resolution(directory: Path) -> dict[str, tuple[Path, ...]]:
    by_date: defaultdict[str, list[Path]] = defaultdict(list)
    for path in sorted(directory.glob("*.tif")):
        date_key = extract_date_key(path)
        if date_key:
            by_date[date_key].append(path)
    return {date: tuple(paths) for date, paths in by_date.items()}


def index_high_resolution(directories: list[Path]) -> dict[str, tuple[Path, ...]]:
    by_date: defaultdict[str, list[Path]] = defaultdict(list)
    for directory in directories:
        for path in sorted(directory.glob("**/*_SnowFLAKES.tif")):
            date_key = extract_date_key(path)
            if date_key:
                by_date[date_key].append(path)
    return {date: tuple(paths) for date, paths in by_date.items()}


@lru_cache(maxsize=32)
def read_and_combine(paths: tuple[Path, ...]) -> tuple[np.ndarray, tuple[float, ...]]:
    """Read same-day rasters and average valid fractional observations."""
    arrays: list[np.ndarray] = []
    first_array: np.ndarray | None = None
    first_extent: tuple[float, ...] | None = None

    for path in paths:
        raster = gdal.Open(str(path), gdal.GA_ReadOnly)
        if raster is None:
            raise OSError(f"Could not open raster: {path}")
        array = raster.ReadAsArray().astype(np.float32)
        transform = raster.GetGeoTransform()
        x0 = transform[0]
        x1 = x0 + transform[1] * raster.RasterXSize
        y0 = transform[3]
        y1 = y0 + transform[5] * raster.RasterYSize
        extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        raster = None

        if first_array is None:
            first_array = array
            first_extent = extent
        elif array.shape != first_array.shape or not np.allclose(extent, first_extent):
            raise ValueError(f"Same-day rasters are not aligned: {path}")
        arrays.append(array)

    assert first_array is not None and first_extent is not None
    stack = np.stack(arrays)
    valid = (stack >= 0) & (stack <= 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(np.where(valid, stack, np.nan), axis=0)

    # Retain the first product's special code where every observation is invalid.
    combined = first_array.copy()
    any_valid = valid.any(axis=0)
    combined[any_valid] = mean[any_valid]
    return combined, first_extent


def colorize(array: np.ndarray) -> np.ndarray:
    """Map 0-100 fractions and product-specific special codes to RGBA."""
    rgba = SNOW_CMAP(np.clip(array, 0, 100) / 100)
    rgba[array == 0] = plt.matplotlib.colors.to_rgba(NO_SNOW_COLOR)
    for code, color in SPECIAL_COLORS.items():
        rgba[array == code] = plt.matplotlib.colors.to_rgba(color)
    rgba[~np.isfinite(array)] = plt.matplotlib.colors.to_rgba("#dddddd")
    return rgba


def colorize_method(array: np.ndarray) -> np.ndarray:
    """Map reconstruction-method flags to stable categorical colors."""
    rgba = np.empty(array.shape + (4,), dtype=float)
    rgba[:] = plt.matplotlib.colors.to_rgba(METHODS[0][1])
    for code, (_, color) in METHODS.items():
        rgba[array == code] = plt.matplotlib.colors.to_rgba(color)
    rgba[~np.isfinite(array)] = plt.matplotlib.colors.to_rgba(METHODS[0][1])
    return rgba


def pixel_at_coordinate(
    x: float,
    y: float,
    shape: tuple[int, int],
    extent: tuple[float, float, float, float],
) -> tuple[int, int] | None:
    """Return the image row/column containing a map coordinate."""
    rows, columns = shape
    x_min, x_max, y_min, y_max = extent
    if (
        rows <= 0
        or columns <= 0
        or x < x_min
        or x > x_max
        or y < y_min
        or y > y_max
    ):
        return None
    column = min(int((x - x_min) / (x_max - x_min) * columns), columns - 1)
    # Images use origin="upper", so array row zero is at the upper map edge.
    row = min(int((y_max - y) / (y_max - y_min) * rows), rows - 1)
    return row, column


def describe_pixel_value(value: float, panel: int) -> str:
    """Format an underlying raster value for the pixel inspector."""
    if not np.isfinite(value):
        return "No data"
    if panel == 3:
        code = int(round(value))
        return f"{code}: {METHODS.get(code, ('Unknown method', ''))[0]}"
    rounded = int(round(value))
    if np.isclose(value, rounded) and rounded in SPECIAL_LABELS:
        return f"{rounded}: {SPECIAL_LABELS[rounded]}"
    return f"{value:.2f}% SCF"


def get_cube(dataset: xr.Dataset, variable: str) -> xr.DataArray:
    """Validate and return a raster cube in time/y/x order."""
    if variable not in dataset:
        available = ", ".join(dataset.data_vars)
        raise KeyError(
            f"Variable {variable!r} not found. Available variables: {available}"
        )
    cube = dataset[variable]
    required_dims = {"time", "y", "x"}
    if not required_dims.issubset(cube.dims):
        raise ValueError(
            f"{variable!r} must have time, y and x dimensions; got {cube.dims}"
        )
    return cube.transpose("time", "y", "x")


def main() -> None:
    args = parse_args()
    if args.netcdf is None:
        selection = choose_datasets(Path(__file__).resolve().parent)
        if selection is None:
            return
        args.netcdf, args.lr_dir, args.hr_dir = selection
    if matplotlib.get_backend().lower() == "agg":
        warnings.warn(
            "Matplotlib is using a non-interactive backend; no viewer window "
            "can open. Run with MPLBACKEND=TkAgg or another GUI backend.",
            RuntimeWarning,
        )
    if not args.netcdf.is_file():
        raise FileNotFoundError(f"NetCDF file not found: {args.netcdf}")

    inferred_lr, inferred_hr = infer_input_directories(args.netcdf)
    lr_dir = args.lr_dir or args.modis_dir or inferred_lr
    hr_dirs = args.hr_dir or args.s2_dir or inferred_hr
    if not lr_dir.is_dir():
        raise FileNotFoundError(f"Low-resolution directory not found: {lr_dir}")
    missing_hr = [path for path in hr_dirs if not path.is_dir()]
    if missing_hr:
        missing = ", ".join(str(path) for path in missing_hr)
        raise FileNotFoundError(f"High-resolution directory not found: {missing}")
    if not hr_dirs:
        warnings.warn(
            "No high-resolution directories were provided or autodetected. "
            "The HR panel will remain empty until --hr-dir is supplied.",
            RuntimeWarning,
        )

    lowres_by_date = index_low_resolution(lr_dir)
    highres_by_date = index_high_resolution(hr_dirs)
    if args.compare_netcdf is not None and not args.compare_netcdf.is_file():
        raise FileNotFoundError(
            f"Comparison NetCDF file not found: {args.compare_netcdf}"
        )

    datasets: list[xr.Dataset] = []
    try:
        datasets.append(xr.open_dataset(args.netcdf))
        if args.compare_netcdf is not None:
            datasets.append(xr.open_dataset(args.compare_netcdf))
        variables = [args.variable]
        if len(datasets) == 2:
            variables.append(args.compare_variable or args.variable)
        scas = [get_cube(dataset, variable) for dataset, variable in zip(datasets, variables)]
        sca = scas[0]
        if sca.sizes["time"] == 0:
            raise ValueError("The NetCDF file contains no time steps.")
        for comparison in scas[1:]:
            if (
                comparison.sizes["x"] != sca.sizes["x"]
                or comparison.sizes["y"] != sca.sizes["y"]
                or not np.allclose(comparison.x.values, sca.x.values)
                or not np.allclose(comparison.y.values, sca.y.values)
            ):
                raise ValueError(
                    "The comparison reconstruction must use the same x/y grid"
                )

        methods: list[xr.DataArray | None] = []
        for dataset, row_sca in zip(datasets, scas):
            if args.method_variable not in dataset:
                methods.append(None)
                continue
            method = get_cube(dataset, args.method_variable)
            if method.sizes != row_sca.sizes:
                raise ValueError(
                    f"{args.method_variable!r} must match the SCA cube dimensions"
                )
            if not method.time.equals(row_sca.time):
                raise ValueError(
                    f"{args.method_variable!r} must use the same dates as SCA"
                )
            methods.append(method)

        row_names = [args.label or args.netcdf.stem]
        if args.compare_netcdf is not None:
            row_names.append(args.compare_label or args.compare_netcdf.stem)

        x_edges = pixel_extent(np.asarray(sca.x.values))
        y_edges = pixel_extent(np.asarray(sca.y.values))
        reconstructed_extent = (x_edges[0], x_edges[1], y_edges[0], y_edges[1])

        row_count = len(scas)
        figure, axes = plt.subplots(
            row_count, 4, figsize=(19, 5.2 * row_count), sharex=True, sharey=True,
            squeeze=False,
        )
        figure.subplots_adjust(
            left=0.055, right=0.93, bottom=0.36, top=0.80,
            wspace=0.08, hspace=0.22,
        )

        blank = np.full((1, 1), np.nan)
        images = []
        missing_labels = []
        panel_values: list[list[np.ndarray]] = []
        panel_extents: list[list[tuple[float, float, float, float]]] = []
        for row, row_sca in enumerate(scas):
            row_images = []
            row_labels = []
            row_values = []
            row_extents = []
            for column in range(4):
                initial = (
                    colorize(row_sca.isel(time=0).values)
                    if column == 0
                    else colorize_method(blank)
                    if column == 3
                    else colorize(blank)
                )
                row_images.append(
                    axes[row, column].imshow(
                        initial, extent=reconstructed_extent, origin="upper",
                        interpolation="nearest",
                    )
                )
                row_labels.append(
                    axes[row, column].text(
                        0.5, 0.5, "No acquisition",
                        transform=axes[row, column].transAxes,
                        ha="center", va="center", fontsize=12,
                        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
                        visible=False,
                    )
                )
                row_values.append(
                    row_sca.isel(time=0).values
                    if column == 0
                    else blank
                )
                row_extents.append(reconstructed_extent)
            images.append(row_images)
            missing_labels.append(row_labels)
            panel_values.append(row_values)
            panel_extents.append(row_extents)

        for axis in axes.flat:
            axis.set_xlabel("Easting")
            axis.tick_params(axis="both", labelsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.ticklabel_format(
                axis="x", style="sci", scilimits=(0, 0), useOffset=False
            )
        for row, row_name in enumerate(row_names):
            axes[row, 0].set_ylabel(f"{row_name}\nNorthing")

        legend_items = [
            Patch(facecolor=NO_SNOW_COLOR, label="No snow (SCF = 0)"),
            Patch(facecolor=SPECIAL_COLORS[205], label="Cloud (205)"),
            Patch(facecolor=SPECIAL_COLORS[210], label="Water (210)"),
            Patch(facecolor=SPECIAL_COLORS[215], label="Glacier (215)"),
            Patch(facecolor=SPECIAL_COLORS[255], label="No data (255)"),
        ]
        # Use two bounded legend areas. Long provenance labels otherwise spill
        # into the special-value legend when both are attached to the figure.
        value_legend_axis = figure.add_axes((0.055, 0.055, 0.30, 0.145))
        value_legend_axis.axis("off")
        value_legend_axis.legend(
            handles=legend_items,
            loc="center",
            ncol=2,
            mode="expand",
            frameon=False,
            fontsize=9,
        )
        method_legend = [
            Patch(facecolor=color, label=label)
            for code, (label, color) in METHODS.items() if code != 0
        ]
        method_legend_axis = figure.add_axes((0.40, 0.055, 0.52, 0.145))
        method_legend_axis.axis("off")
        method_legend_axis.legend(
            handles=method_legend,
            loc="center",
            ncol=2,
            mode="expand",
            frameon=False,
            fontsize=9,
        )
        # Keep the continuous SCF scale in its own band above both categorical
        # legends so their labels cannot overlap it.
        colorbar_axis = figure.add_axes((0.22, 0.255, 0.58, 0.025))
        colorbar = figure.colorbar(
            ScalarMappable(norm=Normalize(0, 100), cmap=SNOW_CMAP),
            cax=colorbar_axis,
            orientation="horizontal",
        )
        colorbar.set_label("Positive snow-cover fraction (0 < SCF ≤ 100) [%]")

        pixel_info = figure.text(
            0.5,
            0.018,
            "Left-click a panel to inspect a pixel value",
            ha="center",
            va="center",
            fontsize=10,
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#bdbdbd",
                "boxstyle": "round,pad=0.35",
            },
        )
        selected_marker = None

        slider_axis = figure.add_axes((0.952, 0.38, 0.018, 0.39))
        time_slider = Slider(
            ax=slider_axis,
            label="Day",
            valmin=0,
            valmax=sca.sizes["time"] - 1,
            valinit=0,
            valstep=1,
            valfmt="%0.0f",
            orientation="vertical",
        )

        def update_raw_panel(
            row: int,
            panel: int,
            paths: tuple[Path, ...] | None,
            title: str,
            sensor_label: str,
        ) -> None:
            if not paths:
                images[row][panel].set_data(colorize(blank))
                images[row][panel].set_extent(reconstructed_extent)
                panel_values[row][panel] = blank
                panel_extents[row][panel] = reconstructed_extent
                axes[row, panel].set_title(
                    f"{title}\nNo acquisition", y=1.02
                )
                missing_labels[row][panel].set_visible(True)
                return

            array, extent = read_and_combine(paths)
            images[row][panel].set_data(colorize(array))
            images[row][panel].set_extent(extent)
            panel_values[row][panel] = array
            panel_extents[row][panel] = extent
            acquisition_count = f" ({len(paths)} scenes)" if len(paths) > 1 else ""
            axes[row, panel].set_title(
                f"{title}\n{sensor_label}{acquisition_count}", y=1.02
            )
            missing_labels[row][panel].set_visible(False)

        def show_day(index: int) -> None:
            nonlocal selected_marker
            if selected_marker is not None:
                selected_marker.remove()
                selected_marker = None
            pixel_info.set_text("Left-click a panel to inspect a pixel value")
            index = int(np.clip(index, 0, sca.sizes["time"] - 1))
            date_iso = np.datetime_as_string(sca.time.values[index], unit="D")
            date_key = date_iso.replace("-", "")

            for row, (row_sca, method) in enumerate(zip(scas, methods)):
                row_dates = row_sca.time.values.astype("datetime64[D]")
                matches = np.flatnonzero(row_dates == np.datetime64(date_iso))
                if matches.size:
                    row_index = int(matches[0])
                    images[row][0].set_data(colorize(row_sca.isel(time=row_index).values))
                    panel_values[row][0] = row_sca.isel(time=row_index).values
                    panel_extents[row][0] = reconstructed_extent
                    missing_labels[row][0].set_visible(False)
                    axes[row, 0].set_title("Reconstructed daily SCA", y=1.02)
                    if method is not None:
                        images[row][3].set_data(
                            colorize_method(method.isel(time=row_index).values)
                        )
                        panel_values[row][3] = method.isel(time=row_index).values
                        panel_extents[row][3] = reconstructed_extent
                        missing_labels[row][3].set_visible(False)
                        axes[row, 3].set_title(
                            "Pixel reconstruction method", y=1.02
                        )
                    else:
                        images[row][3].set_data(colorize_method(blank))
                        panel_values[row][3] = blank
                        panel_extents[row][3] = reconstructed_extent
                        missing_labels[row][3].set_text("No method map")
                        missing_labels[row][3].set_visible(True)
                        axes[row, 3].set_title(
                            "Pixel reconstruction method", y=1.02
                        )
                else:
                    for panel in (0, 3):
                        images[row][panel].set_data(
                            colorize_method(blank) if panel == 3 else colorize(blank)
                        )
                        panel_values[row][panel] = blank
                        panel_extents[row][panel] = reconstructed_extent
                        missing_labels[row][panel].set_text("Date unavailable")
                        missing_labels[row][panel].set_visible(True)
                lr_paths = lowres_by_date.get(date_key)
                hr_paths = highres_by_date.get(date_key)
                lr_sensor = (
                    infer_lr_label(lr_paths[0])
                    if lr_paths else "Unknown sensor"
                )
                hr_sensor = (
                    infer_hr_label(hr_paths)
                    if hr_paths else "Unknown sensor"
                )
                update_raw_panel(
                    row, 1, lr_paths, "Low-resolution SCF", lr_sensor
                )
                update_raw_panel(
                    row, 2, hr_paths, "High-resolution SCF", hr_sensor
                )
                for panel in range(4):
                    axes[row, panel].set_xlim(reconstructed_extent[:2])
                    axes[row, panel].set_ylim(reconstructed_extent[2:])
            figure.suptitle(
                f"Daily SCA comparison — {date_iso}  "
                f"(day {index + 1}/{sca.sizes['time']})",
                fontsize=14,
            )
            figure.canvas.draw_idle()

        def slider_changed(value: float) -> None:
            show_day(round(value))

        def key_pressed(event) -> None:
            current = int(round(time_slider.val))
            if event.key in {"right", "up", "pagedown"}:
                time_slider.set_val(min(current + 1, sca.sizes["time"] - 1))
            elif event.key in {"left", "down", "pageup"}:
                time_slider.set_val(max(current - 1, 0))
            elif event.key == "home":
                time_slider.set_val(0)
            elif event.key == "end":
                time_slider.set_val(sca.sizes["time"] - 1)

        def mouse_scrolled(event) -> None:
            if event.inaxes not in {*axes.flat, slider_axis}:
                return
            current = int(round(time_slider.val))
            time_slider.set_val(
                int(np.clip(current + int(event.step), 0, sca.sizes["time"] - 1))
            )

        def mouse_clicked(event) -> None:
            nonlocal selected_marker
            if event.button != 1 or event.xdata is None or event.ydata is None:
                return
            selected = [
                (row, panel)
                for row in range(row_count)
                for panel in range(4)
                if event.inaxes is axes[row, panel]
            ]
            if not selected:
                return
            row, panel = selected[0]
            values = panel_values[row][panel]
            extent = panel_extents[row][panel]
            if values.ndim != 2 or (
                values.size == 1 and not np.isfinite(values[0, 0])
            ):
                pixel_info.set_text("No raster value is available in this panel")
                figure.canvas.draw_idle()
                return
            pixel = pixel_at_coordinate(
                float(event.xdata), float(event.ydata), values.shape, extent
            )
            if pixel is None:
                pixel_info.set_text("The click is outside this raster's extent")
                figure.canvas.draw_idle()
                return
            pixel_row, pixel_column = pixel
            value = float(values[pixel_row, pixel_column])
            panel_names = (
                "Reconstructed daily SCA",
                "Low-resolution SCF",
                "High-resolution SCF",
                "Reconstruction method",
            )
            pixel_info.set_text(
                f"{row_names[row]} — {panel_names[panel]} — "
                f"{describe_pixel_value(value, panel)} — "
                f"row {pixel_row}, column {pixel_column} — "
                f"x={event.xdata:.2f}, y={event.ydata:.2f}"
            )
            if selected_marker is not None:
                selected_marker.remove()
            (selected_marker,) = axes[row, panel].plot(
                event.xdata,
                event.ydata,
                marker="+",
                markersize=12,
                markeredgewidth=2,
                color="#ff2d2d",
                linestyle="none",
            )
            figure.canvas.draw_idle()

        time_slider.on_changed(slider_changed)
        figure.canvas.mpl_connect("key_press_event", key_pressed)
        figure.canvas.mpl_connect("scroll_event", mouse_scrolled)
        figure.canvas.mpl_connect("button_press_event", mouse_clicked)
        show_day(0)
        plt.show()
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == "__main__":
    main()
