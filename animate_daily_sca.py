#!/usr/bin/env python3
"""Animate a season of reconstructed SCA with its same-day source rasters."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FFMpegWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from tqdm import tqdm

from utils import load_config
from view_daily_sca import (
    NO_SNOW_COLOR, SNOW_CMAP, SPECIAL_COLORS, SPECIAL_LABELS,
    colorize, extract_date_key, get_cube, infer_hr_label, infer_lr_label,
    pixel_extent, read_and_combine,
)

# The viewer selects an interactive backend on desktops. MP4 rendering uses Agg.
matplotlib.use("Agg")


BACKGROUND = "#f4f6fa"
INK = "#16283e"
ACCENT = "#007f83"


def read_run_table(csv_path, dates):
    table = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if not table.index.is_unique or not table.index.equals(dates):
        raise ValueError(f"{csv_path}: CSV dates must match the NetCDF time coordinate")
    if "SCA final" not in table:
        raise ValueError(f"{csv_path}: missing the 'SCA final' time series")
    return table


def source_paths(table, column_prefix):
    """Use the exact rasters recorded for each date by the reconstruction run."""
    columns = table.filter(like=column_prefix)
    paths_by_date = []
    for day, entries in columns.iterrows():
        paths = tuple(Path(value) for value in entries.dropna() if value != "M")
        for path in paths:
            if extract_date_key(path) != day.strftime("%Y%m%d"):
                raise ValueError(f"{day.date()}: source file date does not match: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"{day.date()}: source raster not found: {path}")
        paths_by_date.append(paths)
    return paths_by_date


def show_source(image, status, paths, extent, label):
    if not paths:
        image.set_visible(False)
        status.set_text("No acquisition")
        return
    array, source_extent = read_and_combine(paths)
    image.set_data(array)
    image.set_extent(source_extent)
    image.set_visible(True)
    status.set_text(label)
    # Keep one map window even when the MODIS tile covers a much larger region.
    image.axes.set_xlim(extent[:2])
    image.axes.set_ylim(extent[2:])


def daily_maps(cube):
    """Read consecutive days together to avoid decompressing a chunk per frame."""
    bytes_per_frame = cube.sizes["x"] * cube.sizes["y"] * cube.dtype.itemsize
    block_size = max(1, (96 * 1024**2) // bytes_per_frame)
    for start in range(0, cube.sizes["time"], block_size):
        yield from cube.isel(time=slice(start, start + block_size)).values


def render_animation(cube, table, output, catchment, season, fps, debug=None):
    dates = table.index
    hr_paths = source_paths(table, "HR_fileName")
    lr_paths = source_paths(table, "LR_fileName")
    lr_labels = [infer_lr_label(paths[0]) if paths else "" for paths in lr_paths]
    lr_title = "Original MODIS SCF"
    if set(lr_labels) - {"", "MODIS", "MODIS Aqua"}:
        lr_title = "Original low-resolution SCF"
    sca = table["SCA final"].to_numpy(dtype=float)
    extent = (*pixel_extent(cube.x.values), *pixel_extent(cube.y.values))
    colors = ListedColormap(colorize(np.arange(256)), name="snow_cover")
    colors.set_bad("#dfe4eb")
    norm = BoundaryNorm(np.arange(257) - 0.5, colors.N, clip=True)

    map_count = 5 if debug is not None else 3
    fig = plt.figure(figsize=(18 if debug is not None else 14.4, 8.6), facecolor=BACKGROUND)
    grid = fig.add_gridspec(
        2, map_count, left=0.075, right=0.95, bottom=0.095, top=0.83,
        hspace=0.46, wspace=0.12, height_ratios=(2.65, 1),
    )
    fig.text(0.075, 0.955, f"{catchment.replace('_', ' ')}  |  {season}", color=ACCENT,
             fontsize=13, weight="bold")
    fig.text(0.075, 0.91, "Daily snow cover", color=INK, fontsize=28, weight="bold")
    date_text = fig.text(0.95, 0.92, "", ha="right", color=INK, fontsize=22,
                         weight="bold")

    images, statuses = [], []
    titles = ["Reconstructed SCA", "Original high-resolution SCF", lr_title]
    if debug is not None:
        titles.extend(("CP · Local SCF", "CP_sca · Basin SCA"))
    probability_colors = matplotlib.colormaps["viridis"].with_extremes(bad="#dfe4eb")
    probability_norm = Normalize(0, 1)
    for column, title in enumerate(titles):
        ax = fig.add_subplot(grid[0, column], facecolor="#e8edf3")
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=10)
        cmap, normalization = (probability_colors, probability_norm) if column >= 3 else (colors, norm)
        images.append(ax.imshow(np.zeros((1, 1)), cmap=cmap, norm=normalization, extent=extent,
                                interpolation="nearest", origin="upper"))
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#cdd7e3")
        statuses.append(ax.text(0.5, -0.035, "", ha="center", va="top",
                                transform=ax.transAxes, fontsize=11, color=INK))

    scale_ax = fig.add_axes((0.075, 0.335, 0.125 if debug is not None else 0.185, 0.015))
    scale = fig.colorbar(ScalarMappable(norm=Normalize(0, 100), cmap=SNOW_CMAP),
                         cax=scale_ax, orientation="horizontal", ticks=(0, 50, 100))
    scale.ax.tick_params(labelsize=9, length=2, colors=INK)
    scale.ax.set_xticklabels(("0%", "50%", "100%"))
    scale.outline.set_visible(False)
    fig.legend(
        handles=[
            Patch(facecolor=NO_SNOW_COLOR, label="Snow-free"),
            *(Patch(facecolor=SPECIAL_COLORS[code], label=SPECIAL_LABELS[code])
              for code in SPECIAL_COLORS),
        ],
        loc="center right", bbox_to_anchor=(0.73 if debug is not None else 0.95, 0.342), ncol=7,
        frameon=False, labelcolor=INK, fontsize=10, columnspacing=1.2,
    )
    if debug is not None:
        cp_scale_ax = fig.add_axes((0.76, 0.335, 0.19, 0.015))
        cp_scale = fig.colorbar(
            ScalarMappable(norm=probability_norm, cmap=probability_colors),
            cax=cp_scale_ax, orientation="horizontal", ticks=(0, 0.5, 1),
        )
        cp_scale.ax.tick_params(labelsize=9, length=2, colors=INK)
        cp_scale.outline.set_visible(False)

    series_ax = fig.add_subplot(grid[1, :], facecolor="white")
    series_ax.plot(dates, sca, color=INK, linewidth=1.55)
    marker = series_ax.axvline(dates[0], color=ACCENT, linewidth=1.8)
    point, = series_ax.plot([], [], "o", color=ACCENT, markersize=6,
                           markeredgecolor="white", zorder=4)
    series_ax.set_title("Reconstructed snow-covered area", loc="left", color=INK,
                        weight="bold", fontsize=13, pad=10)
    series_ax.set_ylabel("Basin area (%)", color=INK)
    series_ax.set_xlim(dates[0] - pd.Timedelta(hours=12),
                       dates[-1] + pd.Timedelta(hours=12))
    series_ax.set_ylim(0, 105)
    series_ax.set_yticks((0, 25, 50, 75, 100))
    series_ax.xaxis.set_major_locator(mdates.MonthLocator())
    series_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    series_ax.tick_params(length=0, pad=6, labelcolor=INK)
    series_ax.grid(axis="y", color="#e1e7ef")
    for spine in series_ax.spines.values():
        spine.set_visible(False)

    html_player = output.suffix.lower() == ".html"
    output.parent.mkdir(parents=True, exist_ok=True)

    def update_frame(day, frame, index, feature_maps):
        date_text.set_text(day.strftime("%d %b %Y"))
        images[0].set_data(frame)
        show_source(images[1], statuses[1], hr_paths[index], extent,
                    infer_hr_label(hr_paths[index]) if hr_paths[index] else "")
        show_source(images[2], statuses[2], lr_paths[index], extent, lr_labels[index])
        for image, values in zip(images[3:], feature_maps, strict=True):
            image.set_data(values)
        if debug is not None:
            statuses[4].set_text(f"Basin SCA input {cp_sca_input[index]:.2f}%")
        marker.set_xdata([day, day])
        point.set_data([day], [sca[index]])

    features = []
    if debug is not None:
        features = [daily_maps(debug[name].transpose("time", "y", "x"))
                    for name in ("CP", "CP_sca")]
        cp_sca_input = debug["SCA_for_CP_sca"].values
    frames = zip(dates, daily_maps(cube), *features, strict=True)
    progress = tqdm(frames, total=len(dates), desc="Rendering daily maps", unit="day")
    try:
        if html_player:
            encoded_frames = []
            for i, (day, frame, *feature_maps) in enumerate(progress):
                update_frame(day, frame, i, feature_maps)
                buffer = BytesIO()
                fig.savefig(
                    buffer, format="jpeg", dpi=70,
                    pil_kwargs={"quality": 72, "optimize": True},
                )
                encoded_frames.append(b64encode(buffer.getvalue()).decode("ascii"))
            template = Path(__file__).with_name("animation_player.html").read_text(encoding="utf-8")
            output.write_text(
                template.replace("__FRAMES__", json.dumps(encoded_frames))
                .replace("__FPS__", str(fps)),
                encoding="utf-8",
            )
        else:
            writer = FFMpegWriter(
                fps=fps, codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            )
            with TemporaryDirectory(dir=output.parent) as temp_dir:
                temp_output = Path(temp_dir) / output.name
                with writer.saving(fig, str(temp_output), dpi=100):
                    for i, (day, frame, *feature_maps) in enumerate(progress):
                        update_frame(day, frame, i, feature_maps)
                        writer.grab_frame()
                temp_output.replace(output)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Reconstruction config JSON")
    parser.add_argument("--season", help="Override the configured season (e.g. hy1516)")
    parser.add_argument("--output", type=Path, help="Destination MP4 or self-contained HTML player")
    parser.add_argument("--debug-netcdf", type=Path, help="SCA NetCDF with CP debug variables")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second (default: 12)")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    config = load_config(args.config)
    season = args.season or config["hy_xxxx"]
    catchment = config["catchment"]
    prefix = f"{catchment}_{season}"
    run_directory = Path(config["outfld"])
    output = args.output or run_directory / f"{prefix}_animation.html"
    if output.suffix.lower() not in {".mp4", ".html"}:
        parser.error("--output must end in .mp4 or .html")
    if output.suffix.lower() == ".mp4" and not FFMpegWriter.isAvailable():
        parser.error("ffmpeg is required and must be available on PATH for MP4 output")
    source = args.debug_netcdf or run_directory / f"{prefix}_SCA_GAM.nc"
    with xr.open_dataset(source) as dataset:
        ordered = dataset
        if dataset.x.values[0] > dataset.x.values[-1]:
            ordered = ordered.isel(x=slice(None, None, -1))
        if dataset.y.values[0] < dataset.y.values[-1]:
            ordered = ordered.isel(y=slice(None, None, -1))
        cube = get_cube(ordered, "SCA")
        if not cube.sizes["time"]:
            raise ValueError("The reconstructed NetCDF has no daily frames")
        dates = pd.DatetimeIndex(cube.time.values)
        table = read_run_table(run_directory / f"{prefix}_SCF_interp.csv", dates)
        debug = ordered if args.debug_netcdf else None
        render_animation(cube, table, output, catchment, season, args.fps, debug=debug)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
