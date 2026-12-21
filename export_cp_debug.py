#!/usr/bin/env python3
"""Add daily GAM probability inputs to a copy of a completed SCA NetCDF."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from netCDF4 import Dataset
from tqdm import tqdm

from downscaling import get_cp_scf
from gam import estimate_sca_from_scf, get_CP_sca
from historical_scf_bounds import aggregate_hr_stack_to_scf
from loading import discover_files, load_3Dstack, load_df, lr_grid_hr_window
from utils import get_CP, get_LR_mask, get_mask_indices, hr_scf_invalid_cutoff, load_config, load_mask


def build_tables(config, dates, n_jobs):
    """Rebuild the historical maps with the production workflow's settings."""
    ratio = config["pixel_ratio"]
    threshold = hr_scf_invalid_cutoff(config)
    snow_threshold = config.get("snow_thres", 15)
    dem = config["DEM_path"]
    hr_pattern = config.get("HR_pattern", "*/*_SnowFLAKES.tif")
    sources = {}
    for sensor, source in config["HR_directories"].items():
        if isinstance(source, str):
            sources[sensor] = discover_files(source, hr_pattern)
        elif source is not None:
            sources[sensor] = discover_files(source["directory"], source.get("pattern", hr_pattern))
    _, history, _ = load_df(sources, [], dates[0], dates[-1], [])
    if history.empty:
        raise ValueError("No matching historical HR scenes")
    hr_window = None
    if config.get("use_lr_grid", False):
        lr_paths = discover_files(config["LR_directory"], config.get("LR_pattern", "MOD10*.tif"))
        hr_window, _ = lr_grid_hr_window(lr_paths, dem, ratio)
    mask, _, _, _, info = load_mask(
        dem, dem_suffix="DEM", water_suffix="Water_Mask", glacier_suffix="glacier_mask",
        pixel_ratio=ratio, include_glacier=False, lr_window_hr=hr_window,
    )
    indices = hr_window or get_mask_indices(mask, info, None, resType="HR", pixel_ratio=ratio)
    x0, x1, y0, y1 = indices
    hr_mask = mask[y0:y1 + 1, x0:x1 + 1]
    lr_mask = get_LR_mask(hr_mask, pixel_ratio=ratio, nv_thres=config.get("nv_thres", 40))
    codes = [200, 205, 210, 215, 255, 254]
    print(f"Loading {len(history)} historical HR dates", flush=True)
    hr, _ = load_3Dstack(
        history, mask, indices, codes=[code for code in codes if code != 215],
        binary=True, snow_thres=snow_threshold, N_proc=n_jobs,
    )
    scf = aggregate_hr_stack_to_scf(hr, pixel_ratio=ratio, nv_thres=threshold)
    params = {"pixel_ratio": ratio, "nv_thres": threshold, "scf_min": False, "scf_max": False}
    print("Building local SCF and basin SCA lookup tables", flush=True)
    cp, _, cp_ranges = get_cp_scf(
        history, mask, info, indices, 10, 10, codes=codes, params_scf=params,
        N_proc=n_jobs, stack_HR=hr, stack_HR_scf=scf,
    )
    params.update(pixel_ratio=hr_mask.shape, nv_thres=hr_mask.size)
    cp_sca, _, sca_ranges = get_cp_scf(
        history, mask, info, indices, 10, 10, codes=codes, params_scf=params,
        N_proc=n_jobs, stack_HR=hr,
    )
    return hr_mask, lr_mask, cp, cp_ranges, cp_sca, sca_ranges


def export_debug(config, output, n_jobs):
    prefix = f"{config['catchment']}_{config['hy_xxxx']}"
    directory = Path(config["outfld"])
    source = directory / f"{prefix}_SCA_GAM.nc"
    if output.resolve() == source.resolve():
        raise ValueError("Choose a separate output for the debug NetCDF")
    with xr.open_dataset(source) as original:
        dates = original.time.values
        hr_shape = (original.sizes["y"], original.sizes["x"])
    with xr.open_dataset(directory / f"{prefix}_SCF_interp.nc") as coarse:
        scf = coarse["SCF"].transpose("time", "y", "x")
        if not np.array_equal(scf.time.values, dates):
            raise ValueError("SCA and SCF dates must match")
        hr_mask, lr_mask, cp, cp_ranges, cp_sca, sca_ranges = build_tables(config, dates, n_jobs)
        if hr_mask.shape != hr_shape or lr_mask.shape != scf.shape[1:]:
            raise ValueError("Rebuilt masks do not match the saved raster grids")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp_dir:
            temp_output = Path(temp_dir) / output.name
            copyfile(source, temp_output)
            with Dataset(temp_output, "a") as out:
                options = dict(
                    compression="zlib", complevel=4, fill_value=np.float32(np.nan),
                    chunksizes=(1, *hr_shape),
                )
                local = out.createVariable("CP", "f4", ("time", "y", "x"), **options)
                basin = out.createVariable("CP_sca", "f4", ("time", "y", "x"), **options)
                basin_sca = out.createVariable("SCA_for_CP_sca", "f4", ("time",))
                local.long_name = "Historical snow probability conditioned on local coarse SCF"
                basin.long_name = "Historical snow probability conditioned on basin SCA"
                basin_sca.long_name = "Basin SCA input to the GAM before HR gap filling"
                basin_sca.units = "percent"
                for variable in (local, basin):
                    variable.units = "1"
                    variable.grid_mapping = out.variables["SCA"].grid_mapping
                    variable.comment = (
                        "GAM input map shown for all unmasked pixels. "
                        "Historical snow frequency uses only snow and snow-free observations. "
                        "Unavailable lookup values use the GAM fallback of 0.5. "
                        "See reconstruction_method for pixels filled by the GAM."
                    )
                # The coarse season fits in memory and can be read in one pass.
                for i, coarse_day in enumerate(tqdm(scf.values, desc="Writing daily CP maps")):
                    sca = estimate_sca_from_scf(coarse_day, lr_mask)
                    basin_sca[i] = sca
                    local_day = get_CP(coarse_day, cp_ranges, cp, pixel_ratio=config["pixel_ratio"])
                    basin_day = get_CP_sca(sca, sca_ranges, cp_sca)
                    for target, values in ((local, local_day), (basin, basin_day)):
                        values[np.isnan(values)] = 0.5
                        values[hr_mask] = np.nan
                        target[i] = values
            temp_output.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="Workers for rebuilding the lookups")
    args = parser.parse_args()
    export_debug(load_config(args.config), args.output, args.jobs)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
