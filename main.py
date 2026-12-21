#!/usr/bin/env python3
"""Interpolate LR SCF with historical templates and reconstruct HR SCA with GAM."""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from loading import (
    dem_lr_read_windows, discover_files, get_mask_indices, load_3Dstack, load_df, load_mask,
    lr_grid_hr_window, validate_raster_grid,
)
from gam import run_gam
from glacier_reconstruction import propagate_glacier_values
from downscaling import get_cp_scf
from dask_runtime import gateway_joblib_backend
from historical_scf_bounds import aggregate_hr_stack_to_scf
from sca_constrained_reconstruction import lr_cell_weights_from_mask
from scf_interpolation import interpolate_lr_scf
from utils import get_new_info, hr_scf_invalid_cutoff, load_config, save_nc


def _season_dates(config):
    if "date_start" in config and "date_end" in config:
        return config["date_start"], config["date_end"], None
    season = config["hy_xxxx"]
    if config["emisphere"] == "South":
        return f"20{season[2:4]}-04-01", f"20{season[4:6]}-03-31", season
    return f"20{season[2:4]}-10-01", f"20{season[4:6]}-09-30", season


def _lr_info(info, pixel_ratio, indices):
    """Build LR georeferencing metadata from the HR grid and LR crop."""
    i0, iend, j0, jend = indices
    ratio_y, ratio_x = (pixel_ratio, pixel_ratio) if isinstance(pixel_ratio, int) else pixel_ratio
    gt = info["geotransform"]
    updated = info.copy()
    updated["geotransform"] = (
        gt[0] + i0 * gt[1] * ratio_x, gt[1] * ratio_x, gt[2],
        gt[3] + j0 * gt[5] * ratio_y, gt[4], gt[5] * ratio_y,
    )
    updated["extent"] = [
        updated["geotransform"][0],
        updated["geotransform"][3] + (jend - j0 + 1) * updated["geotransform"][5],
        updated["geotransform"][0] + (iend - i0 + 1) * updated["geotransform"][1],
        updated["geotransform"][3],
    ]
    updated["X_Y_raster_size"] = [iend - i0 + 1, jend - j0 + 1]
    return updated


def _save_sca_comparison_plot(df, path):
    """Save the same two-panel HR/LR plot used by the original workflow."""
    required = {"SCA final", "sca_HR", "cloud_perc_HR", "sca_LR", "cloud_perc_LR"}
    if not required.issubset(df.columns):
        return False
    plt.rcParams.update({"font.size": 16})
    fig = plt.figure(figsize=(20, 10))
    ax1 = fig.add_subplot(211)
    ax1.set_title("Reconstructed SCA and original HR acquisitions")
    ax1.plot(df.index, df["SCA final"], color="black", linewidth=4,
             label="Reconstructed SCA")
    mask_hr = df["cloud_perc_HR"] != 100
    ax1.errorbar(df.index[mask_hr], df["sca_HR"][mask_hr],
                 yerr=[np.zeros(mask_hr.sum()), df["cloud_perc_HR"][mask_hr]],
                 fmt="none", ecolor="gold", elinewidth=2, capsize=2,
                 label="Cloud cover", alpha=0.5)
    ax1.plot(df.index[mask_hr], df["sca_HR"][mask_hr], "o", color="cyan",
             markersize=4, label="HR SCA")
    ax1.set_ylim([-5, 105]); ax1.set_ylabel("SCA [%]"); ax1.set_xticks([])
    ax1.legend(loc="upper right"); ax1.grid(True, alpha=0.3)
    ax2 = fig.add_subplot(212, sharex=ax1)
    ax2.set_title("Reconstructed SCA and original LR acquisitions")
    ax2.plot(df.index, df["SCA final"], color="black", linewidth=4,
             label="Reconstructed SCA")
    mask_lr = df["cloud_perc_LR"] != 100
    ax2.errorbar(df.index[mask_lr], df["sca_LR"][mask_lr],
                 yerr=[np.zeros(mask_lr.sum()), df["cloud_perc_LR"][mask_lr]],
                 fmt="none", ecolor="gold", elinewidth=2, capsize=3,
                 label="Cloud cover", alpha=0.5)
    ax2.plot(df.index[mask_lr], df["sca_LR"][mask_lr], "o", color="tab:red",
             markersize=4, label="LR SCA")
    ax2.set_ylim([-5, 105]); ax2.set_ylabel("SCA [%]")
    ax2.legend(loc="upper right"); ax2.grid(True, alpha=0.3)
    locator = mdates.MonthLocator()
    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.savefig(path, dpi=150)
    fig.savefig(path.rsplit(".", 1)[0] + ".svg")
    plt.close(fig)
    return True


def run_scf_interpolation(config_path="config/config_aguirre.json", save=True,
                          use_dask_gateway=None, dask_workers=None,
                          dask_gateway_address=None, season_override=None):
    config = load_config(config_path)
    if season_override is not None:
        config["hy_xxxx"] = season_override
    gateway_config = config.get("dask_gateway", {})
    if not isinstance(gateway_config, dict):
        raise ValueError("dask_gateway configuration must be an object")
    gateway_enabled = (
        gateway_config.get("enabled", False)
        if use_dask_gateway is None else use_dask_gateway
    )
    workers = (
        gateway_config.get("workers", 4)
        if dask_workers is None else dask_workers
    )
    gateway_address = (
        gateway_config.get("address")
        if dask_gateway_address is None else dask_gateway_address
    )
    cluster_options = gateway_config.get("cluster_options", {})
    with gateway_joblib_backend(
        enabled=gateway_enabled,
        workers=workers,
        address=gateway_address,
        cluster_options=cluster_options,
    ):
        return _run_scf_interpolation(config, save=save)


def _run_scf_interpolation(config, save=True):
    date_start, date_end, season = _season_dates(config)
    hr_pattern = config.get("HR_pattern", "*/*_SnowFLAKES.tif")
    hr_lists = {}
    for sensor, source in config.get("HR_directories", {}).items():
        if source is None:
            continue
        folder = source if isinstance(source, str) else source["directory"]
        pattern = hr_pattern if isinstance(source, str) else source.get("pattern", hr_pattern)
        hr_lists[sensor] = discover_files(folder, pattern)
    if not any(hr_lists.values()):
        raise FileNotFoundError("No HR files matched the configured HR directories")
    lr_list = discover_files(config["LR_directory"], config.get("LR_pattern", "MOD10*.tif"))
    if not lr_list:
        raise FileNotFoundError("No LR files matched the configured LR directory")

    pixel_ratio = config["pixel_ratio"]
    hr_invalid_cutoff = hr_scf_invalid_cutoff(config)
    dem_path = config["DEM_path"]
    use_lr_grid = config.get("use_lr_grid", False)
    for sensor, files in hr_lists.items():
        if files:
            validate_raster_grid(files[0], dem_path, pixel_ratio=1, label=f"{sensor} HR raster")
    df, df_history, _ = load_df(
        hr_lists, lr_list, date_start, date_end, [],
        exclude_LR=config.get("exclude_LR", False),
    )
    hr_window = None
    lr_read_windows = None
    if use_lr_grid:
        if not df.ne("M").to_numpy().any():
            raise ValueError(f"No HR or LR acquisitions from {date_start} through {date_end}.")
        hr_window, info_lr = lr_grid_hr_window(lr_list, dem_path, pixel_ratio)
    else:
        season_lr_paths = set(df.filter(like="LR_fileName").to_numpy().ravel()) - {"M"}
        lr_read_windows = dem_lr_read_windows(sorted(season_lr_paths), dem_path, pixel_ratio)

    os.makedirs(config["outfld"], exist_ok=True)
    mask, _, _, mask_lr, info = load_mask(
        dem_path, pixel_ratio=pixel_ratio, dem_suffix="DEM",
        water_suffix="Water_Mask", glacier_suffix="glacier_mask",
        include_glacier=False, lr_window_hr=hr_window,
    )
    if use_lr_grid:
        indices_hr = hr_window
        lr_width, lr_height = info_lr["X_Y_raster_size"]
        indices_lr = (0, lr_width - 1, 0, lr_height - 1)
    else:
        indices_hr = get_mask_indices(mask, info, None, resType="HR", pixel_ratio=pixel_ratio)
        indices_lr = get_mask_indices(mask, info, None, resType="LR", pixel_ratio=pixel_ratio)
        info_lr = _lr_info(info, pixel_ratio, indices_lr)
    i0_hr, iend_hr, j0_hr, jend_hr = indices_hr
    analysis_mask_hr = mask[j0_hr:jend_hr + 1, i0_hr:iend_hr + 1]
    codes = [200, 205, 210, 215, 255, 254]
    hr_codes = [code for code in codes if code != 215]
    parallel_jobs = config.get("parallel_jobs", 8)
    stack_hr, df = load_3Dstack(
        df, mask, indices_hr, resType="HR", codes=hr_codes, binary=True,
        snow_thres=config.get("snow_thres", 15), compute_stats=True,
        N_proc=parallel_jobs,
    )
    original_hr_valid = _valid(stack_hr) | (stack_hr == 215)
    # The historical archive supplies SCF templates, GAM training data, and
    # variability/conditional-probability features.
    stack_hr_history, df_history = load_3Dstack(
        df_history, mask, indices_hr, resType="HR", codes=hr_codes, binary=True,
        snow_thres=config.get("snow_thres", 15), compute_stats=True,
        N_proc=parallel_jobs,
    )
    historical_scf = aggregate_hr_stack_to_scf(
        stack_hr_history, pixel_ratio=pixel_ratio,
        nv_thres=hr_invalid_cutoff,
    )
    stack_scf, df = load_3Dstack(
        df, mask_lr, indices_lr, resType="LR", codes=codes,
        cloud_thres=config.get("cloud_threshold", 95), compute_stats=True,
        N_proc=parallel_jobs, read_windows=lr_read_windows,
    )
    i0_lr, iend_lr, j0_lr, jend_lr = indices_lr
    analysis_mask_lr = np.asarray(
        mask_lr[j0_lr:jend_lr + 1, i0_lr:iend_lr + 1], dtype=bool
    )

    weights = lr_cell_weights_from_mask(
        analysis_mask_hr, pixel_ratio, target_shape=stack_scf.shape[:2]
    )
    hr_mean_cloud_fraction = config.get("template_hr_mean_max_cloud_fraction")
    result, diagnostics = interpolate_lr_scf(
        stack_scf, df.index.values, historical_scf, df_history.index.values,
        mask_lr=analysis_mask_lr, cell_weights=weights,
        stack_hr=stack_hr, pixel_ratio=pixel_ratio, mask_hr=analysis_mask_hr,
        nv_thres=hr_invalid_cutoff,
        max_window_days=config.get("pixelwise_window_days", 5),
        max_anchor_cloud_fraction=config.get("max_anchor_cloud_fraction", 0.1),
        max_template_cloud_fraction=config.get(
            "max_template_cloud_fraction", 0.1
        ),
        template_top_k=config.get("template_top_k", 10),
        template_spatial_weight=config.get("template_spatial_weight", 0),
        template_min_overlap_fraction=config.get("template_min_overlap_fraction", 0.5),
        historical_stack_hr=(
            stack_hr_history
            if hr_mean_cloud_fraction is not None or config.get("template_hr_pattern_matching", False)
            else None
        ),
        hr_mean_max_cloud_fraction=hr_mean_cloud_fraction,
        hr_max_disagreement_percent=config.get(
            "template_hr_max_disagreement_percent", 10.0
        ),
    )
    scf_interp_result = result.copy()
    delta, epsilon = 10, 10
    params_scf = {
        "pixel_ratio": pixel_ratio, "nv_thres": hr_invalid_cutoff,
        "scf_min": False, "scf_max": False,
    }
    cp_scf, _, scf_range = get_cp_scf(
        df_history, mask, info, indices_hr, delta, epsilon,
        codes=codes,
        snow_thres=config.get("snow_thres", 15), params_scf=params_scf,
        outfld=config["outfld"], save=False, N_proc=parallel_jobs,
        stack_HR=stack_hr_history, stack_HR_scf=historical_scf,
    )
    params_sca = {
        "pixel_ratio": analysis_mask_hr.shape,
        "nv_thres": analysis_mask_hr.size,
        "scf_min": False, "scf_max": False,
    }
    cp_sca, _, sca_range = get_cp_scf(
        df_history, mask, info, indices_hr, delta, epsilon,
        codes=codes,
        snow_thres=config.get("snow_thres", 15), params_scf=params_sca,
        outfld=config["outfld"], save=False, N_proc=parallel_jobs,
        stack_HR=stack_hr_history,
    )
    features = [
        "SCA", "elevation", "slope", "N_S_aspect", "E_W_aspect",
        "CP", "CP_sca", "label_before", "label_after",
    ]
    from pygam import l, s
    terms = l(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + l(7) + l(8)
    # The CP training features depend on the HR aggregation cutoff.
    cache_tag = f"valid_observations_cutoff_{hr_invalid_cutoff}"
    gam_csv = os.path.join(config["outfld"], f"training_set_{cache_tag}.csv")
    gam_pickle = os.path.join(config["outfld"], f"gam_terms_{cache_tag}.pickle")
    glacier_propagated = propagate_glacier_values(
        stack_hr, df.index.values, stack_hr_history, df_history.index.values
    )
    gam_hr, _, df = run_gam(
        gam_csv, gam_pickle, features, terms, df, df_history, result,
        stack_hr, stack_hr_history, scf_range, cp_scf, mask, indices_hr,
        dem_path, nsamples=config.get("gam_nsamples", 10),
        pixel_ratio=pixel_ratio, nv_thres=hr_invalid_cutoff,
        mask_nv_thres=config.get("nv_thres", 40),
        codes=codes, nclusters=config.get("gam_nclusters", 5),
        lam_par={"lam_min": 1e-2, "lam_max": 1e4, "n": 100},
        cloud_thres_train=config.get("gam_cloud_threshold", 2),
        N_proc=parallel_jobs,
        ow=False, CP_sca_dic=cp_sca, sca_range_dic=sca_range,
        prediction_batch_size=config.get("gam_prediction_batch_size", 25000),
    )
    provenance = np.zeros(gam_hr.shape, dtype=np.uint8)
    provenance[original_hr_valid] = 1
    provenance[(~original_hr_valid) & _valid(gam_hr)] = 4
    provenance[glacier_propagated] = 5
    if save:
        outfld = config["outfld"]
        os.makedirs(outfld, exist_ok=True)
        season_label = season or f"{date_start}_{date_end}"
        outname = os.path.join(outfld, f"{config['catchment']}_{season_label}_SCF_interp.nc")
        save_nc(outname, scf_interp_result, info_lr, df,
                "SCF", "percent", dtype="float32")
        save_nc(
            os.path.join(outfld, f"{config['catchment']}_{season_label}_SCA_GAM.nc"),
            gam_hr, get_new_info(mask, info, indices_hr), df,
            "SCA", "percent", dtype="float32",
            auxiliary_vars={
                "reconstruction_method": (
                    provenance,
                    {
                        "long_name": "pixel reconstruction method",
                        "flag_values": np.array([0, 1, 4, 5], dtype=np.uint8),
                        "flag_meanings": "not_applicable high_resolution_observation gam_gap_fill glacier_carry_forward",
                    },
                )
            },
        )
        _save_sca_comparison_plot(
            df, os.path.join(outfld, f"SCA_initial_final_{season_label}.png")
        )
        df.to_csv(os.path.join(outfld, f"{config['catchment']}_{season_label}_SCF_interp.csv"))
    return result, diagnostics, df


def _valid(values):
    return np.isfinite(values) & (values >= 0) & (values <= 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config_maipo.json")
    parser.add_argument(
        "--season",
        help="hydrological season override, for example hy1516",
    )
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--dask-gateway", action="store_true", default=None,
        help="run Joblib parallel sections on the configured Dask Gateway",
    )
    parser.add_argument(
        "--dask-workers", type=int,
        help="number of Gateway workers to request (default: config or 4)",
    )
    parser.add_argument(
        "--dask-gateway-address",
        help="Gateway API address (default: config or site Dask settings)",
    )
    args = parser.parse_args()
    run_scf_interpolation(
        args.config,
        save=not args.no_save,
        use_dask_gateway=args.dask_gateway,
        dask_workers=args.dask_workers,
        dask_gateway_address=args.dask_gateway_address,
        season_override=args.season,
    )
