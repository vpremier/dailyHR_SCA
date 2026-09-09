#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  9 10:42:05 2025

@author: vpremier
"""

import os
import sys
import time

import glob
from pygam import s, l

from datetime import datetime as dt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import xarray as xr
import pickle
import geopandas as gpd


from utils import *
from loading import *
from downscaling import *
from historical_block import run_hist_block
from gam import run_gam
from event_driven_sca.forcing import load_event_snowlines
from event_driven_sca.algorithm import retime_binary_snow_accumulation
from reconstruction_provenance import EVENT_DRIVEN_SNOWLINE_ADJUSTMENT
from historical_scf_bounds import (
    aggregate_hr_stack_to_scf,
    constrain_scf_with_historical_bounds,
    constrain_and_reconstruct_scf,
)
from sca_constrained_reconstruction import (
    lr_cell_weights_from_mask,
    reconstruct_scf_from_sca,
)


def run_daily_sca(config_path):

    #%%------------------------ Setup: load the config------------------------
    
    
    config = load_config(config_path)
    event_config = config.get("event_driven_interpolation", {})
    sca_interpolation_config = config.get("sca_constrained_interpolation", {})

    # catchment name
    catchment = config['catchment']
    
    emisphere = config['emisphere']
    
    # check date settings
    if "hy_xxxx" in config:
        hy_xxxx = config["hy_xxxx"]
        
        if emisphere == 'South':
            date_start = f"20{hy_xxxx[2:4]}-04-01"
            date_end = f"20{hy_xxxx[4:6]}-03-31"
        elif emisphere == 'North':
            date_start = f"20{hy_xxxx[2:4]}-09-01" # MODIFICATO!
            date_end = f"20{hy_xxxx[4:6]}-07-31"

    elif "date_start" in config and "date_end" in config:
        hy_xxxx = None  # not used in this case
        date_start = config["date_start"]
        date_end = config["date_end"]

    else:
        raise ValueError(
            "Config must specify either the hydrological season 'hy_xxxx' and the emisphere OR both 'date_start' and 'date_end'."
        )
        
        
    # --- Handle HR_directories ---
    HR_directories = config.get("HR_directories", {})
    
    
    # A global pattern remains supported for old configurations. Individual
    # sensors may override it with {"directory": ..., "pattern": ...}.
    HR_pattern = config.get("HR_pattern", "*/SCF/*_SnowFLAKES.tif")
    
    # initialize result dicts
    dirs = {}
    lists = {}
    
    for key, source in HR_directories.items():
        if isinstance(source, str):
            folder = source
            pattern = HR_pattern
        elif isinstance(source, dict):
            folder = source.get("directory")
            pattern = source.get("pattern", HR_pattern)
        elif source is None:
            continue
        else:
            raise TypeError(
                f"HR_directories.{key} must be a path, an object, or null"
            )

        if folder:
            dirs[key] = folder
            lists[key] = discover_files(folder, pattern)
            print(f"Discovered {len(lists[key])} {key} HR files")
    
    if not any(lists.values()):
        raise FileNotFoundError(
            "No HR files matched the configured HR_directories and patterns"
        )

    # Keep sensor names so duplicate same-day acquisitions can be represented
    # without losing their provenance in the input table.
    HR_list = lists
    
    # Path and pattern for the low-resolution SCF product (e.g. MODIS or S3).
    LR_dir = config["LR_directory"]
    LR_pattern = config.get("LR_pattern", "MOD10*.tif")
    LR_list = discover_files(LR_dir, LR_pattern)
    if not LR_list:
        raise FileNotFoundError(
            f"No LR files matched {os.path.join(LR_dir, LR_pattern)}"
        )
    print(f"Discovered {len(LR_list)} LR files")
    
    
    #out folder 
    outfld = config["outfld"]
    os.makedirs(outfld, exist_ok=True)

    # Path of the DEM
    dem_path = config["DEM_path"]

    # shp_path = r'/mnt/CEPH_PROJECTS/SNOWCOP/AOI/Maipo_subbasins/Maipo-sub.shp'


    # N row LR/N row HR for each pixel
    pixel_ratio = config['pixel_ratio']

    # The numerical downscaling assumes nested, exactly aligned grids. Fail
    # early with a useful message instead of producing shifted arrays.
    for sensor, paths in lists.items():
        if paths:
            validate_raster_grid(
                paths[0], dem_path, pixel_ratio=1, label=f"{sensor} HR raster"
            )
    validate_raster_grid(
        LR_list[0], dem_path, pixel_ratio=pixel_ratio, label="LR raster"
    )
    
    #output format: pickle or nc
    outformat = config['outformat']

    # path for the csv containing the training data for the GAM
    gam_training_csv = outfld + os.sep + 'training_set.csv'
    # path for the pickle containing the gam terms data
    gam_terms_pickle = outfld + os.sep + 'gam_terms.pickle'
    
    #path for the csv containing the final summary of sca, reconstructed pixels, etc
    final_csv = outfld + os.sep + catchment + '_' + hy_xxxx + '.csv'
    # intermediate pickle
    interm_ts = outfld + os.sep + catchment + '_' + hy_xxxx + '_interm.' + outformat
    # final pickle
    final_ts = outfld + os.sep + catchment + '_' + hy_xxxx + '.' + outformat
    


    if os.path.exists(final_ts):
        print(f"{final_ts} was already created")
        return
    
    # Insert here the dates you want to exclude if used as validation dates
    validation_dates = []
    # If this flag is set to True, also the LR image is excluded from the dataset 
    exclude_LR = config["exclude_LR"]
    
    
    # Flag to switch on the gapfilling part
    gapfilling_flag = config["gapfilling_flag"]

    # Flag to switch on the dowscaling and parameters used
    downscaling_flag = config["downscaling_flag"]
    delta = 10
    epsilon = 10
    nv_thres = 40 #number of max HR pixels that can be classified as no valid to get a valid scf
    rule0100 = False

    #scf theshold to consider for a HR pixel when it is converted to binary
    snow_thres = 15

    # maximum % of cloud to consider an image for the training selection
    cloud_thres_train = 20
    
    N_proc = -1

    # non-valid codes
    CODES = [200,205,210,215,255,254]

    # parameteres for the gapfilling
    gf_thres = {'scf_thres':5, 'sim_thres':5, 'occur_thres':10, 'cloud_thres':0.1}

    #parameters for the GAM
    nsamples = 10
    nclusters = 5
    # features = ['SCA','elevation', 'slope','N_S_aspect','E_W_aspect','ndsi_before','ndsi_after','CP']
    # terms = l(0)+s(1)+ s(2) + s(3)+s(4) + s(5) + s(6) + l(7)   
    features = [
        'SCA', 'elevation', 'slope', 'N_S_aspect', 'E_W_aspect',
        'CP', 'CP_sca', 'label_before', 'label_after'
    ]
    terms = l(0)+s(1)+s(2)+s(3)+s(4)+s(5)+s(6)+l(7)+l(8)
    lam_par = {'lam_min':1e-2, 'lam_max': 1e4, 'n':100}
    OW = False
    
    

     
    #%%------------------------ Upload all the inputs------------------------
    

    # subbasin_wkt = os.getenv("SUBBASIN_WKT")
    # if subbasin_wkt:
    #     subbasin = [gpd.GeoSeries.from_wkt([subbasin_wkt])[0]]
        
    subbasin = None   
            
    begin_time = dt.now()
    print(begin_time)
    print('Starting loading....')
       
         
    # load dataframes with all the informations. The first is for the period to be reconstructed,
    # the second one fo all the period considered in the historical analysis
    df, df_HR_complete, datesToTest = load_df(HR_list, LR_list, date_start, 
                                              date_end,validation_dates, 
                                              exclude_LR=exclude_LR)
    


    max_len = 800
    if len(df_HR_complete) > max_len:
        df_HR_complete = (
            df_HR_complete.sample(n=max_len, random_state=42).sort_index()
        )

    
    # df_HR_complete['HR_fileName2'] = 'M' 
    # df_HR_complete['HR_fileName3'] = 'M' 
    # df_HR_complete['HR_fileName4'] = 'M' 


    mask, glacier, water, mask_LR, info = load_mask(dem_path, pixel_ratio=pixel_ratio,
                                                    dem_suffix='DEM', 
                                                    water_suffix='Water_Mask', 
                                                    glacier_suffix='glacier_mask',
                                                    include_glacier=False)
    
    indices_HR = get_mask_indices(mask, info, subbasin, resType='HR', pixel_ratio=pixel_ratio)
    indices_LR = get_mask_indices(mask, info, subbasin, resType='LR', pixel_ratio=pixel_ratio)
    
       
    # load the 3D HR stack for the period to be reconstructed
    stack_HR, df = load_3Dstack(df, mask, indices_HR, resType='HR', codes=CODES, binary=True, 
                                snow_thres=snow_thres, compute_stats=True)
    observed_HR_mask = np.logical_and(stack_HR >= 0, stack_HR <= 100)
    reconstruction_method = np.zeros(stack_HR.shape, dtype=np.uint8)
    reconstruction_method[observed_HR_mask] = 1
    
    # load the 3D stack: A 3D stack is created for all the HR images. This is
    # necessary to perform the historical analyses
    stack_HR_complete, df_HR_complete = load_3Dstack(df_HR_complete, mask, indices_HR, resType='HR',
                                            codes=CODES, binary=True, snow_thres = snow_thres,
                                            compute_stats=True)
    
    # load the 3D LR stack for the period to be reconstructed
    stack_SCF, df = load_3Dstack(df, mask_LR, indices_LR, resType='LR', codes=CODES, 
                                 cloud_thres=95, compute_stats=True)
    observed_lr_mask = np.logical_and(stack_SCF >= 0, stack_SCF <= 100)
    observed_scf_cloud_mask = ~observed_lr_mask
    observed_hr_scf = aggregate_hr_stack_to_scf(
        stack_HR,
        pixel_ratio=pixel_ratio,
        nv_thres=nv_thres,
    )
    sca_anchor_observation_mask = observed_lr_mask | np.logical_and(
        observed_hr_scf >= 0,
        observed_hr_scf <= 100,
    )
    del observed_hr_scf

    # Build the LR historical archive once from all available HR maps. For
    # every target MODIS map, retain only analogous historical scenes and use
    # their per-pixel extrema as physically observed SCF bounds.
    historical_SCF = aggregate_hr_stack_to_scf(
        stack_HR_complete,
        pixel_ratio=pixel_ratio,
        nv_thres=nv_thres,
    )
    i0_lr, iend_lr, j0_lr, jend_lr = indices_LR
    analysis_mask_LR = np.asarray(
        mask_LR[j0_lr:jend_lr + 1, i0_lr:iend_lr + 1],
        dtype=bool,
    )
    stack_SCF, observed_bound_changes = constrain_scf_with_historical_bounds(
        stack_SCF,
        historical_SCF,
        stack_hr=stack_HR,
        pixel_ratio=pixel_ratio,
        nv_thres=nv_thres,
        mask_lr=analysis_mask_LR,
        cloud_mask=observed_scf_cloud_mask,
        target_dates=df.index,
        historical_dates=df_HR_complete.index,
        sca_thres=gf_thres['scf_thres'],
        sim_thres=gf_thres['sim_thres'],
        occur_thres=gf_thres['occur_thres'],
        cloud_thres=gf_thres['cloud_thres'],
        inplace=True,
        return_diagnostics=False,
        return_change_count=True,
    )
    print(
        "Same-date HR aggregation and historical SCF bounds adjusted "
        f"{observed_bound_changes} LR pixel/time cells before reconstruction."
    )
    del observed_scf_cloud_mask
                                 
    
    # get the dictionary with SCF variability and the occurences
    # get SCF variability
    params_scf = {'pixel_ratio':pixel_ratio, 'nv_thres' : 40, 'scf_min':False, 'scf_max':False} 
    CP_scf_dic, occur_dic, scf_range_dic = get_cp_scf(df_HR_complete, mask, info, indices_HR, delta, epsilon, 
                                                      codes=[205,210,255,254], snow_thres=snow_thres, 
                                                      params_scf = params_scf, outfld = outfld, save=False, 
                                                      N_proc=-1)


    # Aggregate each historical HR scene to one catchment-wide SCA value.
    # The resulting CP_sca maps retain the original HR spatial resolution.
    params_scf = {'pixel_ratio':(info['X_Y_raster_size'][1],info['X_Y_raster_size'][0]),
                  'nv_thres' : info['X_Y_raster_size'][0]*info['X_Y_raster_size'][1],
                  'scf_min':False,
                  'scf_max':False}
    CP_sca_dic, occur_sca_dic, sca_range_dic = get_cp_scf(df_HR_complete, mask, info, indices_HR, delta, epsilon,
                                                      codes=[205,210,255,254], snow_thres=snow_thres,
                                                      params_scf = params_scf, outfld = outfld, save=False,
                                                      N_proc=-1)

    loading_time = dt.now()
    print(loading_time - begin_time)
    
    
    #%%
    """
    ---------- BLOCK 1: Historical BLOCK before SCF interpolation ---------
    
    """
    print('Starting historical block n.1....')
    
    (stack_HR, stack_SCF, stack_SCF_min, stack_SCF_max, df,
     provenance_hist1) = \
        run_hist_block(df, df_HR_complete, stack_HR, stack_SCF, stack_HR_complete, 
                       mask, indices_HR, indices_LR, scf_range_dic, CP_scf_dic, occur_dic, 
                       pixel_ratio=pixel_ratio, nv_thres=nv_thres, 
                       downscaling_flag=downscaling_flag, gapfilling_flag=gapfilling_flag, 
                       rule0100=rule0100, gf_thres=gf_thres,flag='hist 1', 
                       codes=CODES, N_proc=N_proc,
                       observed_scf_mask=observed_lr_mask,
                       return_provenance=True)

    for source_code in (2, 5):
        reconstruction_method[
            (provenance_hist1 == source_code) & (reconstruction_method == 0)
        ] = source_code

    # Re-apply same-date HR precedence after historical reconstruction. This
    # also constrains the remaining observed LR values before they become hard
    # anchors for the basin-SCA reconstruction below.
    posthist_cloud_mask = np.logical_or(
        ~np.isfinite(stack_SCF),
        np.logical_or(stack_SCF < 0, stack_SCF > 100),
    )
    stack_SCF, posthist_bound_changes = constrain_scf_with_historical_bounds(
        stack_SCF,
        historical_SCF,
        stack_hr=stack_HR,
        pixel_ratio=pixel_ratio,
        nv_thres=nv_thres,
        mask_lr=analysis_mask_LR,
        cloud_mask=posthist_cloud_mask,
        target_dates=df.index,
        historical_dates=df_HR_complete.index,
        sca_thres=gf_thres['scf_thres'],
        sim_thres=gf_thres['sim_thres'],
        occur_thres=gf_thres['occur_thres'],
        cloud_thres=gf_thres['cloud_thres'],
        inplace=True,
        return_diagnostics=False,
        return_change_count=True,
    )
    print(
        "Same-date HR aggregation and historical SCF bounds adjusted "
        f"{posthist_bound_changes} LR pixel/time cells after reconstruction."
    )
    del posthist_cloud_mask
    
    before_interp_time = dt.now()
    print(before_interp_time - loading_time)
    
    
    #%%
    """
    -----------------------------Interpolation of SCF------------------------------
    """
    print('Starting SCF interpolation....')

    if event_config.get("enabled", False):
        event_config = event_config.copy()
        event_config.setdefault("dem_path", dem_path)
        event_snowlines, event_metadata = load_event_snowlines(event_config)
        elevation = load_GMfeatures(
            ["elevation"], dem_path, indices_HR
        )["elevation"]
        i0, iend, j0, jend = indices_HR
        valid_event_pixels = ~mask[j0:jend + 1, i0:iend + 1]
    i0_hr, iend_hr, j0_hr, jend_hr = indices_HR
    lr_cell_weights = lr_cell_weights_from_mask(
        mask[j0_hr:jend_hr + 1, i0_hr:iend_hr + 1],
        pixel_ratio,
        target_shape=stack_SCF.shape[:2],
    )
    SCF_interp, interpolation_mask, scf_interpolation_diagnostics = \
        constrain_and_reconstruct_scf(
            stack_SCF,
            historical_SCF,
            df.index,
            df_HR_complete.index,
            stack_hr=stack_HR,
            mask_lr=analysis_mask_LR,
            cell_weights=lr_cell_weights,
            anchor_observation_mask=sca_anchor_observation_mask,
            pixel_ratio=pixel_ratio,
            nv_thres=nv_thres,
            max_anchor_cloud_fraction=sca_interpolation_config.get(
                'max_anchor_cloud_fraction', gf_thres['cloud_thres']
            ),
            pixelwise_window_days=sca_interpolation_config.get(
                'pixelwise_window_days', 5
            ),
            top_k=sca_interpolation_config.get('top_k', 10),
            seasonal_penalty=1,
            spatial_penalty=sca_interpolation_config.get(
                'spatial_penalty', 0.25
            ),
        )
    valid_interpolated = (
        np.isfinite(SCF_interp)
        & (SCF_interp >= 0)
        & (SCF_interp <= 100)
        & ~analysis_mask_LR[:, :, None]
    )
    interpolation_weights = lr_cell_weights[:, :, None]
    total_interpolation_weight = interpolation_weights.sum()
    if total_interpolation_weight > 0:
        scf_interpolation_diagnostics['achieved_sca'] = np.sum(
            np.where(valid_interpolated, SCF_interp, 0.0)
            * interpolation_weights,
            axis=(0, 1),
        ) / total_interpolation_weight
    df['SCA LR interpolation target'] = \
        scf_interpolation_diagnostics['target_sca']
    df['SCA LR interpolation effective'] = \
        scf_interpolation_diagnostics['effective_sca']
    df['SCA LR interpolation achieved'] = \
        scf_interpolation_diagnostics['achieved_sca']
    df['SCF pixelwise lower-bound cells'] = np.isfinite(
        scf_interpolation_diagnostics['pixelwise_lower_bound']
    ).sum(axis=(0, 1))
    df['LR anchor coverage'] = \
        scf_interpolation_diagnostics['anchor_coverage'] * 100
    analogue_dates = np.full(len(df), np.datetime64('NaT'), dtype='datetime64[D]')
    analogue_indices = scf_interpolation_diagnostics['analogue_indices']
    has_analogue = analogue_indices >= 0
    analogue_dates[has_analogue] = np.asarray(
        df_HR_complete.index, dtype='datetime64[D]'
    )[analogue_indices[has_analogue]]
    df['SCF historical analogue date'] = analogue_dates
    print(
        "Basin-SCA reconstruction filled "
        f"{np.count_nonzero(interpolation_mask)} LR pixel/time cells from "
        f"{np.count_nonzero(has_analogue)} "
        "date-specific historical analogue assignments."
    )
    del (historical_SCF, analysis_mask_LR, observed_lr_mask, stack_SCF,
         stack_SCF_min, stack_SCF_max, lr_cell_weights,
         scf_interpolation_diagnostics, sca_anchor_observation_mask,
         valid_interpolated, interpolation_weights)
    if event_config.get("enabled", False):
        print(
            "Event-driven transition preparation: "
            f"{event_metadata['snowfall_events']} snowfall events; "
            f"{interpolation_mask.sum()} coarse pixel/time cells were eligible "
            "for temporal filling."
        )

    # The second historical reconstruction is intentionally omitted. The GAM
    # receives an SCF map reconstructed jointly from target basin SCA and a
    # historical spatial analogue.
    after_interp_time = dt.now()
    print(after_interp_time - before_interp_time)
    
    
    # # save intermediate pickle
    # if outformat=='pickle':
    #     with open(interm_ts, 'wb') as file:
    #         pickle.dump(stack_HR, file)
            
    # elif outformat =='nc':
    #     save_nc(interm_ts, stack_HR, info, df, 'SCA', 'percentage', scale=1, 
    #             dtype = 'int32', complevel = 9)
    
    
    #%%
    """
    --------------------Final reconstruction : GAM--------------------
    """
    print('Starting GAM....')
    
    stack_HR, stack_SCF, df = run_gam(gam_training_csv, gam_terms_pickle, features, terms, df, 
                df_HR_complete, SCF_interp, stack_HR, stack_HR_complete, scf_range_dic, 
                CP_scf_dic, mask, indices_HR, dem_path, nsamples = nsamples, 
                pixel_ratio = pixel_ratio, nv_thres = nv_thres, codes = CODES,
                nclusters=nclusters, lam_par=lam_par, cloud_thres_train = cloud_thres_train,
                N_proc = 5, ow=OW, CP_sca_dic=CP_sca_dic,
                sca_range_dic=sca_range_dic)
    del SCF_interp

    valid_after_gam = np.logical_and(stack_HR >= 0, stack_HR <= 100)
    reconstruction_method[
        valid_after_gam & (reconstruction_method == 0)
    ] = 4

    if event_config.get("enabled", False):
        stack_HR, event_changed_mask, event_diagnostics = \
            retime_binary_snow_accumulation(
                stack_HR,
                interpolation_mask,
                df.index,
                event_snowlines,
                elevation,
                valid_event_pixels,
                pixel_ratio,
                observed_hr_mask=observed_HR_mask,
            )
        reconstruction_method[
            event_changed_mask
        ] = EVENT_DRIVEN_SNOWLINE_ADJUSTMENT

        # The GAM statistics describe its baseline output. Recalculate them
        # after retiming so the CSV and low-resolution stack match the saved SCA.
        mask_event_lr = get_LR_mask(
            mask[j0:jend + 1, i0:iend + 1],
            pixel_ratio=pixel_ratio,
            nv_thres=nv_thres,
        )
        updated_scf = []
        valid_hr_area = np.sum(~mask[j0:jend + 1, i0:iend + 1])
        valid_lr_area = np.sum(~mask_event_lr)
        final_sca = []
        final_cloud = []
        final_valid = []
        final_sca_lr = []
        final_cloud_lr = []
        for time_index in range(stack_HR.shape[2]):
            snow_map = stack_HR[:, :, time_index]
            scf_map = scf(
                snow_map,
                pixel_ratio=pixel_ratio,
                codes=CODES,
                nv_thres=nv_thres,
            )
            updated_scf.append(scf_map)
            final_valid.append(np.sum(snow_map <= 100))
            final_cloud.append(np.sum(snow_map == 205) * 100 / valid_hr_area)
            final_sca.append(np.sum(snow_map == 100) * 100 / valid_hr_area)
            final_cloud_lr.append(np.sum(scf_map == 205) * 100 / valid_lr_area)
            lr_valid = np.logical_and.reduce(
                (~mask_event_lr, scf_map >= 0, scf_map <= 100)
            )
            final_sca_lr.append(np.sum(scf_map[lr_valid]) / valid_lr_area)
        stack_SCF = np.moveaxis(np.asarray(updated_scf), 0, -1)
        df['valid HR final'] = final_valid
        df['SCA final'] = final_sca
        df['Cloud final'] = final_cloud
        df['SCA LR final'] = final_sca_lr
        df['Cloud LR final'] = final_cloud_lr
        df['event pixels changed'] = event_changed_mask.sum(axis=(0, 1))
        print(
            "Event-driven 50 m retiming: "
            f"{event_diagnostics['retimed_transitions']} accumulation transitions; "
            f"{event_diagnostics['changed_pixel_times']} pixel/time values changed. "
            "Baseline melt transitions were preserved."
        )
    
    after_gam = dt.now()
    print(after_gam - after_interp_time)
    
    
    # save final outputs
    df.to_csv(final_csv)
    
    i0, iend, j0, jend = indices_HR
    info_new = get_new_info(mask, info, indices_HR)
    
    # apply water mask
    stack_HR[water[j0:jend+1,i0:iend+1]==1] = 210
    
    # apply glacier mask
    stack_HR[glacier[j0:jend+1,i0:iend+1]==1] = 215
    reconstruction_method[
        mask[j0:jend+1, i0:iend+1]
        | (water[j0:jend+1, i0:iend+1] == 1)
        | (glacier[j0:jend+1, i0:iend+1] == 1)
    ] = 0
    
    # save intermediate pickle
    if outformat=='pickle':
        with open(final_ts, 'wb') as file:
            pickle.dump(stack_HR, file)
            
    elif outformat =='nc':
        save_nc(
            final_ts, stack_HR, info_new, df, 'SCA', 'percentage', scale=1,
            dtype='int32', complevel=9,
            auxiliary_vars={
                'reconstruction_method': (
                    reconstruction_method,
                    {
                        'long_name': 'pixel reconstruction method',
                        'flag_values': np.array(
                            [0, 1, 2, 3, 4, 5, 6], dtype=np.uint8
                        ),
                        'flag_meanings': (
                            'not_applicable high_resolution_observation '
                            'downscaled_observed_low_resolution '
                            'interpolated_low_resolution '
                            'gam_gap_fill historical_high_resolution_gap_fill '
                            'event_driven_snowline_adjustment'
                        ),
                    },
                )
            },
        )
    
    
    
    
    
    # save figure 
    plt.rcParams.update({'font.size': 16})

    f = plt.figure(figsize=(20, 10))
    
    # ================== Upper plot: HR ==================
    ax1 = f.add_subplot(211)
    ax1.set_title('Reconstructed SCA and original HR acquisitions')
    
    # Reconstructed SCA (common line)
    ax1.plot(df.index, df['SCA final'], color='black', linewidth=4, 
             label='Reconstructed SCA')
    
    # Cloud uncertainty as error bars (yellow)
    mask_hr = df['cloud_perc_HR'] != 100  

    ax1.errorbar(
        df.index[mask_hr],
        df['sca_HR'][mask_hr],
        yerr=[np.zeros(mask_hr.sum()), df['cloud_perc_HR'][mask_hr]],
        fmt='none',
        ecolor='gold',
        elinewidth=2,
        capsize=2,
        label='Cloud cover',
        alpha=0.5
    )
    
    # HR points (e.g., Landsat / high resolution)
    ax1.plot(df.index[mask_hr], df['sca_HR'][mask_hr], 'o', 
             color='cyan', markersize=4, label='HR SCA')
    
    
    ax1.set_ylim([-5,105])
    ax1.set_ylabel('SCA [%]')
    ax1.set_xticks([])
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # ================== Lower plot: LR ==================
    ax2 = f.add_subplot(212, sharex=ax1)
    ax2.set_title('Reconstructed SCA and original LR acquisitions')
    
    # Reconstructed SCA (same as above)
    ax2.plot(df.index, df['SCA final'], color='black', linewidth=4, 
             label='Reconstructed SCA')
    
    # Cloud uncertainty (yellow again)
    mask_lr = df['cloud_perc_LR'] != 100

    ax2.errorbar(
        df.index[mask_lr],
        df['sca_LR'][mask_lr],
        yerr=[np.zeros(mask_lr.sum()), df['cloud_perc_LR'][mask_lr]],
        fmt='none',
        ecolor='gold',
        elinewidth=2,
        capsize=3,
        label='Cloud cover',
        alpha = 0.5
    )
        
    # LR points (e.g., MODIS / low resolution)
    ax2.plot(df.index[mask_lr], df['sca_LR'][mask_lr], 'o', color='tab:red', 
             markersize=4, label='LR SCA')
    
    ax2.set_ylim([-5,105])
    ax2.set_ylabel('SCA [%]')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    
    # Set the locator
    locator = mdates.MonthLocator()  # every month
    # Specify the format - %b gives us Jan, Feb...
    fmt = mdates.DateFormatter('%b')
    
    X = plt.gca().xaxis
    X.set_major_locator(locator)
    # Specify formatter
    X.set_major_formatter(fmt)
    
    f.savefig(outfld + os.sep + 'SCA_initial_final_' + hy_xxxx + '.png')
    f.savefig(outfld + os.sep + 'SCA_initial_final_' + hy_xxxx + '.svg')

    
    
    return


if __name__ == "__main__":    

    if len(sys.argv) != 2:
        print("Usage: python main_new.py path_to_config.json")
    else:
        
        from dask_gateway import Gateway
    
        gateway = Gateway("http://10.8.244.185:30080")
        
        cluster = gateway.new_cluster()      # scheduler starts, 0 workers
        cluster.scale(2)                     # ask for 2 workers
        client = cluster.get_client()        # route all dask work here
        
        print(cluster.dashboard_link)        # watch it live in a browser
        
                
        # # ... your normal dask code ...
        
        
        config_path = sys.argv[1]
        start_time = time.time()
    
        run_daily_sca(config_path)
    
        end_time = time.time()
        elapsed = end_time - start_time
        elapsed_min = int(elapsed // 60)
        elapsed_sec = int(elapsed % 60)
    
        config = load_config(config_path)
        
        print("\nThe daily HR SCA workflow run succefully.")
        print(f"Execution time: {elapsed_min} minutes and {elapsed_sec} seconds")
    
        
        client.close()                       # disconnect the local client
        cluster.shutdown()                   # stop the workers and the scheduler
