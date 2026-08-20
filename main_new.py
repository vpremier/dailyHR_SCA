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
from sca_probability_comparison import (
    compare_hr_to_sca_probabilities,
    compare_scf_to_sca_probabilities,
)


def run_daily_sca(config_path):
    
    #%%------------------------ Setup: load the config------------------------
    
    
    config = load_config(config_path)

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
    
    
    # pattern can be fixed or configurable
    HR_pattern = config["HR_pattern"]
    
    # initialize result dicts
    dirs = {}
    lists = {}
    
    for key, folder in HR_directories.items():
        if folder:
            dirs[key] = folder
            lists[key] = glob.glob(folder + os.sep + HR_pattern)
    
    # combined list across all sensors
    HR_list = list(lists.values())
    
    # Path to the main directory with the MODIS data (scf maps)
    # and corresponding file list
    LR_dir = config["LR_directory"]
    LR_list = glob.glob(LR_dir + os.sep  + 'MOD10*.tif')
    
    
    #out folder 
    outfld = config["outfld"]

    # Path of the DEM
    dem_path = config["DEM_path"]

    # shp_path = r'/mnt/CEPH_PROJECTS/SNOWCOP/AOI/Maipo_subbasins/Maipo-sub.shp'


    # N row LR/N row HR for each pixel
    pixel_ratio = config['pixel_ratio']
    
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
    features = ['SCA','elevation', 'slope','N_S_aspect','E_W_aspect','CP']
    terms = l(0)+s(1)+ s(2) + s(3)+s(4) + s(5)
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
        df_HR_complete = df_HR_complete.sample(n=max_len, random_state=42)

    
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
    
    # load the 3D stack: A 3D stack is created for all the HR images. This is
    # necessary to perform the historical analyses
    stack_HR_complete, df_HR_complete = load_3Dstack(df_HR_complete, mask, indices_HR, resType='HR',
                                            codes=CODES, binary=True, snow_thres = snow_thres,
                                            compute_stats=True)
    
    # load the 3D LR stack for the period to be reconstructed
    stack_SCF, df = load_3Dstack(df, mask_LR, indices_LR, resType='LR', codes=CODES, 
                                 cloud_thres=95, compute_stats=True)
                                 
    
    # get the dictionary with SCF variability and the occurences
    # get SCF variability
    params_scf = {'pixel_ratio':pixel_ratio, 'nv_thres' : 40, 'scf_min':False, 'scf_max':False} 
    CP_scf_dic, occur_dic, scf_range_dic = get_cp_scf(df_HR_complete, mask, info, indices_HR, delta, epsilon, 
                                                      codes=[205,210,255,254], snow_thres=snow_thres, 
                                                      params_scf = params_scf, outfld = outfld, save=False, 
                                                      N_proc=-1)
    
    params_scf = {'pixel_ratio':(info['X_Y_raster_size'][1],info['X_Y_raster_size'][0]),
                  'nv_thres' : info['X_Y_raster_size'][0]*info['X_Y_raster_size'][1],
                  'scf_min':False,
                  'scf_max':False}
    CP_sca_dic, occur_sca_dic, sca_range_dic = get_cp_scf(df_HR_complete, mask, info, indices_HR, delta, epsilon,
                                                      codes=[205,210,255,254], snow_thres=snow_thres,
                                                      params_scf = params_scf, outfld = outfld, save=False,
                                                      N_proc=-1)


    stack_SCF = compare_scf_to_sca_probabilities(stack_SCF,
                                                 CP_sca_dic,
                                                 sca_range_dic,
                                                 cloud_code=205,
                                                 )


    loading_time = dt.now()
    print(loading_time - begin_time)
    
    
    #%%
    """
    ---------- BLOCK 1: Historical BLOCK before SCF interpolation ---------
    
    """
    print('Starting historical block n.1....')
    
    stack_HR, stack_SCF, stack_SCF_min, stack_SCF_max, df = \
        run_hist_block(df, df_HR_complete, stack_HR, stack_SCF, stack_HR_complete, 
                       mask, indices_HR, indices_LR, scf_range_dic, CP_scf_dic, occur_dic, 
                       pixel_ratio=pixel_ratio, nv_thres=nv_thres, 
                       downscaling_flag=downscaling_flag, gapfilling_flag=gapfilling_flag, 
                       rule0100=rule0100, gf_thres=gf_thres,flag='hist 1', 
                       codes=CODES, N_proc=N_proc)
    
    before_interp_time = dt.now()
    print(before_interp_time - loading_time)
    
    
    #%%
    """
    -----------------------------Interpolation of SCF------------------------------
    """
    print('Starting SCF interpolation....')
    
    SCF_interp, SCF_min_interp, SCF_max_interp = interpolate_scf(stack_SCF, 
                                                stack_SCF_min, stack_SCF_max, df)
    
    
    SCF_interp = compare_scf_to_sca_probabilities(SCF_interp,
                                                 CP_sca_dic,
                                                 sca_range_dic,
                                                 cloud_code=205,
                                                 )

    #%%
    """
    ----------Repeat the historical block  after the interpolation of SCF----------
    """
    
    print('Starting historical block n.2....')
    
    
    stack_HR, stack_SCF, stack_SCF_min, stack_SCF_max, df = \
        run_hist_block(df, df_HR_complete, stack_HR, SCF_interp, stack_HR_complete, 
                       mask, indices_HR, indices_LR, scf_range_dic, CP_scf_dic, occur_dic, 
                       pixel_ratio=pixel_ratio, nv_thres=nv_thres, 
                       downscaling_flag=downscaling_flag, gapfilling_flag=gapfilling_flag,
                       rule0100=rule0100, gf_thres=gf_thres,flag='hist 2', 
                       codes=CODES, N_proc=N_proc)
    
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
                df_HR_complete, stack_SCF, stack_HR, stack_HR_complete, scf_range_dic, 
                CP_scf_dic, mask, indices_HR, dem_path, nsamples = nsamples, 
                pixel_ratio = pixel_ratio, nv_thres = nv_thres, codes = CODES,
                nclusters=nclusters, lam_par=lam_par, cloud_thres_train = cloud_thres_train,
                N_proc = 5, ow=OW)
    

    i0, iend, j0, jend = indices_HR
    valid_hr_mask = ~np.asarray(mask[j0:jend+1, i0:iend+1], dtype=bool)
    # stack_HR = compare_hr_to_sca_probabilities(
    #     stack_HR,
    #     CP_sca_dic,
    #     sca_range_dic,
    #     valid_mask=valid_hr_mask,
    # )

    # Keep the final summary consistent with the corrected HR output.
    valid_hr_pixels = np.sum(valid_hr_mask)
    df['SCA final'] = [
        np.sum(stack_HR[:, :, index] == 100) * 100 / valid_hr_pixels
        for index in range(stack_HR.shape[2])
    ]
    df['Cloud final'] = [
        np.sum(stack_HR[:, :, index] == 205) * 100 / valid_hr_pixels
        for index in range(stack_HR.shape[2])
    ]

    after_gam = dt.now()
    print(after_gam - after_interp_time)
    
    
    # save final outputs
    df.to_csv(final_csv)
    
    info_new = get_new_info(mask, info, indices_HR)
    
    # apply water mask
    stack_HR[water[j0:jend+1,i0:iend+1]==1] = 210
    
    # apply glacier mask
    # stack_HR[glacier[j0:jend+1,i0:iend+1]==1] = 215
    
    # save intermediate pickle
    if outformat=='pickle':
        with open(final_ts, 'wb') as file:
            pickle.dump(stack_HR, file)
            
    elif outformat =='nc':
        save_nc(final_ts, stack_HR, info_new, df, 'SCA', 'percentage', scale=1, 
                dtype = 'int32', complevel = 9)
    
    
    
    
    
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
        print("Usage: python main.py path_to_config.json")
    else:
        # config_path = sys.argv[1]
        config_path = r'/home/vpremier/Documents/git/dailyHR_SCA/config_careser.json'
        start_time = time.time()
    
        run_daily_sca(config_path)
    
        end_time = time.time()
        elapsed = end_time - start_time
        elapsed_min = int(elapsed // 60)
        elapsed_sec = int(elapsed % 60)
    
        config = load_config(config_path)
        
        print("\nThe daily HR SCA workflow run succefully.")
        print(f"Execution time: {elapsed_min} minutes and {elapsed_sec} seconds")
    







