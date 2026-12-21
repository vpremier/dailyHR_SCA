# -*- coding: utf-8 -*-
"""
Created on Mon Sep 28 16:21:04 2020

@author: WPremier
"""


import os
from osgeo import gdal
import numpy as np
from copy import deepcopy
from loading import scf2binary
from joblib import Parallel, delayed
import gc
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib

from utils import *
from loading import *



def cp_scf(stack_HR, stack_HR_scf, scf_1, scf_2, pixel_ratio = 20):
    """
    Compute the snow frequency for each HR pixel within the selected SCF range.
    Only observed snow (100) and snow-free (0) labels contribute. A pixel with
    no valid observations in the range has an undefined frequency (NaN).
    
    Parameters
    ----------
    stack_HR : np.array 
        3D stack with all the high resolution snow cover maps
    stack_HR_scf : np.array 
        3D stack with all the aggregated SCF maps
    scf_1 : int
        lower limit of the considered SCF range. Values greater than scf_1 are
        considered, except >= if scf_1 = 0
    scf_2 : int
        upper limit of the considered SCF range. Values less or equal than scf_2
        are considered
    pixel_ratio : int or tuple, optional
         If an int, it's the number of pixels to be aggregated to obtain the new 
         resolution (e.g., 20x20). If a tuple, it specifies the number of rows 
         and columns for aggregation (nrows, ncols)
        
    Returns
    -------
    scf_var : np.array
        array with the SCF variability
    occurence: np.array
        array with the number of occurences of the selected SCF range
    
    """
        
        
    ncols = np.shape(stack_HR_scf)[1]
    nrows = np.shape(stack_HR_scf)[0]
    
    if isinstance(pixel_ratio, int):
        pixel_ratio_y = pixel_ratio_x = pixel_ratio
    elif isinstance(pixel_ratio, tuple):
        pixel_ratio_y = pixel_ratio[0]
        pixel_ratio_x = pixel_ratio[1]

    ntime = stack_HR.shape[2]
    cp = np.full(stack_HR.shape[:2], 255, dtype=np.float64)
    occurence = np.full((nrows, ncols), 255, dtype=np.float64)
    max_batch_values = 2_000_000
    pixels_per_cell = pixel_ratio_y * pixel_ratio_x

    for row in range(nrows):
        y0, y1 = row * pixel_ratio_y, (row + 1) * pixel_ratio_y
        if y1 > stack_HR.shape[0]:
            raise ValueError("HR height must be divisible by pixel_ratio")
        # Batch coarse cells while bounding the temporary cell x pixel x time
        # arrays. Very large single cells use pixel batches below.
        cells_per_batch = max(
            1, min(ncols, max_batch_values // max(1, pixels_per_cell * ntime))
        )
        for col0 in range(0, ncols, cells_per_batch):
            col1 = min(col0 + cells_per_batch, ncols)
            x0, x1 = col0 * pixel_ratio_x, col1 * pixel_ratio_x
            if x1 > stack_HR.shape[1]:
                raise ValueError("HR width must be divisible by pixel_ratio")
            scf_values = stack_HR_scf[row, col0:col1, :]
            selected = (
                (scf_values >= scf_1) if scf_1 == 0
                else (scf_values > scf_1)
            ) & (scf_values <= scf_2)
            occurence[row, col0:col1] = selected.sum(axis=1)

            if pixels_per_cell * ntime <= max_batch_values:
                block = stack_HR[y0:y1, x0:x1, :].reshape(
                    pixel_ratio_y, col1 - col0, pixel_ratio_x, ntime
                ).transpose(1, 0, 2, 3).reshape(
                    col1 - col0, pixels_per_cell, ntime
                )
                snow = (block == 100) & selected[:, None, :]
                bare = (block == 0) & selected[:, None, :]
                snow_count = np.count_nonzero(snow, axis=2)
                valid_count = snow_count + np.count_nonzero(bare, axis=2)
                frequency = np.full(snow_count.shape, np.nan, dtype=np.float64)
                np.divide(snow_count, valid_count, out=frequency, where=valid_count > 0)
                cp[y0:y1, x0:x1] = frequency.reshape(
                    col1 - col0, pixel_ratio_y, pixel_ratio_x
                ).transpose(1, 0, 2).reshape(pixel_ratio_y, (col1 - col0) * pixel_ratio_x)
            else:
                # Large aggregation blocks (the basin-wide CP_sca case) are
                # processed by HR-pixel slices to cap temporary memory.
                for local_col, col in enumerate(range(col0, col1)):
                    bx0, bx1 = col * pixel_ratio_x, (col + 1) * pixel_ratio_x
                    dates = selected[local_col]
                    pixel_batch = max(1, max_batch_values // max(1, ntime))
                    for hr_row in range(y0, y1):
                        for pixel0 in range(bx0, bx1, pixel_batch):
                            pixel1 = min(pixel0 + pixel_batch, bx1)
                            observations = stack_HR[hr_row, pixel0:pixel1, :][:, dates]
                            snow_count = np.count_nonzero(observations == 100, axis=1)
                            valid_count = np.count_nonzero(
                                (observations == 100) | (observations == 0), axis=1
                            )
                            cp[hr_row, pixel0:pixel1] = np.divide(
                                snow_count, valid_count,
                                out=np.full(pixel1 - pixel0, np.nan),
                                where=valid_count > 0,
                            )

    return cp, occurence



  


def get_cp_scf(df, mask, info, indices, delta, epsilon, params_scf, snow_thres=0,
               codes=[205,210,255,254], outfld=None, save=False, N_proc=-1,
               stack_HR=None, stack_HR_scf=None):
    """
    Calculates the conditional probabilities (CP) for a series of HR dates, 
    along with the number of occurrences within specified SCF ranges.


    Parameters
    ----------
    df : pd.DataFrame 
        Dataframe containing file paths.
    mask : xr.DataArray 
        Mask for glaciers, water bodies, etc.
    info : dict
        Metadata dictionary containing info about projection/geotransform 
        (see function open_image in utils)z
    delta : int
        Interval step for defining SCF ranges (e.g., delta=20 creates ranges like 0–20, 20–40, etc.).
    epsilon : int
        Tolerance value added to SCF range boundaries for flexibility (e.g., for delta=20, epsilon=10 
        adjusts 0–20 to -10–30 but clipped within 0–100).
    params_scf : dict
        Dictionary with parameters for SCF computation, must include:
    snow_thres : float, optional (default=0)
        Threshold to distinguish between snow-covered and non-snow-covered pixels.
    codes : list of int, optional (default=[205, 210, 255, 254])
        Invalid values to be excluded
    outfld : str, optional
        Directory path to save the output GeoTIFF files if `save` is True.
    save : bool, optional (default=False)
        If True, saves the SCF variability (CP) and occurrence maps as GeoTIFF files.
    N_proc : int, optional (default=-1)
        Number of parallel processes for computation.
    stack_HR : np.ndarray, optional
        Preloaded HR stack with dimensions ``(row, column, time)``. Supplying
        it avoids reading the historical rasters again.
    stack_HR_scf : np.ndarray, optional
        Pre-aggregated stack matching ``params_scf``. Requires ``stack_HR``.
    shape : list or geometry-like object, optional
        Geometry used to limit the area of computation. If provided, only pixels inside the shape are considered.

    Returns
    -------
    dic_CP_scf : dict
        Dictionary with keys as SCF range strings (e.g., '0_20') and values as 2D arrays representing 
        the conditional probability (CP) maps for the corresponding SCF ranges.

    dic_occur : dict
        Dictionary with keys as SCF range strings and values as 2D arrays representing the number 
        of occurrences of SCF values within the specified ranges.

    scf_range_dic : dict
        Dictionary mapping SCF range keys to their actual (lower_limit, upper_limit) pairs.

    """
    
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    info_new = get_new_info(mask, info, indices)
    
    if stack_HR_scf is not None and stack_HR is None:
        raise ValueError("stack_HR_scf requires stack_HR")

    if stack_HR is None:
        # Load and aggregate each date in parallel when no cached stack exists.
        with tqdm_joblib(tqdm(desc="Processing dates", total=len(df))):
            results = Parallel(n_jobs=N_proc)(
                delayed(load_date)(
                    df, i, mask, indices, codes=codes, resType='HR', binary=True,
                    snow_thres=snow_thres, aggregate=True,
                    params_scf=params_scf
                ) for i in range(len(df))
            )

        stack_HR, stack_HR_scf = zip(*results)
        stack_HR = np.moveaxis(np.stack(stack_HR, axis=0), 0, -1)
        stack_HR_scf = np.moveaxis(np.stack(stack_HR_scf, axis=0), 0, -1)
    else:
        stack_HR = np.asarray(stack_HR)
        if stack_HR.ndim != 3 or stack_HR.shape[2] != len(df):
            raise ValueError(
                "stack_HR must have dimensions (row, column, time) and "
                "match the dataframe length"
            )
        if stack_HR_scf is None:
            with tqdm_joblib(tqdm(desc="Aggregating dates", total=len(df))):
                aggregated = Parallel(n_jobs=N_proc)(
                    delayed(scf)(
                        stack_HR[:, :, i],
                        pixel_ratio=params_scf['pixel_ratio'],
                        codes=codes,
                        nv_thres=params_scf['nv_thres'],
                        scf_min=params_scf['scf_min'],
                        scf_max=params_scf['scf_max'],
                    ) for i in range(len(df))
                )
            stack_HR_scf = np.moveaxis(np.stack(aggregated, axis=0), 0, -1)
        else:
            stack_HR_scf = np.asarray(stack_HR_scf)
            if stack_HR_scf.ndim != 3 or stack_HR_scf.shape[2] != len(df):
                raise ValueError(
                    "stack_HR_scf must have dimensions (row, column, time) "
                    "and match the dataframe length"
                )
        
  
    # get a dictionary with the SCF ranges for which you want to compute
    # the conditional probability
    
    # Generate SCF range intervals
    SCF_1 = np.arange(0, 100, delta)
    SCF_2 = np.clip(SCF_1 + delta, 0, 100)
    
    # Adjust for epsilon tolerance
    SCF_1_eps = np.clip(SCF_1 - epsilon, 0, 100).astype(int)
    SCF_2_eps = np.clip(SCF_2 + epsilon, 0, 100).astype(int)
 
    # Dictionary to store SCF range mappings
    scf_range_dic = {f"{scf1_eps}_{scf2_eps}": (scf1, scf2) 
                     for scf1, scf2, scf1_eps, scf2_eps in zip(SCF_1, SCF_2, SCF_1_eps, SCF_2_eps)}



    dic_CP_scf, dic_occur = {}, {}
    # for all the SCF values contained in the lists, compute SCF variability
    for SCF1, SCF2 in zip(SCF_1_eps,SCF_2_eps):
        CP_scf, occurence = cp_scf(stack_HR, stack_HR_scf, SCF1, SCF2, 
                                              pixel_ratio = params_scf['pixel_ratio'])
        
        dic_CP_scf[f"{SCF1}_{SCF2}"] = CP_scf
        dic_occur[f"{SCF1}_{SCF2}"] = occurence
        
        if save and isinstance(params_scf['pixel_ratio'], int):
            # save SCF variability
            fileName_scfvar = outfld + os.sep + f"CP_scf_{SCF1}_{SCF2}.tif"
            
            out = gdal.GetDriverByName('GTiff').Create(fileName_scfvar,
                                      iend-i0+1, jend-j0+1, 1,gdal.GDT_Float32)    
        
        
            outband = out.GetRasterBand(1)     
            
            # Set the geographic information
            out.SetGeoTransform(info_new['geotransform'])
            out.SetProjection(info_new['projection'])
            
            # Write the band to the image
            outband.WriteArray(CP_scf)
            outband.FlushCache()
            out = None
            outband = None
           
            #save number of occurences
            fileName_occ = outfld + os.sep + f"occur_scf_{SCF1}_{SCF2}.tif"
            
            out = gdal.GetDriverByName('GTiff').Create(fileName_occ,
                                      int((iend-i0+1)/params_scf['pixel_ratio']),
                                      int((jend-j0+1)/params_scf['pixel_ratio']),
                                      1, gdal.GDT_Float32)    
        
        
            outband = out.GetRasterBand(1)
        
            res = int(info_new['geotransform'][1]*params_scf['pixel_ratio'])
            geoTransform_new = (info_new['geotransform'][0], res, 0, 
                                info_new['geotransform'][3], 0, -res)

            # Set the geographic information
            out.SetGeoTransform(geoTransform_new)
            out.SetProjection(info_new['projection'])
            
            # Write the band to the image
            outband.WriteArray(occurence)
            outband.FlushCache()
            out = None
            outband = None
    
    del stack_HR
    del stack_HR_scf
    gc.collect()
    
    return dic_CP_scf, dic_occur, scf_range_dic
 
    
