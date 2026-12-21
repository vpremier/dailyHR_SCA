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
    
    cp = np.ones(shape=(np.shape(stack_HR)[0], 
                        np.shape(stack_HR)[1])) * 255
    occurence = np.ones(shape=(nrows, ncols)) * 255
    
    
    if isinstance(pixel_ratio, int):
        # number of columns and rows of the output aggregated array
        pixel_ratio_x = pixel_ratio
        pixel_ratio_y = pixel_ratio
    elif isinstance(pixel_ratio, tuple):
        pixel_ratio_y = pixel_ratio[0]
        pixel_ratio_x = pixel_ratio[1]
        
        
    # iterate over rows
    y_j = 0
    x_i = 0
    for j in range(0, nrows):                                    
        # reset column counter
        x_i = 0             
        # iterate over columns
        for i in range(0, ncols):
            if scf_1 == 0:
                condition = np.logical_and(stack_HR_scf[j, i,:] >= scf_1, 
                               stack_HR_scf[j, i,:] <= scf_2)
            else:
                condition = np.logical_and(stack_HR_scf[j, i,:] > scf_1, 
                               stack_HR_scf[j, i,:] <= scf_2)
            
            selected = np.flatnonzero(condition)
            block = stack_HR[y_j:y_j+pixel_ratio_y, x_i:x_i+pixel_ratio_x, :]
            snow_count = np.zeros(block.shape[:2], dtype=np.int64)
            snow_free_count = np.zeros_like(snow_count)
            # Bound memory when the entire basin is one coarse cell.
            chunk_size = max(1, (32 * 1024**2) // max(
                1, block.shape[0] * block.shape[1] * (block.dtype.itemsize + 1)
            ))
            for start in range(0, selected.size, chunk_size):
                observations = block[:, :, selected[start:start + chunk_size]]
                snow_count += np.count_nonzero(observations == 100, axis=2)
                snow_free_count += np.count_nonzero(observations == 0, axis=2)
                del observations
            valid_count = snow_count + snow_free_count
            frequency = cp[y_j:y_j+pixel_ratio_y, x_i:x_i+pixel_ratio_x]
            frequency.fill(np.nan)
            np.divide(snow_count, valid_count, out=frequency, where=valid_count > 0)
            occurence[j,i] = selected.size
            
            # advance column counter by number of high resolution pixels
            # contained in one low resoution pixels
            x_i += pixel_ratio_x
        
        # advance row counter by number of high resolution pixels
        # contained in one low resoution pixels
        y_j += pixel_ratio_y
            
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
 
    
