# -*- coding: utf-8 -*-
"""
Created on Wed May  6 12:53:45 2020

@author: WPremier
"""
import glob
import pandas as pd
import os
import re
from datetime import datetime as dt
import numpy as np
import xarray as xr
from joblib import Parallel, delayed
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib
import gc
from collections.abc import Mapping
from memory_runtime import iter_parallel_results


from utils import *


def discover_files(directory, pattern):
    """Return sorted files matching ``pattern`` below ``directory``.

    ``pattern`` is interpreted relative to ``directory`` and may contain
    recursive ``**`` components.  Keeping discovery separate from the
    processing code makes it possible to use a different layout for each
    sensor.
    """
    if not directory:
        return []
    return sorted(
        glob.glob(os.path.join(os.fspath(directory), pattern), recursive=True)
    )


def validate_raster_grid(path, reference_path, pixel_ratio=1, label="raster"):
    """Validate that a raster is aligned with a reference HR grid."""
    if not isinstance(pixel_ratio, int) or pixel_ratio < 1:
        raise ValueError("pixel_ratio must be a positive integer")

    reference_result = open_image(reference_path)
    if reference_result is None:
        raise FileNotFoundError(f"Could not open reference raster: {reference_path}")
    raster_result = open_image(path)
    if raster_result is None:
        reference_result = None
        reference = None
        raise FileNotFoundError(f"Could not open {label}: {path}")
    reference, reference_info = reference_result
    raster, raster_info = raster_result

    expected_size = (
        reference.RasterXSize // pixel_ratio,
        reference.RasterYSize // pixel_ratio,
    )
    actual_size = (raster.RasterXSize, raster.RasterYSize)
    reference_gt = reference_info["geotransform"]
    raster_gt = raster_info["geotransform"]
    expected_gt = (
        reference_gt[0],
        reference_gt[1] * pixel_ratio,
        reference_gt[2],
        reference_gt[3],
        reference_gt[4],
        reference_gt[5] * pixel_ratio,
    )

    size_divisible = (
        reference.RasterXSize % pixel_ratio == 0
        and reference.RasterYSize % pixel_ratio == 0
    )
    transform_matches = np.allclose(
        raster_gt, expected_gt, rtol=0, atol=1e-6
    )
    projection_matches = (
        raster_info["projection"] == reference_info["projection"]
    )
    reference = None
    raster = None

    if not (
        size_divisible
        and actual_size == expected_size
        and transform_matches
        and projection_matches
    ):
        raise ValueError(
            f"{label} is not aligned to the configured HR grid. "
            f"Expected size {expected_size} and geotransform {expected_gt}, "
            f"got size {actual_size} and geotransform {raster_gt}: {path}"
        )


def dem_lr_read_windows(lr_paths, dem_path, pixel_ratio):
    """Return each LR raster's inclusive pixel window covering the DEM."""
    if not isinstance(pixel_ratio, int) or pixel_ratio < 1:
        raise ValueError("pixel_ratio must be a positive integer")

    dem_result = open_image(dem_path)
    if dem_result is None:
        raise FileNotFoundError(f"Could not open DEM: {dem_path}")
    _, dem_info = dem_result
    dem_width, dem_height = dem_info["X_Y_raster_size"]
    _, dem_dx, dem_rx, _, dem_ry, dem_dy = dem_info["geotransform"]
    if dem_width % pixel_ratio or dem_height % pixel_ratio:
        raise ValueError("DEM dimensions must be divisible by pixel_ratio.")
    if dem_rx or dem_ry or dem_dx <= 0 or dem_dy >= 0 or not dem_info["projection"]:
        raise ValueError("The DEM must be north-up and have a CRS.")

    left, bottom, right, top = dem_info["extent"]
    width, height = dem_width // pixel_ratio, dem_height // pixel_ratio
    windows = {}
    for path in lr_paths:
        result = open_image(path)
        if result is None:
            raise FileNotFoundError(f"Could not open LR raster: {path}")
        _, info = result
        lr_x, lr_dx, lr_rx, lr_y, lr_ry, lr_dy = info["geotransform"]
        if (
            info["projection"] != dem_info["projection"]
            or lr_rx or lr_ry or lr_dx <= 0 or lr_dy >= 0
            or not np.allclose(
                (lr_dx, lr_dy), (dem_dx * pixel_ratio, dem_dy * pixel_ratio),
                rtol=0, atol=1e-6,
            )
        ):
            raise ValueError(
                "The LR raster must be north-up, share the DEM CRS, and have "
                f"pixel sizes equal to the DEM pixel sizes times pixel_ratio: {path}"
            )

        col = (left - lr_x) / lr_dx
        row = (top - lr_y) / lr_dy
        col0, row0 = round(col), round(row)
        col_end, row_end = col0 + width, row0 + height
        if not np.allclose(
            (col, row, (right - lr_x) / lr_dx, (bottom - lr_y) / lr_dy),
            (col0, row0, col_end, row_end), rtol=0, atol=1e-6,
        ):
            raise ValueError(f"DEM bounds must align with LR pixel edges: {path}")
        lr_width, lr_height = info["X_Y_raster_size"]
        if col0 < 0 or row0 < 0 or col_end > lr_width or row_end > lr_height:
            raise ValueError(f"The DEM extent must fit inside the LR raster: {path}")

        windows[path] = (col0, col_end - 1, row0, row_end - 1)

    return windows


def lr_grid_hr_window(lr_paths, dem_path, pixel_ratio):
    """Return the inclusive DEM window covered by the native LR grid."""
    if not isinstance(pixel_ratio, int) or pixel_ratio < 1:
        raise ValueError("pixel_ratio must be a positive integer")

    _, dem_info = open_image(dem_path)
    _, lr_info = open_image(lr_paths[0])
    hr_x, hr_dx, hr_rx, hr_y, hr_ry, hr_dy = dem_info["geotransform"]
    lr_x, lr_dx, lr_rx, lr_y, lr_ry, lr_dy = lr_info["geotransform"]
    if (
        not dem_info["projection"]
        or lr_info["projection"] != dem_info["projection"]
        or any((hr_rx, hr_ry, lr_rx, lr_ry))
        or hr_dx <= 0
        or hr_dy >= 0
        or not np.allclose(
            (lr_dx, lr_dy), (hr_dx * pixel_ratio, hr_dy * pixel_ratio),
            rtol=0, atol=1e-6,
        )
    ):
        raise ValueError(
            "The native LR grid requires north-up rasters with the same CRS "
            "and LR pixel sizes equal to the DEM pixel sizes times pixel_ratio."
        )

    x_offset, y_offset = (lr_x - hr_x) / hr_dx, (lr_y - hr_y) / hr_dy
    i0, j0 = round(x_offset), round(y_offset)
    if not np.allclose((x_offset, y_offset), (i0, j0), rtol=0, atol=1e-6):
        raise ValueError("The native LR grid origin must fall on a DEM pixel edge.")

    lr_width, lr_height = lr_info["X_Y_raster_size"]
    hr_width, hr_height = dem_info["X_Y_raster_size"]
    iend = i0 + lr_width * pixel_ratio - 1
    jend = j0 + lr_height * pixel_ratio - 1
    if i0 < 0 or j0 < 0 or iend >= hr_width or jend >= hr_height:
        raise ValueError("The native LR footprint must fit inside the DEM extent.")

    for path in lr_paths[1:]:
        _, info = open_image(path)
        if info != lr_info:
            raise ValueError(f"LR raster uses a different grid than {lr_paths[0]}: {path}")

    return (i0, iend, j0, jend), lr_info


def _path_frame(paths, column_prefix):
    """Create one path column per same-day acquisition."""
    records = []
    for path in sorted(paths):
        records.append(
            {
                "date": pd.Timestamp(dateFromFileName(path)),
                "path": path,
            }
        )

    if not records:
        return pd.DataFrame()

    paths_df = pd.DataFrame.from_records(records)
    paths_df["acquisition"] = paths_df.groupby("date").cumcount() + 1
    paths_df = paths_df.pivot(
        index="date", columns="acquisition", values="path"
    ).sort_index()
    paths_df.columns = [
        f"{column_prefix}{number}" for number in paths_df.columns
    ]
    return paths_df


def load_df(HR_list, LR_list, date_start, date_end,
            validation_dates, exclude_LR=False):
    """
    Create a daily table for any number of HR sensors and one LR product.

    ``HR_list`` may be either the legacy list of per-sensor path lists or a
    mapping from sensor name to path list.  Multiple acquisitions from the same
    sensor and day are retained in separate columns.
    """

    if isinstance(HR_list, Mapping):
        hr_sources = HR_list.items()
    else:
        hr_sources = ((str(i + 1), paths) for i, paths in enumerate(HR_list))

    hr_frames = []
    for sensor, paths in hr_sources:
        if paths:
            safe_sensor = re.sub(r"[^A-Za-z0-9]+", "_", str(sensor)).strip("_")
            prefix = f"HR_fileName_{safe_sensor}_"
            hr_frames.append(_path_frame(paths, prefix))

    df_HR_complete = pd.concat(hr_frames, axis=1) if hr_frames else pd.DataFrame()
    df_HR_complete.fillna('M', inplace=True)
    df_HR_complete = df_HR_complete.sort_index()

    df_LR = _path_frame(LR_list, "LR_fileName")

    df = pd.concat([df_HR_complete, df_LR], axis=1, sort=False)
    df = df.reindex(pd.date_range(start=date_start, end=date_end,
                                  freq='D')).fillna('M')

    
    # Exclude validation dates
    for date in validation_dates:
        if exclude_LR:
            df.loc[date] = 'M'
        else:
            df.at[date, df.filter(like="HR_fileName").columns.tolist()] = 'M'
            df_HR_complete.at[date, df_HR_complete.filter(like="HR_fileName").columns.tolist()] = 'M'

    # Convert validation dates to datetime
    dates_val = [dt.strptime(d, "%Y-%m-%d") for d in validation_dates]
    datesToTest = df_HR_complete.reindex(dates_val).fillna('M')

    return df, df_HR_complete, datesToTest




def load_date(df, i, mask, indices, codes=[205, 210, 255, 254], resType='HR', 
              binary=False, snow_thres=None, aggregate=False, params_scf = None, 
              cloud_thres=None, compute_stats=False, read_windows=None):
    """
    Load a snow cover map from file paths stored in a DataFrame. If more
    images are available for the same date, they are combined. 

    Parameters:
    ----------
    df : pd.DataFrame 
        Dataframe containing metadata and file paths.
    i : int
        Index for the date to be processed.
    mask : xr.DataArray 
        Mask for glaciers, water bodies, etc.
    codes : list, optional
        List of non-valid value codes (default: [205, 210, 255, 254]).
    resType : {'HR', 'LR'}, optional
        Whether to load high-resolution ('HR') or low-resolution ('LR') images (default: 'HR').
    binary : bool, optional
        Whether to binarize HR images (default: False).
    snow_thres : int, optional
        Snow threshold, required if `binary=True`.
    aggregate : bool, optional
        Compute snow cover fraction if True (default: False).
    params_scf : dict, optional
        Parameters required for aggregating to SCF, required if `scf=True`. Default is None.
    cloud_thres : float, optional
        Cloud coverage threshold to invalidate an image.
    compute_stats : bool, optional
        Compute additional statistics if True (default: False).
    read_windows : dict, optional
        Source raster windows by path. The mask is still subset using indices.

    Returns:
    -------
    xr.DataArray 
        The snow cover map.
    dict (optional)
        Computed statistics if compute_stats=True.
    """

    # Get valid pixel indices
    i0, iend, j0, jend = indices
    nrows, ncols = iend - i0 + 1, jend - j0 + 1
    
    
    if binary and snow_thres is None:
        raise ValueError("If binary=True, you must define a snow_thres threshold.")
    if aggregate and params_scf is None:
        raise ValueError("If aggregate=True, you must define a dictionary with the required parameters.")

    date = df.index[i]
    print(f'\nProcessing date: {date}')

    # Select file paths based on resolution type
    file_key = "HR_fileName" if resType == 'HR' else "LR_fileName"
    paths = df.loc[date, df.filter(like=file_key).columns.tolist()]
    valid_paths = paths[paths != 'M'].tolist()

    # Load valid images or create an empty dataset
    if paths.ne('M').any():
        print("At least one image is available.")
        binary = (resType == 'HR')  # Binary processing only for HR
        snowMap = compare_snowMaps(valid_paths, indices, binary=binary, 
                                   snow_thres=snow_thres, read_windows=read_windows)
    else:
        print("No valid images available. Returning an empty dataset.")
        # snowMap = mask.isel(band=0).drop_vars("band", errors="ignore").copy(deep=True) * 1  
        # Overwrite all variables with a fixed value
        # for var in snowMap.data_vars:
        #     snowMap[var] = xr.full_like(snowMap[var], 205)
        snowMap = np.zeros((ncols, nrows), dtype=np.int16)
        snowMap[:] = 205

    # Apply the mask
    snowMap = mask_nv(snowMap, mask[j0:jend+1,i0:iend+1], codes=codes)

    # Compute snow cover fraction if required
    scfMap = None
    if aggregate:
        scfMap = scf(snowMap, pixel_ratio=params_scf['pixel_ratio'], nv_thres=params_scf['nv_thres'], 
                     scf_min=params_scf['scf_min'], scf_max=params_scf['scf_max'])

    # Compute statistics if required
    stats = None
    if compute_stats:
        total_pixel = np.shape(snowMap)[0]*np.shape(snowMap)[1]
        novalid_pixel = np.sum(mask[j0:jend+1,i0:iend+1])
        cloud_pixel = np.sum(snowMap == 205)
        snow_pixel = np.sum(snowMap[snowMap <= 100])

        # Ensure valid_pixels is never negative
        valid_pixels = total_pixel - novalid_pixel

        cloud_perc = (cloud_pixel *100/ valid_pixels)
        sca = (snow_pixel / valid_pixels)

        stats = {
            f"cloud_perc_{resType}": cloud_perc,
            f"sca_{resType}": sca,
            f"valid {resType}": valid_pixels
        }

        print(f"Computed stats: {stats}")

        # If cloud percentage exceeds threshold, invalidate the dataset
        if cloud_thres is not None and cloud_perc > cloud_thres:
            snowMap = np.zeros((ncols, nrows), dtype=np.int16)
            snowMap[:] = 205
            # for var in snowMap.data_vars:
            #     snowMap[var] = xr.full_like(snowMap[var], 205)
            snowMap = mask_nv(snowMap, mask[j0:jend+1,i0:iend+1], codes=codes)

    # Return results
    if compute_stats and aggregate:
        return snowMap, scfMap, stats
    elif compute_stats:
        return snowMap, stats
    elif aggregate:
        return snowMap, scfMap
    return snowMap



       

def load_3Dstack(df, mask, indices, codes=[205, 210, 255, 254], resType='HR', 
                 binary=False, snow_thres=None, aggregate=False, params_scf=None,
                 cloud_thres=None, compute_stats=False, N_proc=-1, read_windows=None):
    """
    Loads a 3D stack of snow cover maps from raster file paths stored in a pandas DataFrame.

    Parameters:
    ----------
    df : pd.DataFrame
        DataFrame containing file paths and metadata.
    mask : xr.DataArray
        Mask for glaciers, water bodies, etc.
    resType : {'HR', 'LR'}, optional
        Whether to load high-resolution ('HR') or low-resolution ('LR') images (default: 'HR').
    binary : bool, optional
        Whether to binarize HR images (default: False).
    snow_thres : int, optional
        Snow threshold, required if `binary=True`.
    scf : bool, optional
        Compute snow cover fraction if True (default: False).
    params_scf : dict, optional
        Parameters required for aggregating to SCF, required if `scf=True`. Default is None.
    cloud_thres : float, optional
        Cloud coverage threshold to invalidate an image.
    compute_stats : bool, optional
        Compute additional statistics if True (default: False).
    N_proc : int, optional
        Number of parallel processes to use (default: -1, meaning all available CPUs).
    read_windows : dict, optional
        Source raster windows by path when their offsets differ from the mask.

    Returns:
    -------
    xr.Dataset
        Dataset containing stacked snow maps with time as a dimension.
    pd.DataFrame
        Updated dataframe with computed statistics (Cloud %, SCA, valid HR pixels).
    """

    snowMaps = None
    stats_list = [None] * len(df)
    with tqdm_joblib(tqdm(desc="Processing dates", total=len(df))):
        results = iter_parallel_results((
            delayed(load_date)(
                df, i, mask, indices, codes=codes, resType=resType, 
                binary=binary, snow_thres=snow_thres, aggregate=aggregate, 
                params_scf=params_scf, cloud_thres=cloud_thres, compute_stats=compute_stats,
                read_windows=read_windows,
            ) for i in range(len(df))
        ), N_proc)
        for i, result in results:
            if compute_stats:
                snow_map, stats_list[i] = result
            else:
                snow_map = result
            if snowMaps is None:
                # Keep each date contiguous, as in the original stacked array.
                snowMaps = np.moveaxis(np.empty(
                    (len(df), *snow_map.shape), dtype=snow_map.dtype
                ), 0, -1)
            snowMaps[:, :, i] = snow_map
    if snowMaps is None:
        raise ValueError("Cannot load an empty date table")
    if compute_stats:
        stats_df = pd.DataFrame(stats_list, index=df.index)  # Convert stats to DataFrame
        df = df.join(stats_df)  # Merge stats with original df

    return snowMaps, df




def load_ND_stack(df, stack, indices, index_flag, folder_list=None, N_proc = -1, 
                  cloud_thres = 2, cloud_flt = False):
    
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    
    df_rpj = get_new_path(df, folder_list=folder_list)

    # corresponding bands for Sentinel-2 and Landsat-8
    nir = {'S2' : 'B8A', 'L9' : 'B5', 'L8' : 'B5', 'L7':'B4', 'L5':'B4'}
    red = {'S2' : 'B04', 'L9' : 'B4', 'L8' : 'B4', 'L7':'B3', 'L5':'B3'}
    vis = {'S2' : 'B03', 'L9' : 'B3', 'L8' : 'B3', 'L7':'B2', 'L5':'B2'}
    swir = {'S2' : 'B11', 'L9' : 'B6', 'L8' : 'B6', 'L7':'B5', 'L5':'B7'}
    
    if index_flag == 'NDVI':
        band_1 = nir
        band_2 = red
    elif index_flag == 'NDSI':
        band_1 = vis
        band_2 = swir
   
    
    def load_date(i):
        
        date = df_rpj.index[i]
        print ('\nElaborating date: ' + str(date))
        
        paths = df.loc[date, df.filter(like='HR_fileName').columns.tolist()]
        valid_paths = paths[paths != 'M'].to_dict()
        
        # Extract info from Sentinel 2 and Landsat 8
        if cloud_flt:
            condition = paths.ne('M').any() and df_rpj['cloud_perc_HR'][date]<=cloud_thres
        else:
            condition = paths.ne('M').any()
        
        if condition:
        # Extract info from Sentinel 2 and Landsat 8    
            
            maps = []
            
            for key in valid_paths:
                
                fileName_repr = df_rpj[key][date]
                fileName_cla = df[key][date]
                
                sensor = os.path.basename(fileName_cla).split('_')[0]
                if sensor.startswith('S2'):
                    id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:7])              
                    img_path_1 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_1['S2'] + '*.tif')[0]
                    img_path_2 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_2['S2'] + '*.tif')[0]
                    
                elif sensor.startswith('LC09'):
                    id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:4])
                    img_path_1 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_1['L9'] + '*.tif')[0]
                    img_path_2 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_2['L9'] + '*.tif')[0]
                        
                elif sensor.startswith('LC08'):
                    # id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:6])
                    id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:4])
                    img_path_1 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_1['L8'] + '*.tif')[0]
                    img_path_2 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_2['L8'] + '*.tif')[0]
                
                elif sensor.startswith('LE07'):
                    id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:4])
                    img_path_1 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_1['L7'] + '*.tif')[0]
                    img_path_2 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_2['L7'] + '*.tif')[0]
                 
                    
                elif sensor.startswith('LT05'):
                    id_file = ('_').join(os.path.basename(fileName_cla).split('_')[:6])
                    img_path_1 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_1['L5'] + '*.tif')[0]
                    img_path_2 = glob.glob(fileName_repr + os.sep + id_file + '*/*' + band_2['L5'] + '*.tif')[0]
                 
                print('Loading information from ' + id_file)
  
                nd = normalized_difference(img_path_1, img_path_2, indices)
                
                #mask cloudy pixels
                classified = compare_snowMaps([fileName_cla], indices)
                nd[classified>100] = np.nan
                
                maps.append(nd)

            nd_stack = np.stack(maps, axis=0)
            norm_diff = np.nanmean(nd_stack, axis=0)
                
        else:

            norm_diff = np.zeros((np.shape(stack)[0],np.shape(stack)[1]),
                                dtype=np.float32)
            norm_diff[:] = np.nan
            
        # mask for external pixels and clouds       
        norm_diff[stack[:,:,i] == 255] = np.nan
        norm_diff[stack[:,:,i] == 205] = np.nan
        
        return norm_diff

    norm_diff = Parallel(n_jobs=N_proc)(delayed(load_date)(i) for i in range(len(df_rpj)))
    
    # create the stack   
    stack_nd = np.moveaxis(np.array(norm_diff),0,-1)
    
    del norm_diff
    gc.collect()
    
    return stack_nd



def load_GMfeatures(features, dem_path, indices):
    """
    This function loads static geomorphological features from tif files saved
    in the same folder of the DEM
    """
    
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    
    nrows = iend-i0 + 1
    ncols = jend-j0 + 1
    
    feat_dic = dict.fromkeys(features)
    # SnowFLAKES auxiliary directories use DEM.tif beside slope.tif and aspect.tif.
    dem_path = os.fspath(dem_path)
    
    for f in features:
        if f=='elevation':
            img, info = open_image(dem_path)
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
    
        if f=='slope':
            img, info = open_image(re.sub(r"dem(?=\.tiff?$)", "slope", dem_path, flags=re.I))
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
    
        if "aspect" in f:
            img, info = open_image(re.sub(r"dem(?=\.tiff?$)", "aspect", dem_path, flags=re.I))
            aspect = img.ReadAsArray(i0, j0, nrows, ncols)
            aspect[np.isnan(aspect)] = 0
            img = None
                        
            if f=="aspect":
                feat_dic[f] = aspect               
            if f=='N_S_aspect':
                feat_dic[f] = np.cos(np.deg2rad(aspect))
            if f== 'E_W_aspect':
                feat_dic[f] = np.sin(np.deg2rad(aspect))

    
        if f=='tc':
            img, info = open_image(dem_path.replace('dem','tc9'))
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
    
        if f=='skyview':
            img, info = open_image(dem_path.replace('dem','skyview'))
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
                
        if f=='wind':
            img, info = open_image(dem_path.replace('dem','wind'))
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
            
        if f=='forest':
            img, info = open_image(dem_path.replace('dem','forest'))
            feat_dic[f] = img.ReadAsArray(i0, j0, nrows, ncols)
            img = None
            
    return feat_dic
