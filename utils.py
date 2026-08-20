#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  4 20:36:30 2021

@author: vpremier
"""

from osgeo import gdal, osr
import numpy as np
import os
import re
import xarray as xr
from rasterio.features import geometry_mask
from affine import Affine
import rioxarray as rxr
from datetime import datetime
import pickle
import json


def load_config(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def open_image(image_path):
    """Opens an image and reads its metadata.
    
    Parameters
    ----------
    image_path : str
        path to an image
    
    Returns
    -------
    image : osgeo.gdal.Dataset
        the opened image
    information : dict
        dictionary containing image metadata    
    """
    
    image = gdal.Open(image_path)
    
    if image is None:
        print('could not open ' + image_path)
        return
        
    cols = image.RasterXSize
    rows = image.RasterYSize
    geotransform = image.GetGeoTransform()
    proj = image.GetProjection()
    minx = geotransform[0]
    maxy = geotransform[3]
    maxx = minx + geotransform[1] * cols
    miny = maxy + geotransform[5] * rows
    X_Y_raster_size = [cols, rows]
    extent = [minx, miny, maxx, maxy]
    information = {}
    information['geotransform'] = geotransform
    information['extent'] = extent
    information['X_Y_raster_size'] = X_Y_raster_size
    information['projection'] = proj

    return image, information



def mask_nv(array, mask, codes=[205,210,255,254]):
    """
    Mask non-valid pixels and apply a mask to set specified regions to 255.

    - Non-valid pixels (defined by `codes`) are set to 205 (NoData).
    - Masked pixels (where `mask` is True) are set to 255.

    Parameters:
    - array (np.ndarray): Input array to be modified.
    - mask (np.ndarray): Boolean mask array, same shape as `array`.
    - codes (list, optional): List of values representing non-valid pixels (default: [205, 210, 255, 254]).

    Returns:
    - np.ndarray: Modified array with non-valid pixels set to 205 and masked pixels set to 255.
    """

    
    nonvalid = np.isin(array, codes)
    array[nonvalid] = 205
    
    array[mask] = 255
    
    return array


def get_LR_mask(mask, pixel_ratio=20, nv_thres=40):
    """
    Generate a low-resolution mask from a high-resolution mask represented as a NumPy array.

    This function takes a high-resolution binary mask (where 1 represents non-valid pixels 
    and 0 represents valid pixels), downscales it to a lower resolution by averaging over 
    regions of size defined by `pixel_ratio`, and generates a low-resolution mask where a pixel 
    is set to `True` (valid) if the number of invalid pixels within the corresponding region 
    does not exceed a certain threshold defined by `nv_thres`.

    Parameters:
    mask (np.ndarray): Input high-resolution mask as a NumPy array. The mask is expected to
                       have values of 1 (valid pixel) and 0 (invalid pixel).
    pixel_ratio (int): The factor by which the resolution is downscaled. It defines the size
                       of the region over which the average is taken to generate a single pixel
                       in the low-resolution mask. Default is 20.
    nv_thres (int): The threshold value for the number of invalid pixels.

    Returns:
    np.ndarray: A NumPy array representing the low-resolution mask. The values in this mask are
                `True` (invalid) or `False` (valid) depending on whether the number of valid pixels 
                in the corresponding region exceeds the threshold.
    """
    
    # Calculate the number of rows and columns of the new low-resolution mask
    nrows = int(np.shape(mask)[0] / pixel_ratio)
    ncols = int(np.shape(mask)[1] / pixel_ratio)
    
    # Initialize the low-resolution mask as a boolean array (False for invalid pixels)
    mask_LR = np.zeros(shape=(nrows, ncols), dtype=bool)
    
    # Variables for row and column iteration
    y_j = 0
    x_i = 0
    
    # Iterate over rows of the low-resolution mask
    for j in range(0, nrows):                                    
        # Reset column counter for each row
        x_i = 0             
        # Iterate over columns of the low-resolution mask
        for i in range(0, ncols):

            # Extract the region of the high-resolution mask corresponding to the current low-res pixel
            data_ij = mask[y_j:y_j + pixel_ratio, x_i:x_i + pixel_ratio]

            # Calculate the number of valid (non-zero) pixels in this region
            nv_sum = np.sum(data_ij)

            # Set the low-resolution pixel to True if the valid pixels exceed the threshold
            if nv_sum >= nv_thres:
                mask_LR[j, i] = True

            # Move the column index by the pixel_ratio
            x_i += pixel_ratio
        
        # Move the row index by the pixel_ratio
        y_j += pixel_ratio
                
    return mask_LR




def load_mask(dem_path, dem_suffix='dem', water_suffix='water', glacier_suffix='glacier', 
              pixel_ratio=20, nv_thres=40, include_glacier=True, include_water=True):

    """
    Load and process DEM, water, and glacier masks into a final low-resolution mask.
    
    Args:
    - dem_path: Path to the DEM file.
    - dem_suffix, water_suffix, glacier_suffix: Suffixes for loading the DEM, water, and glacier layers.
    - pixel_ratio: Downscale factor for creating low-resolution masks.
    - nv_thres: Threshold for determining valid pixels in the low-resolution mask.
    - include_glacier: Whether to include the glacier mask in the final mask.
    - include_water: Whether to include the water mask in the final mask.

    
    Returns:
    - DEM: The DEM array.
    - mask: The combined high-resolution mask array.
    - mask_LR: The low-resolution mask array.
    """

    # --- Step 1: Read Input Datasets ---
    # Read DEM
    img, info = open_image(dem_path)
    DEM = img.ReadAsArray()
    img = None

    # Read water mask
    water_path = dem_path.replace(dem_suffix, water_suffix)
    img, _ = open_image(water_path)
    water = img.ReadAsArray()
    img = None

    # Read glacier mask
    glacier_path = dem_path.replace(dem_suffix, glacier_suffix)
    img, _ = open_image(glacier_path)
    glacier = img.ReadAsArray()
    img = None

    # --- Step 2: Create Base Mask for Invalid Pixels ---
    mask_dem = np.logical_or(np.isnan(DEM), (DEM <= 0.001))

    # --- Step 3: Combine Masks Based on Options ---
    if include_glacier and include_water:
        mask = np.logical_or.reduce((mask_dem, glacier == 1, water == 1))
    elif include_water:
        mask = np.logical_or(mask_dem, water == 1)
    elif include_glacier:
        mask = np.logical_or(mask_dem, glacier == 1)
    else:
        mask = mask_dem

    mask_LR = get_LR_mask(mask, pixel_ratio=pixel_ratio, nv_thres=nv_thres) 

    return mask, glacier, water, mask_LR, info


def get_mask_indices(mask, info, shape, resType='HR', pixel_ratio=20):
    
    if shape:
        # Create the affine transformation from the geotransform
        affine_transform = Affine(info['geotransform'][1],
                                  info['geotransform'][2],
                                  info['geotransform'][0],
                                  info['geotransform'][4],
                                  info['geotransform'][5],
                                  info['geotransform'][3])
        dims = info['X_Y_raster_size'][1],info['X_Y_raster_size'][0]
        mask = geometry_mask(
                        shape, 
                        transform=affine_transform, 
                        invert=True,  # True means inside the shape is True
                        out_shape=dims
                    )
        
        # convert to LR-> at least 1 valid to be valid 
        mask_LR = get_LR_mask(mask, pixel_ratio=pixel_ratio, nv_thres=1)
        
        # get back to HR
        mask_HR = np.repeat(mask_LR, pixel_ratio, axis=0)
        mask_HR = np.repeat(mask_HR, pixel_ratio, axis=1)
        
        if resType=='HR':
            mask_shape = mask_HR
        else:
            mask_shape = mask_LR
            
        j0 = int(np.where(mask_shape.any(axis=1))[0][0])
        jend = int(np.where(mask_shape.any(axis=1))[0][-1])
        i0 = int(np.where(mask_shape.any(axis=0))[0][0])
        iend = int(np.where(mask_shape.any(axis=0))[0][-1])
    else:
        if resType=='HR':
            j0 = 0
            jend = np.shape(mask)[0]-1
            i0 = 0
            iend = np.shape(mask)[1]-1
        else:
            j0 = 0
            jend = int(np.shape(mask)[0]/pixel_ratio)-1
            i0 = 0
            iend = int(np.shape(mask)[1]/pixel_ratio)-1


    return i0, iend, j0, jend



def scf2binary(snowMap, snow_thres):
    """
    Convert a HR map from scf to binary map.
    """
    snowMap[np.logical_and(snowMap>snow_thres,snowMap<=100)] = 100
    snowMap[snowMap <= snow_thres] = 0
    
    return snowMap




def compare_snowMaps(paths, indices, binary=False, snow_thres=None, nodata_value=205):
    """
    This function combines multiple snow cover maps using GDAL and NumPy.
    
    If fractional snow cover maps are provided, the function computes the average 
    value for valid pixels, excluding invalid pixels. If binarizing the maps (i.e., 
    converting to snow/no-snow values), it applies the following rules:
    
    1. If one map has NoData at a pixel, keep the information from the other map.
    2. If the maps have the same information for a pixel, keep it.
    3. If the maps differ at a pixel, replace the value with the NoData value.
    
    Parameters:
    - paths (list): List of file paths (e.g., .tif files).
    - mask (np.ndarray): A binary mask to define the region of interest. The function 
      uses this mask to select a subset of pixels in the snow maps.
    - binary (bool, optional): Whether to binarize the snow maps. Default is False. 
      If True, the maps are converted to binary (100 for snow, 0 for no snow).
    - snow_thres (int, optional): Snow threshold, used when `binary=True`, to 
      determine what constitutes snow (values greater than `snow_thres` are treated 
      as snow). Required if `binary=True`.
    - nodata_value (int, optional): The value to replace pixels that are invalid or 
      differ between the maps. Default is 205.
    - cut_nan (bool, optional): If True, it will cut the extent to ognore invalid 
      pixels. Default is True.

    Returns:
    - final_map (np.ndarray): The combined snow cover map as a NumPy array. This 
      array is either a binary or fractional map depending on the `binary` parameter. 
      Values are rounded and cast to `np.int16` type.

    Notes:
    - The function assumes all input maps have the same dimensions and geospatial 
      alignment. The mask is used to subset the input maps before processing.
    """


    # get the subset indices based on a mask
    i0, iend, j0, jend = indices

    # Check if binary=True but snowT is not provided
    if binary and snow_thres is None:
        raise ValueError("If binary=True, you must define a snowT threshold.")

    # Read the bands into NumPy arrays
    maps = []
    for path in paths:
        img, _ = open_image(path)
        snowMap = img.ReadAsArray(i0, j0, iend-i0+1, jend-j0+1)
        img = None
        
        if binary:
            snowMap = scf2binary(snowMap, snow_thres)

        # Replace invalid values (>100) with NaN (or the nodata value)
        snowMap = snowMap.astype(np.float32)
        snowMap[snowMap > 100] = np.nan
        maps.append(snowMap)

    # Stack all bands along a new axis (for averaging across bands)
    snow_map_stack = np.stack(maps, axis=0)

    avg_map = np.nanmean(snow_map_stack, axis=0)


    if binary:
        # Keep values of 100 or 0 (meaning all bands have the same value),
        # otherwise replace with 205 (NoData)
        avg_map[np.logical_and(avg_map!=0, avg_map!=100)] = nodata_value
        
    final_map = np.nan_to_num(avg_map, nan=nodata_value)
    final_map = np.round(final_map)
    final_map = final_map.astype(np.int16)     

    return final_map




def scf(array, pixel_ratio = 20, codes = [205, 210, 254, 255], nv_thres = 40, 
        scf_min = False, scf_max = False):
    """
    This function calculates the snow cover fraction from a snow cover map which 
    is given as input as a np.array
    
    Parameters
    ----------
    array : np.array 
        representing the snow cover map
   pixel_ratio : int or tuple, optional
        If an int, it's the number of pixels to be aggregated to obtain the new 
        resolution (e.g., 20x20). If a tuple, it specifies the number of rows 
        and columns for aggregation (nrows, ncols)
    codes : list, optional
        list of the codes assigned as no data value
    nv_thres : int, optional
        max number of pixels which can be no data. If this number is matched or 
        exceeded, the aggregated pixel is assigned as no data
        
    Returns
    -------
    aggregated : np.array
        array with the aggregated fractional snow cover
    
    """
    
    if isinstance(pixel_ratio, int):
        # number of columns and rows of the output aggregated array
        pixel_ratio_x = pixel_ratio
        pixel_ratio_y = pixel_ratio
    elif isinstance(pixel_ratio, tuple):
        pixel_ratio_y = pixel_ratio[0]
        pixel_ratio_x = pixel_ratio[1]
        
        
    # number of columns and rows of the output aggregated array
    nrows = int(np.shape(array)[0]/pixel_ratio_y)
    ncols = int(np.shape(array)[1]/pixel_ratio_x)


        
    #initialize aggregated array
    aggregated = np.ones(shape=(nrows, ncols)) * 255
    
    scf_correct = not(scf_min) and not(scf_max)
    
    # iterate over rows
    y_j = 0
    x_i = 0
    for j in range(0, nrows):                                    
        # reset column counter
        x_i = 0             
        # iterate over columns
        for i in range(0, ncols):

            # read the slice of the scene matching the current
            # estimator pixel
            data_ij = array[y_j:y_j + pixel_ratio_y,x_i: x_i + pixel_ratio_x]

            # check if the pixels are valid
            if any([erc in data_ij for erc in codes]):
                nv_sum = sum([np.sum(data_ij == erc) for erc in codes])
                
                if scf_min:
                    aggregated[j, i] = np.sum(data_ij[data_ij <= 100]) / data_ij.size 
                    
                if scf_max:
                    aggregated[j,i] = (np.sum(data_ij[data_ij <= 100]) + \
                                      nv_sum*100) / data_ij.size 
                
                
                if scf_correct and nv_sum < nv_thres:
                    # calculate snow cover fraction
                    aggregated[j, i] = np.sum(data_ij[data_ij <= 100]) / (data_ij.size - nv_sum)
            else: 
                
                aggregated[j,i] = np.sum(data_ij) / data_ij.size
            # advance column counter by number of high resolution pixels
            # contained in one low resoution pixels
            x_i += pixel_ratio_x
        
        # advance row counter by number of high resolution pixels
        # contained in one low resoution pixels
        y_j += pixel_ratio_y
        
    return aggregated


def load_ts(path):
    """
    Get the extension of the data   
    """
    
    ext = os.path.basename(path).split('.')[-1]
    if ext == 'nc':
        data = xr.open_dataset(path)
        data = data.load()
    elif ext == 'pickle':
        data = pickle.load(open(path, 'rb'))
 
    return data



def save_nc(outname, array, info, df, varname, unit, scale=1, dtype = 'int32',
            complevel = 9, auxiliary_vars=None):
   

    time = df.index
    reference_time = df.index[0]
    
        
 
    if type(array) is xr.core.dataset.Dataset:
        da = array
       
    else:
        # in this way, the coordinate is the upper left corner
        nx = np.shape(array)[1]; ny = np.shape(array)[0]
        
        x = info['geotransform'][0] + info['geotransform'][1]/2 + \
            info['geotransform'][1]*np.arange(nx)
        y = info['geotransform'][3] + info['geotransform'][5]/2 + \
            info['geotransform'][5]*np.arange(ny)
        
 
    
        da = xr.DataArray(
            name = varname,
            data=array,
            dims=["y","x",  "time"],
            coords=dict(
                x=(["x"], x),
                y=(["y"], y),
                time=time,
                reference_time=reference_time,
            ),
            attrs=dict(
                units=unit,
            ),
        )
    
        da = da.transpose("time", "y", "x")

        if auxiliary_vars:
            data_vars = {varname: da}
            for auxiliary_name, auxiliary in auxiliary_vars.items():
                if isinstance(auxiliary, tuple):
                    auxiliary_array, auxiliary_attrs = auxiliary
                else:
                    auxiliary_array, auxiliary_attrs = auxiliary, {}
                if np.shape(auxiliary_array) != np.shape(array):
                    raise ValueError(
                        f"Auxiliary variable {auxiliary_name!r} has shape "
                        f"{np.shape(auxiliary_array)}, expected {np.shape(array)}"
                    )
                data_vars[auxiliary_name] = xr.DataArray(
                    auxiliary_array,
                    dims=["y", "x", "time"],
                    coords={"x": x, "y": y, "time": time},
                    attrs=auxiliary_attrs,
                ).transpose("time", "y", "x")
            da = xr.Dataset(data_vars)

    if os.path.exists(outname):
        print("The output netcdf already exists")
        da_0 = load_ts(outname)
        da = xr.combine_by_coords([da_0, da])
        os.remove(outname)
        
    #get EPSG
    srs = osr.SpatialReference()
    srs.ImportFromWkt(info['projection'])
    
    # da = da.assign_coords({"crs": info['projection']})



    da.rio.write_crs("epsg:" + srs.GetAttrValue('AUTHORITY',1), 
                     inplace=True).rio.set_spatial_dims(
                         x_dim="x",
                         y_dim="y",inplace=True).rio.write_coordinate_system(inplace=True)
                         
    da.rio.write_coordinate_system("epsg:" + srs.GetAttrValue('AUTHORITY',1))
    
    encode = {varname: {'zlib': True, 'complevel':complevel,
                        'dtype': dtype}}
    if isinstance(da, xr.Dataset):
        for auxiliary_name in da.data_vars:
            if auxiliary_name != varname:
                encode[auxiliary_name] = {
                    'zlib': True, 'complevel': complevel, 'dtype': 'uint8'
                }
    
    da.to_netcdf(outname, encoding=encode)
    


def dateFromFileName(string):
    """Return a date from a file name
    
    Parameters
    ----------
    string : str
        path to an image
    
    Returns
    -------
    date : datetime
        the date  
    """
    match = re.search(r'\d{8}', string)
    if match is None:
        raise ValueError(f"No YYYYMMDD date found in file name: {string}")
    date = datetime.strptime(match.group(), '%Y%m%d').date()
    
    return(date)
 
    


def get_new_path(df, folder_list=None):
    """
    The function looks for the correct subfolder when changing the main
    directory that contains the data and creates a new dataframe with the 
    correct paths.

    Parameters:
    df (pd.DataFrame): Input dataframe containing file paths.
    folder_list (dict, optional): A dictionary mapping "HR_fileName*" columns 
                                  to specific folders where paths should be updated.
    
    Returns:
    pd.DataFrame: A new dataframe with updated paths.
    """

    df_new = df.copy()

    # Find all columns that start with "HR_fileName"
    hr_cols = [col for col in df.columns if col.startswith("HR_fileName")]

    # If no folder_list is provided, use a default empty dictionary
    if folder_list is None:
        folder_list = {}

    # Apply transformations to the identified columns
    for col in hr_cols:
        if col in folder_list:
            df_new[col] = df_new[col].apply(
                lambda x: x if x == 'M' else folder_list[col]
            )
        else:
            # Default behavior: Get the grandparent directory
            df_new[col] = df_new[col].apply(
                lambda x: x if x == 'M' else os.path.normpath(x).rsplit(os.sep, maxsplit=3)[0]
            )

    return df_new




def normalized_difference(img_path_1, img_path_2, indices):
    """
    The function computes the normalized diffference between
    two images (bands)
    """
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    
    # open the images
    img_1, info_1 = open_image(img_path_1)
    img_2, info_2 = open_image(img_path_2)
    
        
    band_1 = img_1.ReadAsArray(i0, j0, iend-i0+1, jend-j0+1)
    band_2 = img_2.ReadAsArray(i0, j0, iend-i0+1, jend-j0+1)   

    img_1 = None
    img_2 = None
    
    norm_diff = (band_1 - band_2) / (band_1 + band_2)
    
    band_1 = None
    band_2 = None
    
    return norm_diff





def get_LR_dem(dem, pixel_ratio=20):
    
    # rows and columns of the new mask
    nrows = int(np.shape(dem)[0]/pixel_ratio)
    ncols = int(np.shape(dem)[1]/pixel_ratio)
    
    #initialize array
    dem_LR = np.zeros(shape=(nrows, ncols))
    
    # iterate over rows
    y_j = 0
    x_i = 0
    for j in range(0, nrows):                                    
        # reset column counter
        x_i = 0             
        # iterate over columns
        for i in range(0, ncols):

            # read the slice of the scene matching the current
            # estimator pixel
            dem_LR[j, i] = np.nanmean(dem[y_j:y_j + pixel_ratio,x_i: x_i + pixel_ratio])

            # advance column counter by number of high resolution pixels
            # contained in one low resoution pixels
            x_i += pixel_ratio
        
        # advance row counter by number of high resolution pixels
        # contained in one low resoution pixels
        y_j += pixel_ratio
                
    return dem_LR



def get_CP(SCFMap, scf_range_dic, CP_scf_dic, pixel_ratio=20):
    """
    Computes the conditional probability (CP) map based on the Snow Cover Fraction (SCF) map
    and the given SCF ranges and their corresponding CP values.

    Parameters:
    ----------
    SCFMap : np.ndarray
        Low-resolution SCF map with values between 0 and 100.
    scf_range_dic : dict
        Dictionary containing SCF ranges. Keys are strings like '0_20', and values are tuples (lower_bound, upper_bound).
    CP_scf_dic : dict
        Dictionary containing CP maps corresponding to the SCF ranges in `scf_range_dic`.
    pixel_ratio : int, optional
        Upscaling factor from low-resolution SCF map to high-resolution CP map (default is 20).

    Returns:
    -------
    cpMap : np.ndarray
        High-resolution conditional probability map with values between 0 and 1.
    """

    # Upscale SCFMap to high resolution
    SCFMapHR = SCFMap.repeat(pixel_ratio, axis=0).repeat(pixel_ratio, axis=1) 
    
    # Initialize cpMap with NaNs
    cpMap = np.full(SCFMapHR.shape, np.nan, dtype=float)

    # Iterate through SCF ranges and update the cpMap accordingly
    for key, (scf_lower, scf_upper) in scf_range_dic.items():
        cp = CP_scf_dic[key]

        # Define condition for the SCF range
        if key == '0_20':
            condition = np.logical_and(SCFMapHR >= scf_lower, SCFMapHR <= scf_upper)
        else:
            condition = np.logical_and(SCFMapHR > scf_lower, SCFMapHR <= scf_upper)
        
        # Update cpMap where condition is True
        cpMap[condition] = cp[condition]

    # Handle special cases: SCFMapHR == 0 -> cp = 0, SCFMapHR == 100 -> cp = 1
    cpMap[SCFMapHR == 0] = 0
    cpMap[SCFMapHR == 100] = 1

    return cpMap





def interpolate_scf(stack_SCF, stack_SCF_min, stack_SCF_max, df,
                    return_interpolation_mask=False):
    """Fill missing coarse SCF through time.

    The optional mask identifies only cells that changed from missing (205 or
    NaN) to a valid 0--100 value in this exact interpolation operation.
    """
    # convert to xarray to perform the linear interpolation
    SCF = xr.DataArray(stack_SCF, dims=('x', 'y','time'), 
                       coords={'time': df.index})
    SCF = SCF.where(SCF!=205)
    SCF_interp = SCF.interpolate_na(dim='time',method='linear')
    
    del SCF
    
    SCF_min = xr.DataArray(stack_SCF_min, dims=('x', 'y','time'), 
                           coords={'time': df.index})
    SCF_min = SCF_min.where(SCF_min!=205)
    SCF_min_interp = SCF_min.interpolate_na(dim='time',method='linear')
    
    del SCF_min
    
    SCF_max = xr.DataArray(stack_SCF_max, dims=('x', 'y','time'), 
                           coords={'time': df.index})
    SCF_max = SCF_max.where(SCF_max!=205)
    SCF_max_interp = SCF_max.interpolate_na(dim='time',method='linear')
    
    del SCF_max
    
    SCF_interp = np.asarray(SCF_interp, dtype=np.float32)
    SCF_min_interp = np.asarray(SCF_min_interp, dtype=np.float32)
    SCF_max_interp = np.asarray(SCF_max_interp, dtype=np.float32)

    interpolation_mask = np.logical_and(
        np.logical_or(~np.isfinite(stack_SCF), np.asarray(stack_SCF) == 205),
        np.logical_and(SCF_interp >= 0, SCF_interp <= 100),
    )
    
    valid_mask = np.logical_and(SCF_interp>=0,SCF_interp<=100)
            
    c_min = np.logical_and(np.less(SCF_interp,SCF_min_interp),valid_mask)  
    c_max = np.logical_and(np.greater(SCF_interp,SCF_max_interp),valid_mask)
    
    SCF_interp[c_min] = SCF_min_interp[c_min]
    SCF_interp[c_max] = SCF_max_interp[c_max]
    
    result = (SCF_interp, SCF_min_interp, SCF_max_interp)
    if return_interpolation_mask:
        return (*result, interpolation_mask)
    return result




def get_new_info(mask, info, indices):
    
    imin, imax, jmin, jmax = indices
    
    # Find indices where mask is False (valid region)
    indices = np.where(~mask)
    
    # # Ensure there are valid indices before accessing
    # if indices[0].size > 0 and indices[1].size > 0:
    #     imin = indices[1].min()
    #     imax = indices[1].max()
        
    #     jmin = indices[0].min()
    #     jmax = indices[0].max()
    # else:
    #     # Handle the case where all values are masked (e.g., set defaults)
    #     imin, imax, jmin, jmax = None, None, None, None
    
    
    xmin_new = info['geotransform'][0] + imin*info['geotransform'][1] 
    xmax_new = info['geotransform'][0] + (imax+1)*info['geotransform'][1] 

    ymax_new = info['geotransform'][3] + jmin*info['geotransform'][5] 
    ymin_new = info['geotransform'][3] + (jmax+1)*info['geotransform'][5] 
    
    info_new = info.copy()
    
    info_new['geotransform']= (xmin_new, info['geotransform'][1], 0,
                                   ymax_new, 0, info['geotransform'][5])
    info_new['extent'] = [xmin_new, ymin_new, xmax_new, ymax_new]
    info_new['X_Y_raster_size']= [imax-imin+1, jmax-jmin+1]
    
    return info_new
