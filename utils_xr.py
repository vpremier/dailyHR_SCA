#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 17 15:29:13 2025

@author: vpremier
"""
import xarray as xr


def get_LR_mask(mask, pixel_ratio=20, nv_thres=40):
    """
    Generate a low-resolution mask from a high-resolution xarray DataArray.
    
    Parameters:
    mask (xr.DataArray): Input high-resolution mask as an xarray DataArray.
    pixel_ratio (int or tuple): Factor by which to downscale the resolution.
        - If an int, both x and y dimensions are reduced by this factor.
        - If a tuple, specifies (pixel_ratio_y, pixel_ratio_x).
    nv_thres (int): Threshold percentage (0-100) for valid pixels in the low-resolution mask.
    
    Returns:
    xr.DataArray: Low-resolution mask with values of 1 (valid) and 0 (invalid).
    """
    
    if isinstance(pixel_ratio, int):
        pixel_ratio_x = pixel_ratio
        pixel_ratio_y = pixel_ratio
    elif isinstance(pixel_ratio, tuple):
        pixel_ratio_y, pixel_ratio_x = pixel_ratio
    
    # Mask valid and snowy pixels
    mask_valid = mask == 1  
    
    # Aggregate to new spatial resolution
    valid_coarsed = mask_valid.coarsen(x=pixel_ratio_x, y=pixel_ratio_y, boundary="exact").mean()
    
    valid_threshold = nv_thres/pixel_ratio**2 
    mask_LR = xr.where(valid_coarsed > valid_threshold, 1, 0)
    
    return mask_LR




def compare_snowMaps(paths, binary=False, snow_thres=None):
    """
    This function combines multiple snow cover maps.
    
    If you give fractional snow cover maps, it takes an average value 
    for valid pixels and excludes non-valid pixels.
    
    If binarizing the maps (only 100-snow or 0-snow free), it applies the
    following rules:
    1. If one is NoData, keep the information of the other.
    2. If they have the same information, keep it.
    3. If they differ, replace with NoData value (205).
    
    Parameters:
    - paths (list): List of file paths for HR images.
    - binary (bool): Whether to binarize the snow maps (default: False).
    - snowT (int, optional): Snow threshold, required if `binary=True`.
    
    Returns:
    - final_map (xr.DataArray): Combined snow map.
    """

    # Check if binary=True but snowT is not provided
    if binary and snow_thres is None:
        raise ValueError("If binary=True, you must define a snowT threshold.")

    # Load the HR images
    ds = xr.open_mfdataset(paths, combine='nested', concat_dim="band")

    # Replace invalid values (>100) with NaN
    snowMap = ds.where(ds <= 100)
    
    # Binarize
    if binary:
        snowMap = scf2binary(ds, snow_thres)
    
    # Compute the average along the band dimension
    avg_map = snowMap.mean(dim='band', skipna=True)
    
    if binary:
        # Keep values of 100 or 0 (meaning all bands have the same value),
        # otherwise replace with 205 (NoData)
        final_map = xr.where((avg_map == 100) | (avg_map == 0), avg_map, 205)
        final_map = final_map.astype(np.int16)       
    else:
        final_map = avg_map.fillna(205)
    
    final_map = final_map.compute()
    return final_map




def scf2binary(snowMap, snow_thres):
    """
    Convert a Xarray HR map from SCF to a binary map.
    
    Parameters:
    - snowMap (xarray.DataArray): The input snow cover fraction map (SCF).
    - snowT (int): The snow threshold.
    
    Returns:
    - xarray.DataArray: Binary snow map with values [0, 100].
    """
     
    # Apply the thresholding 
    binaryMap = xr.where((snowMap > snow_thres) & (snowMap <= 100), 100, snowMap)
    binaryMap = xr.where(snowMap <= snow_thres, 0, binaryMap)

    return binaryMap



def mask_nv(snowMap, mask, codes=[205, 210, 255, 254]):
    """
    Update the values in the xarray dataset, replacing those matching
    the specified codes with 205, and setting the mask values to 255.
    
    Parameters:
    - dataset: xarray.Dataset or xarray.DataArray
    - mask: boolean array or mask to set values to 255
    - codes: list of codes to be replaced with 205
    
    Returns:
    - Updated xarray.Dataset or xarray.DataArray
    """
    # Iterate over all variables in the dataset
    for var_name in snowMap.data_vars:
        var = snowMap[var_name]
        
        # Apply the mask for invalid codes
        nonvalid = np.isin(var, codes)
        var = xr.where(~nonvalid, var, 205)  # Replace invalid codes with 205
        
        # Apply the mask array to set corresponding values to 255
        var = xr.where(mask, 255, var)  # Set mask locations to 255
        
        # Assign the updated variable back to the dataset
        snowMap[var_name] = (var.dims, var[var_name].data)  
        
    return snowMap




def scf(snowMap, pixel_ratio=20, nv_thres=40, scf_min=False, scf_max=False):
    """
    Calculates the Snow Cover Fraction (SCF) from a given snow cover map.
    
    Parameters
    ----------
    snowMap : xarray.Dataset
        The original HR snow cover map, where pixel values indicate
        the presence of snow (100), no snow (0), or potentially no-data values.
    pixel_ratio : int or tuple, optional, default=20
        If an int, it represents the number of pixels to be aggregated in both dimensions (e.g., 20x20).
        If a tuple, it specifies the number of rows and columns for aggregation as (nrows, ncols).
    nv_thres : int, optional, default=40
        The maximum number of no-data HR pixels allowed in an aggregated pixel.
        If this threshold is exceeded, the aggregated pixel is assigned as no-data (205).
    scf_min : bool, optional, default=False
        If True, returns the minimum possible snow cover fraction considering all 
        no-data pixels as snow free.
    scf_max : bool, optional, default=False
        If True, returns the maximum possible snow cover fraction considering all
        no-data pixels as snow.
    
    Returns
    -------
    np.array
        A numpy array representing the aggregated fractional snow cover:
        - If `scf_min` is True, returns the raw snow cover fraction.
        - If `scf_max` is True, returns the upper estimate of snow cover fraction.
        - Otherwise, returns the SCF with no-data threshold applied (values range from 0 to 100, with 205 for no-data).
    """
    
    if isinstance(pixel_ratio, int):
        pixel_ratio_x = pixel_ratio
        pixel_ratio_y = pixel_ratio
    elif isinstance(pixel_ratio, tuple):
        pixel_ratio_y, pixel_ratio_x = pixel_ratio
    
    # Mask valid and snowy pixels
    mask_valid = snowMap <= 100  # Valid pixels (0-100 range)
    mask_snow = snowMap == 100   # Snow-covered pixels
    
    # Aggregate to new spatial resolution
    valid_coarsed = mask_valid.coarsen(x=pixel_ratio_x, y=pixel_ratio_y, boundary="exact").mean()
    snow_coarsed = mask_snow.coarsen(x=pixel_ratio_x, y=pixel_ratio_y, boundary="exact").mean()
    
    # Compute the SCF
    scf_lr = snow_coarsed / valid_coarsed
    
    # Define valid threshold
    valid_threshold = 1 - nv_thres/(pixel_ratio**2)
    
    if scf_min:
        return snow_coarsed*100
    elif scf_max:
        return (1 - valid_coarsed + snow_coarsed)*100
    else:
        return xr.where(valid_coarsed > valid_threshold, scf_lr * 100, 205)
    
    
    
    

def get_cp_scf(df, mask, delta, epsilon, codes=[205,210,255,254], snow_thres=0, 
               params_scf = {'pixel_ratio':10, 'nv_thres' : 40, 'scf_min':False, 'scf_max':False} , 
               outfld = None, save=False, N_proc=-1):
    """
    This function calculates the snov cover fraction variability
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with dates as Indices (format YYYY-MM-DD) and two columns 
        with S2A_fileName and LC8_fileName
    dem_path : str
        path to the corresponding DEM tif file
    SCF_1 : list
        list with the lower limits of the considered SCF ranges
    SCF_1 : list
        list with the upper limits of the considered SCF ranges
    pixel_ratio : int or tuple, optional
         If an int, it's the number of pixels to be aggregated to obtain the new 
         resolution (e.g., 20x20). If a tuple, it specifies the number of rows 
         and columns for aggregation (nrows, ncols)
    outfld = str, optional
        path to the folder where to save the outputs
    save : bool, optional
        whether to save the outputs as tif files
        
    Returns
    -------
    dic_scf_var : dict
        dictionary with the computed SCF variability maps
    dic_occur : dict
        dictionary with the computed number of occurences of the selected SCF
        ranges
    
    """
    
    
    # load the dataset
    with tqdm_joblib(tqdm(desc="Processing dates", total=len(df))):
        results = Parallel(n_jobs=N_proc)(
            delayed(load_date)(
                df, i, mask, codes=codes, resType='HR', binary=True, 
                snow_thres=snow_thres, aggregate=True, params_scf=params_scf
            ) for i in range(len(df))
        )
    
    snowMaps, scfMaps = zip(*results)  # Unpack snowMap and scfMaps
    snowMaps = xr.concat(snowMaps, dim="time").assign_coords(time=df.index).squeeze()
    scfMaps = xr.concat(scfMaps, dim="time").assign_coords(time=df.index).squeeze()
    

    # get a dictionary with the SCF ranges for which you want to compute
    # the conditional probability
    SCF_1 = list(range(0,100,delta))
    SCF_2 = list(range(delta,100+delta, delta))
    

    dic_CP_scf = {}
    dic_occur = {}
    scf_range_dic = {}
    
    for scf1,scf2 in zip(SCF_1,SCF_2):
        scf_l = max(0, scf1 - epsilon)
        scf_u = min(100, scf2 + epsilon)

        key = f"{scf1}_{scf2}" 
        print(f'Computing CP by considering {scf_l}<SCF<={scf_u}')

        # Create SCF mask
        if scf_l ==0:
            mask_scf = (scfMaps >= scf_l) & (scfMaps <= scf_u)
        else:
            mask_scf = (scfMaps > scf_l) & (scfMaps <= scf_u)
        
        # Upsample the mask to HR resolution   
        mask_scf_hr = mask_scf.interp_like(snowMaps, method="linear")

        # condition: pixels that are snow and within scf range
        mask_cp_snow = mask_scf_hr & (snowMaps==100)
    
        # sum of all the snow pixels over time
        sum_cp_snow = mask_cp_snow.sum(dim="time")
        
        # mask of all the scf occurences over time
        occurence = mask_scf_hr.sum(dim="time")
        
        # conditional probabilities
        cp = xr.where(occurence > 0, sum_cp_snow / occurence, np.nan)
        
        dic_CP_scf[key] = cp
        dic_occur[key] = occurence
        
        scf_range_dic[key] = (scf1, scf2)
        
        
    