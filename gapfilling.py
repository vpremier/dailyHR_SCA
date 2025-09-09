# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 12:32:25 2020

@author: WPremier
"""

import numpy as np
import gc


def partial_SCA(array, valid_scf_vect, mask, cloud_mask, cloud_thres):
    """
    This function calculates the SCF for the cloud masked area as well
    as a variable called "difference" which rapresents the % of the 
    pixels whose classification does not agree
    """
    # number of valid pixels
    pixels_to_check = array[np.logical_and(~mask,~cloud_mask)]
    valid_pixels = np.ma.array(pixels_to_check,mask =pixels_to_check>100)
    N_valid_pixels = np.sum(pixels_to_check<=100)
    N_total_pixels = np.sum(np.logical_and(~mask,~cloud_mask))
    
    #cloud percentage w.r.t. to the unmasked area
    clouds= (N_total_pixels-N_valid_pixels)/(N_total_pixels)
    
    # get SCF of the partial area
    if clouds >= cloud_thres:
        sca = np.nan
        difference = np.nan
    else:
        sca = np.sum(valid_pixels)/N_valid_pixels
        difference = np.sum(abs(valid_pixels - valid_scf_vect))/N_valid_pixels
        
    return sca, difference




def reconstruct_HR(snowMap, current_date, df, mask, stack_HR, cloud_mask, 
                   scf_thres=5, sim_thres=5, occur_thres=10, cloud_thres = 0.1):
    """
    This function is used for reconstruct the pixels under a cloudy area
    based on the SCF calculation
    """
    valid_sca_vect = snowMap[np.logical_and(~mask,~cloud_mask)]
    sca_to_check = np.sum(valid_sca_vect)/np.sum(np.logical_and(~mask,~cloud_mask))
    
    sca_list = []
    cp_stack = []
    for i,date in enumerate(df.index):

        if date == current_date:
            continue
        
        sca_i, diff_i = partial_SCA(stack_HR[:,:,i],valid_sca_vect, mask, 
                                    cloud_mask, cloud_thres)
        
        sca_list.append(sca_i)
        
        c_scf = sca_to_check - scf_thres < sca_i < sca_to_check + scf_thres
        c_diff = diff_i < sim_thres
        if c_scf and c_diff:
    
            #calculate snow persistence under the cloud
            cp_stack.append(np.ma.array(stack_HR[:,:,i], mask=np.logical_or(~cloud_mask,
                                                       stack_HR[:,:,i]>100)))
    
    
    if len(cp_stack) <= occur_thres:
        cp_sca = np.zeros(shape=np.shape(snowMap), dtype=np.float32)
        cp_sca[:] = np.nan
    else:                
        cp_stack = np.ma.dstack(cp_stack)
        cp_sca = np.sum(cp_stack, axis = 2)/np.sum(~cp_stack.mask,axis=2)
    
    #RECONSTRUCTION
    reconstructed_HR = np.zeros(shape=np.shape(snowMap), dtype=np.float32)
    reconstructed_HR[:] =205

    reconstructed_HR[cp_sca == 100] = 100
    reconstructed_HR[cp_sca == 0] = 0

    del cp_stack
    del cp_sca
    gc.collect()
    
    return reconstructed_HR
            



                
                