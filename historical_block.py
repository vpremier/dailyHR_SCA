#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 18:25:58 2020

@author: vpremier
"""

import numpy as np
from joblib import Parallel, delayed
import gc

from downscaling import scf
from gapfilling import reconstruct_HR
from reconstruction_provenance import (
    HISTORICAL_HIGH_RESOLUTION_GAP_FILL,
    coarse_source_map,
)
from utils import *


def hist_rec(date, SCF_current, snowMap_current, df, df_HR_complete, 
             stack_HR_complete, mask, indices_HR, indices_LR, scf_range_dic, cp_dic, 
             occur_dic, pixel_ratio = 20, nv_thres = 40, SCF_rec=True, 
             cloud_rec_HR = True, cycle = True, rule0100 = True, codes = [205,210,255,254], 
             gf_thres = {'scf_thres':5, 'sim_thres':5, 'occur_thres':10,
                         'cloud_thres':0.1}, observed_scf_mask=None,
             interpolated_scf_mask=None, return_provenance=False):
    
    snowMap = snowMap_current.copy()
    scf_HR = SCF_current.copy()
    provenance = np.zeros(np.shape(snowMap), dtype=np.uint8)
    
    # get the indices of valid pixels
    i0, iend, j0, jend = indices_HR
    
    #mask DEM LR
    mask_LR = get_LR_mask(mask[j0:jend+1,i0:iend+1], pixel_ratio=pixel_ratio, 
                          nv_thres=nv_thres)
    
    scf_min = scf(snowMap, pixel_ratio=pixel_ratio, codes=codes, nv_thres=nv_thres,
                  scf_min = True) 
    scf_max = scf(snowMap, pixel_ratio=pixel_ratio, codes=codes, nv_thres=nv_thres,
                  scf_max = True) 
    
    HR_mask_rec = np.zeros((jend-j0+1,iend-i0+1), dtype=np.int16)
    

    while not (np.all(HR_mask_rec == 205) or np.all(HR_mask_rec == 255)):
                
        # -------- cloud reconstruction for HR and LR images ----------
        if cloud_rec_HR:
            print('SCA reconstruction')
            
            cloud_mask = snowMap==205              
            
            HR_mask_rec = reconstruct_HR(snowMap, date, df_HR_complete, 
                                         mask[j0:jend+1,i0:iend+1], 
                                         stack_HR_complete, cloud_mask,
                                         scf_thres = gf_thres['scf_thres'], 
                                         sim_thres = gf_thres['sim_thres'], 
                                         occur_thres = gf_thres['occur_thres'],
                                         cloud_thres = gf_thres['cloud_thres'])

            historical_fill = np.logical_and(
                cloud_mask,
                np.logical_and(HR_mask_rec >= 0, HR_mask_rec <= 100),
            )
            snowMap[cloud_mask] = HR_mask_rec[cloud_mask]           
            provenance[
                historical_fill
            ] = HISTORICAL_HIGH_RESOLUTION_GAP_FILL
            
            scf_min = scf(snowMap, pixel_ratio = pixel_ratio, codes = codes, 
                          nv_thres = nv_thres, scf_min = True) 
            scf_max = scf(snowMap, pixel_ratio = pixel_ratio, codes = codes, 
                          nv_thres = nv_thres, scf_max = True) 
            scf_HR[scf_HR == 255] = scf(snowMap, pixel_ratio = pixel_ratio, 
                                       nv_thres = nv_thres)[scf_HR == 255] 
      
        else:
            
            HR_mask_rec[:] = 255
            
        if SCF_rec:
            
            # ------------------load LR scene----------------------------
            paths = df.loc[date, df.filter(like="LR_fileName").columns.tolist()]
            valid_paths = paths[paths != 'M'].tolist()

            # Load valid images or create an empty dataset
            # soglia??
            if paths.ne('M').any():
                scf_LR = compare_snowMaps(valid_paths, indices_LR, binary=False)
            else:
                scf_LR = scf_HR
                
            
            # from LR to HR   
            reconstructed_HR = np.zeros(shape=np.shape(snowMap), 
                                                dtype=np.int16)
            reconstructed_HR[:] = 255
        
            # 1st correction: for pure pixel compare with HR if exists 
            # and keep HR SCF it
            scf_LR[scf_HR != 255] = scf_HR[scf_HR != 255]            
            
            # 2nd correction for mixed pixel:verify that SCF modis 
            # is between scf min and scf max   
            scf_min = scf(snowMap, pixel_ratio = pixel_ratio, codes = codes, 
                          nv_thres = nv_thres, scf_min = True) 
            scf_max = scf(snowMap, pixel_ratio = pixel_ratio, codes = codes, 
                          nv_thres = nv_thres, scf_max = True) 
    
            valid_mask = np.logical_and(scf_LR>=0,scf_LR<=100)
   
            c_min = np.logical_and(np.less(scf_LR,scf_min),valid_mask)  
            c_max = np.logical_and(np.greater(scf_LR,scf_max),valid_mask)
            
            scf_LR[c_min] = scf_min[c_min]
            scf_LR[c_max] = scf_max[c_max]
    
            # transfer info to HR
            LR2HR = scf_LR.repeat(pixel_ratio, axis=0).repeat(pixel_ratio,
                                      axis=1) 

            # Track the source of the coarse constraint separately from the
            # reconstruction stage. A valid MODIS observation is code 2, a
            # temporally interpolated MODIS value is code 3, and a coarse
            # constraint derived only from the historical HR reconstruction is
            # code 5.
            coarse_source = coarse_source_map(
                np.shape(scf_LR),
                observed_scf_mask,
                interpolated_scf_mask,
            )
            source_LR2HR = coarse_source.repeat(
                pixel_ratio, axis=0
            ).repeat(pixel_ratio, axis=1)
                        
            if rule0100:
                #transfer values 100 and 0
                reconstructed_HR[LR2HR == 100] = 100
                reconstructed_HR[LR2HR == 0] = 0
        
            for key in scf_range_dic:
                # get the information about SCF variability
                cp_scf = cp_dic[key]            
                
                if key=='0_20':
                    c1 = np.logical_and( LR2HR >= scf_range_dic[key][0], 
                                    LR2HR <= scf_range_dic[key][1])
                else:
                        
                # logical conditions
                    c1 = np.logical_and( LR2HR > scf_range_dic[key][0], 
                                        LR2HR <= scf_range_dic[key][1])
                c2 = reconstructed_HR == 255
                c3 = np.logical_or(cp_scf == 0, cp_scf == 1)
                c4 = np.greater(occur_dic[key],10)
                c4 = c4.repeat(pixel_ratio, axis=0).repeat(pixel_ratio, axis=1) 
                c5 = snowMap > 100
                condition = np.logical_and.reduce((c1,c2,c3,c4,c5))
                reconstructed_HR[condition] = cp_scf[condition]*100  
                
                cp_scf = None
            
            # replace pixels LR only : update the 2 stacks
            downscaled = reconstructed_HR != 255
            snowMap[downscaled] = reconstructed_HR[downscaled]
            provenance[downscaled] = source_LR2HR[downscaled]
            scf_LR[mask_LR] = 255
            scf_HR  = scf_LR
            
            reconstructed_HR = None
            
            snowMap = mask_nv(snowMap, mask[j0:jend+1,i0:iend+1], codes=codes)

            SCF_rec = False
        
        if not cycle:          
            HR_mask_rec[:] = 255
     
    
    result = (snowMap, scf_HR, scf_min, scf_max)
    if return_provenance:
        return (*result, provenance)
    return result



def run_hist_block(df, df_HR_complete, stack_HR, stack_SCF, stack_HR_complete,
                   mask, indices_HR, indices_LR, scf_range_dic, CP_scf_dic, occur_dic, pixel_ratio=20, 
                   nv_thres=40, downscaling_flag=True, gapfilling_flag=True, rule0100=False,
                   gf_thres = {'scf_thres':5, 'sim_thres':5, 'occur_thres':10, 'cloud_thres':0.1},
                   flag = '', codes = [205,210,255,254], N_proc=-1,
                   observed_scf_mask=None, interpolated_scf_mask=None,
                   return_provenance=False):

    # get the indices of valid pixels
    i0, iend, j0, jend = indices_HR
    
    mask_LR = get_LR_mask(mask[j0:jend+1,i0:iend+1], pixel_ratio=pixel_ratio, nv_thres=nv_thres)

    if observed_scf_mask is not None and np.shape(observed_scf_mask) != np.shape(stack_SCF):
        raise ValueError("observed_scf_mask must match stack_SCF")
    if (
        interpolated_scf_mask is not None
        and np.shape(interpolated_scf_mask) != np.shape(stack_SCF)
    ):
        raise ValueError("interpolated_scf_mask must match stack_SCF")
    
    def load_date(i):
        date = df.index[i]
        print ('\nElaborating date: ' + str(date.date()))
        
        #iteratively repeat the historical block
        snowMap, SCFMap, SCF_min, SCF_max, provenance = \
            hist_rec(date, stack_SCF[:,:,i], stack_HR[:,:,i], df, 
                     df_HR_complete, stack_HR_complete, mask, indices_HR, indices_LR, scf_range_dic,
                     CP_scf_dic, occur_dic, pixel_ratio=pixel_ratio, nv_thres = nv_thres,
                     SCF_rec = downscaling_flag, cloud_rec_HR = gapfilling_flag,
                     rule0100 = rule0100, codes = codes, gf_thres = gf_thres,
                     observed_scf_mask=(
                         observed_scf_mask[:, :, i]
                         if observed_scf_mask is not None else None
                     ),
                     interpolated_scf_mask=(
                         interpolated_scf_mask[:, :, i]
                         if interpolated_scf_mask is not None else None
                     ),
                     return_provenance=True)
        
        
        valid_HR = np.shape(snowMap)[0]*np.shape(snowMap)[1]-\
                                (np.sum(snowMap==205)+np.sum(snowMap==255))
        cloud_perc = np.sum(snowMap==205)*100/((np.shape(snowMap)[0]*np.shape(snowMap)[1])-\
                            np.sum(mask[j0:jend+1,i0:iend+1]))                
        sca = np.sum(snowMap==100)*100/((np.shape(snowMap)[0]*np.shape(snowMap)[1]) - \
                            np.sum(mask[j0:jend+1,i0:iend+1]))
        cloud_perc_LR = np.sum(SCFMap==205)*100/((np.shape(SCFMap)[0]*np.shape(SCFMap)[1]) -\
                                np.sum(mask_LR)) 
        valid_mask = np.logical_and.reduce((~mask_LR, SCFMap>=0, SCFMap <=100))
        sca_LR = (np.sum(SCFMap[valid_mask]))/((np.shape(SCFMap)[0]*np.shape(SCFMap)[1]) -\
                                np.sum(mask_LR)) 
        
        return (snowMap, SCFMap, SCF_min, SCF_max, cloud_perc, sca,
                valid_HR, cloud_perc_LR, sca_LR, provenance)
    
    # run in parallel
    (snowMap, SCFMap, SCF_min, SCF_max, cloud_perc, sca, valid_HR,
     cloud_perc_LR, sca_LR, provenance) = \
        zip(*Parallel(n_jobs=N_proc)(delayed(load_date)(i) for i in range(len(df)))) 
        
    # daily stacks
    stack_HR = np.moveaxis(np.array(snowMap),0,-1)
    del snowMap
    stack_SCF = np.moveaxis(np.array(SCFMap),0,-1)   
    del SCFMap
    stack_SCF_min = np.moveaxis(np.array(SCF_min),0,-1)
    del SCF_min
    stack_SCF_max = np.moveaxis(np.array(SCF_max),0,-1)
    del SCF_max
    provenance = np.moveaxis(np.array(provenance), 0, -1)
        
    df['valid HR ' + flag] = np.array(valid_HR)
    df['Cloud '+ flag] = np.array(cloud_perc)
    df['SCA '+ flag] = np.array(sca)
    df['Cloud LR '+ flag] = np.array(cloud_perc_LR)
    df['SCA LR '+ flag] = np.array(sca_LR)
    
    gc.collect()
    
    result = (stack_HR, stack_SCF, stack_SCF_min, stack_SCF_max, df)
    if return_provenance:
        return (*result, provenance)
    return result
