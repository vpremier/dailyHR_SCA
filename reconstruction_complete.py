# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 10:00:46 2020

@author: VPremier
"""

import os
import sys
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

#%%

"""
Define all the variables and paths
"""

from setup_dischma import *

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


mask, glacier, water, mask_LR, info = load_mask(dem_path, pixel_ratio=pixel_ratio)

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

# save intermediate pickle
if outformat=='pickle':
    with open(final_ts, 'wb') as file:
        pickle.dump(stack_HR, file)
        
elif outformat =='nc':
    save_nc(final_ts, stack_HR, info_new, df, 'SCA', 'percentage', scale=1, 
            dtype = 'int32', complevel = 9)


   
# save figure 
plt.rcParams.update({'font.size':16})
f = plt.figure(figsize=(20,10))
ax1 = f.add_subplot(211) 
ax1.set_title('SCA HR initial and final')
df['SCA final'].plot(label='final SCA')
df['sca_HR'][df['valid HR']!=0].plot(style='o', markersize=3)
plt.errorbar(df.index[df['valid HR']!=0],df.sca_HR[df['valid HR']!=0], 
             yerr=[np.zeros(len(df.cloud_perc_HR[df['valid HR']!=0])), df.cloud_perc_HR[df['valid HR']!=0]],
             linestyle='None', color='y', label= 'Cloud')
ax1.set_xticks([],minor=True)
plt.ylabel('SCA [%]')

ax2 = f.add_subplot(212, sharex=ax1)
ax2.set_title('SCA LR initial and final ')
ax2.plot(df.index,df['SCA final'],label='final SCA')
ax2.plot(df.index,df['sca_LR'],'o', markersize=3, label='SCA$_{LR}$')
plt.errorbar(df.index[df['cloud_perc_LR']!=100],df['sca_LR'][df['cloud_perc_LR']!=100], 
             yerr=[np.zeros(len(df['cloud_perc_LR'][df['cloud_perc_LR']!=100])), 
                   df['cloud_perc_LR'][df['cloud_perc_LR']!=100]],
             linestyle='None', color='y', label= 'Cloud')
plt.ylabel('SCA [%]')
ax1.set_xticks([],minor=True)


# Set the locator
locator = mdates.MonthLocator()  # every month
# Specify the format - %b gives us Jan, Feb...
fmt = mdates.DateFormatter('%b')

X = plt.gca().xaxis
X.set_major_locator(locator)
# Specify formatter
X.set_major_formatter(fmt)

f.savefig(outfld + os.sep + 'SCA_initial_final_' + hy_xxxx + '.png')


plt.rcParams.update({'font.size':16})
f = plt.figure(figsize=(20,10))
ax1 = f.add_subplot(211) 
ax1.set_title('SCA HR after second historical block and final')
df['SCA final'].plot(label='final SCA')
df['SCA hist 2'][df['valid HR hist 2']!=0].plot(style='o', markersize=3)
plt.errorbar(df.index[df['valid HR hist 2']!=0],df['SCA hist 2'][df['valid HR hist 2']!=0], 
             yerr=[np.zeros(len(df['Cloud hist 2'][df['valid HR hist 2']!=0])), 
                   df['Cloud hist 2'][df['valid HR hist 2']!=0]],
             linestyle='None', color='y', label= 'Cloud')
ax1.set_xticks([],minor=True)
plt.ylabel('SCA [%]')

ax2.set_title('SCA LR after second historical block and final ')
ax2 = f.add_subplot(212, sharex=ax1)
ax2.plot(df.index,df['SCA final'],label='final SCA')
ax2.plot(df.index,df['SCA LR hist 2'],'o', markersize=3, label='SCA$_{LR}$')
plt.errorbar(df.index[df['Cloud LR hist 2']!=100],df['SCA LR hist 2'][df['Cloud LR hist 2']!=100], 
             yerr=[np.zeros(len(df['Cloud LR hist 2'][df['Cloud LR hist 2']!=100])), 
                   df['Cloud LR hist 2'][df['Cloud LR hist 2']!=100]],
             linestyle='None', color='y', label= 'Cloud')
plt.ylabel('SCA [%]')
ax1.set_xticks([],minor=True)

X = plt.gca().xaxis
X.set_major_locator(locator)
# Specify formatter
X.set_major_formatter(fmt)

f.savefig(outfld + os.sep + 'SCA_intermediate_final_' + hy_xxxx + '.png')


