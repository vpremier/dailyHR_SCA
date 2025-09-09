#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  8 09:31:31 2021

@author: vpremier
"""
import os
import glob
from pygam import s, l


catchment = 'Maipo'
# dates range
hy_xxxx = 'hy2223' 


date_start = f"20{hy_xxxx[2:4]}-04-01"
date_end = f"20{hy_xxxx[4:6]}-03-31"


# Path to the main directory with the classified images (binary or scf maps)
# add as many directories as you need 
Sentinel2_dir = r'/mnt/CEPH_PROJECTS/PROSNOW/MRI_Andes/Sentinel2/Maipo/merged'    
Sentinel2_list = glob.glob(Sentinel2_dir + os.sep + 'S2[AB]*/Riccardo_04-02-2025/*_SnowFLAKES.tif')

Landsat7_dir = r'/mnt/CEPH_PROJECTS/PROSNOW/MRI_Andes/Landsat_Maipo/Landsat-7'  
Landsat7_list = glob.glob(Landsat7_dir + os.sep + 'L*/Riccardo_04-02-2025/*_SnowFLAKES.tif')

Landsat8_dir = r'/mnt/CEPH_PROJECTS/PROSNOW/MRI_Andes/Landsat_Maipo/Landsat-8'  
Landsat8_list = glob.glob(Landsat8_dir + os.sep + 'L*/Riccardo_04-02-2025/*_SnowFLAKES.tif')

Landsat9_dir = r'/mnt/CEPH_PROJECTS/PROSNOW/MRI_Andes/Landsat_Maipo/Landsat-9'  
Landsat9_list = glob.glob(Landsat9_dir + os.sep + 'L*/Riccardo_04-02-2025/*_SnowFLAKES.tif')

HR_list = [Sentinel2_list, Landsat7_list, Landsat8_list, Landsat9_list]


# Path to the main directory with the MODIS data (scf maps)
# and corresponding file list
LR_dir = r'/mnt/CEPH_PROJECTS/PROSNOW/MOD10A1v61/Reprojected_Maipo'
LR_list = glob.glob(LR_dir + os.sep  + 'MOD10*.tif')

#out folder 
outfld = '/mnt/CEPH_PROJECTS/SNOWCOP/SWE_Eurac/Maipo/SCA//Rio_Maipo_bajo_junta_Rio_Negro'

# Path of the DEM
dem_path = '/mnt/CEPH_PROJECTS/PROSNOW/MRI_Andes/Sentinel2/Maipo/merged/00_Ancillary_Folder/Maipo_dem.tif'

shp_path = r'/mnt/CEPH_PROJECTS/SNOWCOP/AOI/Maipo_subbasins/Maipo-sub.shp'


# N row LR/N row HR for each pixel
pixel_ratio=10


#output format: pickle or nc
outformat = 'nc'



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


# Insert here the dates you want to exclude if used as validation dates
validation_dates = []
# If this flag is set to True, also the LR image is excluded from the dataset 
exclude_LR = False

# Flag to switch on the gapfilling part
gapfilling_flag = True

# Flag to switch on the dowscaling and parameters used
downscaling_flag = True
delta = 10
epsilon = 10
nv_thres = 40 #number of max HR pixels that can be classified as no valid to get a valid scf
rule0100 = True

#scf theshold to consider for a HR pixel when it is converted to binary
snow_thres = 15

# maximum % of cloud to consider an image for the training selection
cloud_thres_train = 20


N_proc = -1

# non-valid codes
CODES=[200,205,210,215,255,254]

# parameteres for the gapfilling
gf_thres = {'scf_thres':5, 'sim_thres':5, 'occur_thres':10, 'cloud_thres':0.1}

#parameters for the GAM
nsamples = 1000
nclusters = 5
features = ['SCA','elevation', 'slope','N_S_aspect','E_W_aspect','ndsi_before','ndsi_after','CP']
terms = l(0)+s(1)+ s(2) + s(3)+s(4) + s(5) + s(6) + l(7)   
lam_par={'lam_min':1e-2, 'lam_max': 1e4, 'n':100}
OW = False