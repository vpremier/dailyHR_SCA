#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 12:07:20 2025

@author: vpremier
"""
import geopandas as gpd
import os
from setup_mendoza import *
import subprocess

gdf = gpd.read_file(shp_path)

setup_path = r'./setup_mendoza.py'
script_to_run = r'./reconstruction_complete.py'


main_outfld = r'/mnt/CEPH_PROJECTS/SNOWCOP/SWE_Eurac/Mendoza/SCA/'
years = [f"hy{str(year)[-2:]}{str(year + 1)[-2:]}" for year in range(2013, 2023)]
# years = ['hy1314']

for year in years:
    for index, row in gdf.iterrows():
        subbasin = row["geometry"].wkt  # Convert geometry to WKT format

        # Set environment variable
        env = os.environ.copy()
        env["SUBBASIN_WKT"] = subbasin
        
        sub_name = row['NOM_SSUBC'].replace(' ', '_')
        
        if os.path.exists(main_outfld +os.sep +sub_name + os.sep + 'Mendoza_' + year + '.nc'):
            print('File already exists!')
            continue

            
        
        subfolder = main_outfld + os.sep + sub_name
        
        print(subfolder)
        os.makedirs(subfolder, exist_ok=True)
        
        with open(setup_path) as f:
            content = f.readlines()
                
        # change the subfolder
        with open(setup_path, 'w') as f:
            for line in content:
                if line.startswith('outfld'):
                    f.write("outfld = '%s'\n" % subfolder)
                elif line.startswith('hy_xxxx'):
                    f.write("hy_xxxx = '%s' \n" % year)
                else:
                  f.write(line)
                      
        # Run the other script
        subprocess.run(["python", script_to_run], env=env)
    
        
    
    
              
    