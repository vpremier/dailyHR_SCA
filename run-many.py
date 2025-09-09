#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 21 12:55:23 2023

@author: vpremier
"""

import subprocess
import time

time.sleep(60*60*2)


windows = [1]
seasons = [ '1819','1920', '2021', '2122', '2223']

setup_path = r'/home/vpremier/Documents/git/workflow_swe/03_daily_sca/setup.py'
script_to_run = r'/home/vpremier/Documents/git/workflow_swe/03_daily_sca/reconstruction_complete.py'
for season in seasons:
    hy_xxxx = 'hy' + season
    
    for window in windows:
        
        with open(setup_path) as f:
            content = f.readlines()
            
        with open(setup_path, 'w') as f:
            for line in content:
                if line.startswith('hy_xxxx'):
                    f.write("hy_xxxx = 'hy%s'\n" % season)
                elif line.startswith('window'):
                    f.write("window = %i \n" % window)
                else:
                  f.write(line)


    
        # Run the other script
        subprocess.run(["python", script_to_run])