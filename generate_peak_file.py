#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 24 13:18:44 2026

@author: jennaeverard
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

MINERAL_PATTERN_PATH = 'mineral_reference_patterns/'
MINERAL_FOLDER_PATH = 'mineral_reference_peaks/'

files = os.listdir(MINERAL_PATTERN_PATH)

for file in files:
    name = (file.split('.'))[0]
    
    df = pd.read_csv(MINERAL_PATTERN_PATH + file, sep='\t', header=None)
    d_spacing = df[0]
    intensity = df[1]
    
    prominence = 0.005 
    distance = 1  
    
    intensity_relative = (intensity / np.max(intensity)) * 100
    
    peaks, properties = find_peaks(
        intensity,
        prominence=prominence*100,
        distance=distance
    )
    
    d_peaks = d_spacing[peaks]
    relative_peak_intensities = intensity_relative.iloc[peaks]
    
    new_df = pd.DataFrame({'d': d_peaks, 'I': relative_peak_intensities})
    new_df.to_csv(MINERAL_FOLDER_PATH + name + '.csv', index=False)

