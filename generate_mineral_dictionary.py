#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 18:44:24 2026

@author: jennaeverard
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

MINERAL_FOLDER_PATH = 'minerals/'
DATABASE = defaultdict(list)
PRECISION = 5
MIN_INTENSITY = 5

files = os.listdir(MINERAL_FOLDER_PATH)
for file in files:
    mineral_name = (file.split('_'))[0]
    data = pd.read_csv(MINERAL_FOLDER_PATH + file)
    d = data['d']
    I = data['I']
    for i in range(0, len(d)):
        d_value = round(float(d[i]), PRECISION)
        
        if float(I[i]) >= MIN_INTENSITY:
        
            entry = {
                "mineral": mineral_name,
                "relative_intensity": float(I[i])
            }
            DATABASE[d_value].append(entry)
        
dictionary = dict(DATABASE)
with open("mineral_dict.json", "w") as file:
    json.dump(dictionary, file, indent = 4)


