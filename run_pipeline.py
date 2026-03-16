# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 13:20:16 2026

@author: kovtuno
"""

import os
from functions import (
    load_power_insolation,
    extract_features,
    merge_features,
    compute_coupling_index,
    compute_lagged_coupling_index
)

ROOT_PATH = "C:/Users/kovtuno/OBF-Psychiatric Dataset"
DEST_PATH = "C:/Users/kovtuno/OBF-Psychiatric Dataset/processed/"
POWER_CSV = "C:/Users/kovtuno/OBF-Psychiatric Dataset/POWER_Point_Daily_20020101_20070101_060d39N_005d33E_LST.csv"

os.makedirs(DEST_PATH, exist_ok=True)


insolation_df = load_power_insolation(POWER_CSV)

extract_features(ROOT_PATH, DEST_PATH, insolation_df, "control")
extract_features(ROOT_PATH, DEST_PATH, insolation_df, "depression")
extract_features(ROOT_PATH, DEST_PATH, insolation_df, "schizophrenia")


features = merge_features(DEST_PATH)

coupling_df = compute_coupling_index(
    features,
    activity_col="mean",
    insolation_col="insolation",
    min_days=3
)
coupling_df.to_csv(os.path.join(DEST_PATH, "coupling_index.csv"), index=False)
print("Saved: coupling_index.csv")

lagged_df = compute_lagged_coupling_index(
    features,
    activity_col="mean",
    insolation_col="insolation",
    min_days=4
)
lagged_df.to_csv(os.path.join(DEST_PATH, "lagged_coupling_index.csv"), index=False)
print("Saved: lagged_coupling_index.csv")