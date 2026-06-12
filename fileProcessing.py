#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 12 13:03:17 2026

@author: shivangayathri
"""

from pathlib import Path
from typing import Dict
import pandas as pd

# 1. Setup paths (from your snippet)
CWD = Path.cwd()
DATA_DIR = CWD / "data_567features"

WINDOW_FILES: Dict[str, Path] = {
    "30s":  "data_567features/data_30secs.xlsx",
    "1min": "data_567features/data_1min.xlsx",
    "2min": "data_567features/data_2mins.xlsx",
    "3min": "data_567features/data_3mins.xlsx",
    "4min": "data_567features/data_4mins.xlsx",
    "5min": "data_567features/data_5mins.xlsx"
}

# 2. Define where you want to save the processed/output CSVs
# (Change "output_results" to whatever folder name you prefer)
OUTPUT_DIR = CWD / "output_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True) 

# 3. Loop through the files, read them, and save them
for window_name, file_path in WINDOW_FILES.items():
        # Read the CSV file
        df = pd.read_excel(file_path)
        
        # --- DO ANY DATA PROCESSING OR ANALYSIS HERE If needed ---
        # e.g., df_clean = df.dropna()
        
        # Define the new output path
        output_file_path = OUTPUT_DIR / f"data_{window_name}.csv"
        
        # Save the DataFrame as a new CSV file
        # index=False prevents pandas from writing a nameless row-index column
        df.to_csv(output_file_path, index=False)
        print(f"Successfully saved to: {output_file_path}\n")
        
print("All available files have been processed and saved!")