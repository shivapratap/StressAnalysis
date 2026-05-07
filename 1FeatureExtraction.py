#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 10:06:22 2026

@author: shivangayathri
"""

import pandas as pd
import numpy as np

# -----------------------------
# 1. Load the dataset
# -----------------------------

PATH = "/Users/shivangayathri/Library/CloudStorage/OneDrive-Amritauniversity/MyStudents/Gowtham/Working/Data/"

file_name = "data_4mins.xlsx"  # update if needed

file_path = PATH + file_name
df = pd.read_excel(file_path)

print("Shape of dataset:", df.shape)
#print("\nColumns:\n", df.columns.tolist())

# -----------------------------
# 2. Basic sanity checks
# -----------------------------
print("\nMissing values per column:\n", df.isnull().sum().sort_values(ascending=False).head(10))

# Check label distribution
print("\nStress Stage distribution:\n", df['Stress Stage'].value_counts())

# -----------------------------
# 3. Separate identifiers and features
# -----------------------------
id_cols = ['Subject', 'Stress Stage']

X = df.drop(columns=id_cols)
y = df['Stress Stage']
subjects = df['Subject']

print("\nInitial feature count:", X.shape[1])

# -----------------------------
# 4. Handle missing values
# -----------------------------
# Option 1: Drop columns with too many missing values (>30%)
missing_threshold = 0.3
missing_fraction = X.isnull().mean()
cols_to_drop = missing_fraction[missing_fraction > missing_threshold].index

X = X.drop(columns=cols_to_drop)
print(f"Dropped {len(cols_to_drop)} columns due to missing values")

# Option 2: Impute remaining missing values (median is robust)
# X = X.fillna(X.median())

# -----------------------------
# 5. Remove zero-variance features
# -----------------------------
# Remove zero-variance features
variance = X.var()
zero_var_cols = variance[variance == 0].index
X = X.drop(columns=zero_var_cols)
print(f"Removed {len(zero_var_cols)} zero-variance features")

# Recompute variance AFTER removal
variance = X.var()

# Remove near-zero variance features
nzv_threshold = 1e-5
nzv_cols = variance[variance < nzv_threshold].index
X = X.drop(columns=nzv_cols)
print(f"Removed {len(nzv_cols)} near-zero variance features")

# -----------------------------
# 7. Optional: Remove highly correlated features
# -----------------------------
corr_matrix = X.corr().abs()
upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

corr_threshold = 0.95
high_corr_cols = [col for col in upper_triangle.columns if any(upper_triangle[col] > corr_threshold)]

X = X.drop(columns=high_corr_cols)
print(f"Removed {len(high_corr_cols)} highly correlated features")

# -----------------------------
# 8. Final dataset
# -----------------------------
print("\nFinal feature count:", X.shape[1])
print("Final dataset shape:", X.shape)

# Keep everything aligned
clean_df = pd.concat([subjects, y, X], axis=1)

clean_df.to_csv('clean_df_4mins.csv', index=False)




