import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, accuracy_score, r2_score
from matplotlib import pyplot as plt

from sklearn.preprocessing import OrdinalEncoder

def compare_impute(original_data, imputed_data, na_mask, categorical_cols=None):
    """
    Compare the original data with the imputed data using appropriate metrics.

    Parameters:
    - original_data: The original DataFrame with missing values.
    - imputed_data: The DataFrame after imputation.
    - na_mask: A boolean mask indicating where the missing values were in the original data.
    - categorical_cols: List of categorical column names (if any).

    Returns:
    - A dictionary containing the evaluation metrics for numerical and categorical columns.
    """
    results = {}
    original_data = original_data.copy()
    imputed_data = imputed_data.copy()
    # Evaluate numerical columns
    if categorical_cols is None:
        categorical_cols = []
    
    numerical_cols = [col for col in original_data.columns if col not in categorical_cols]
    
    for col in numerical_cols:
        if col in original_data.columns and na_mask[col].any():
            mse = mean_squared_error(original_data.loc[na_mask[col], col], imputed_data.loc[na_mask[col], col])
            r2 = r2_score(original_data.loc[na_mask[col], col], imputed_data.loc[na_mask[col], col])
            results[col] =  r2 

    # Evaluate categorical columns
    for col in categorical_cols:
        if col in original_data.columns and na_mask[col].any():
            oe = OrdinalEncoder()
            
            original_data.loc[:, col] = oe.fit_transform(original_data[[col]]).ravel()
            imputed_data.loc[:, col] = oe.transform(imputed_data[[col]]).ravel()
            accuracy = accuracy_score(original_data.loc[na_mask[col], col], imputed_data.loc[na_mask[col], col])
            results[col] =  accuracy

    return results

def mean_col_imputation(data, categorical_cols=None):
    """
    Impute missing values in the DataFrame using mean for numerical columns and mode for categorical columns.

    Parameters:
    - data: The DataFrame with missing values.
    - categorical_cols: List of categorical column names (if any).

    Returns:
    - A DataFrame with imputed values.
    """
    imputed_data = data.copy()

    if categorical_cols is None:
        categorical_cols = []
    
    numerical_cols = [col for col in data.columns if col not in categorical_cols]

    # Impute numerical columns with mean
    for col in numerical_cols:
        if col in data.columns:

            mean_value = data[col].mean()
            imputed_data[col] = imputed_data[col].fillna(mean_value)

    # Impute categorical columns with mode
    for col in categorical_cols:
        if col in data.columns:
            mode_value = data[col].mode()[0]
            imputed_data[col] = imputed_data[col].fillna(mode_value)

    return imputed_data

