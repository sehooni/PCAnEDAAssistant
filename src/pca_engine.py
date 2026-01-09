import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def run_pca_analysis(df, numeric_cols, n_components=3):
    """
    Runs PCA on the selected numeric columns.
    Performs standard scaling.
    Imputes missing values with Mean (MVP approach).
    """
    if len(numeric_cols) < 2:
        return None, "Not enough numeric columns for PCA."

    data = df[numeric_cols]
    
    # 1. Impute
    imputer = SimpleImputer(strategy='mean')
    data_imputed = imputer.fit_transform(data)
    
    # 2. Scale
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_imputed)
    
    # 3. PCA
    # Limit components to min(n_features, n_samples, n_req)
    n_features = len(numeric_cols)
    actual_n = min(n_components, n_features)
    
    pca = PCA(n_components=actual_n)
    transformed_data = pca.fit_transform(data_scaled)
    
    # Pack results
    results = {
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'cumulative_variance': np.cumsum(pca.explained_variance_ratio_),
        'loadings': pd.DataFrame(
            pca.components_.T, 
            columns=[f'PC{i+1}' for i in range(actual_n)],
            index=numeric_cols
        ),
        'transformed_data': pd.DataFrame(
            transformed_data,
            columns=[f'PC{i+1}' for i in range(actual_n)],
            index=df.index
        ),
        'n_components': actual_n
    }
    
    return results, None
