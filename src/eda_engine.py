import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import scipy.stats as stats

def cramers_v(x, y):
    """
    Calculate Cramér's V statistic for categorical-categorical association.
    """
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    with np.errstate(divide='ignore', invalid='ignore'):
        phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
        rcorr = r - ((r-1)**2)/(n-1)
        kcorr = k - ((k-1)**2)/(n-1)
        return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

def get_numeric_correlation(df, numeric_cols, method='pearson'):
    if not numeric_cols:
        return pd.DataFrame()
    return df[numeric_cols].corr(method=method)

def get_categorical_correlation(df, categorical_cols):
    """
    Calculate Cramér's V for all pairs of categorical columns.
    Returns a DataFrame matrix.
    """
    if not categorical_cols:
        return pd.DataFrame()
    
    cols = categorical_cols
    n = len(cols)
    corr_matrix = pd.DataFrame(np.ones((n, n)), index=cols, columns=cols)
    
    for i in range(n):
        for j in range(i+1, n):
            val = cramers_v(df[cols[i]], df[cols[j]])
            corr_matrix.loc[cols[i], cols[j]] = val
            corr_matrix.loc[cols[j], cols[i]] = val
            
    return corr_matrix

def summarize_data(df, column_types):
    """
    Generates summary stats: Missing, Outliers (Z-score > 3 for numeric).
    """
    summary = []
    
    for col, dtype in column_types.items():
        missing = df[col].isnull().sum()
        missing_pct = (missing / len(df)) * 100
        
        outliers = 0
        if dtype == 'Numeric':
            # Z-score outlier detection
            data = df[col].dropna()
            if len(data) > 0:
                z_scores = np.abs(stats.zscore(data))
                outliers = np.sum(z_scores > 3)
        
        summary.append({
            'Column': col,
            'Type': dtype,
            'Missing': missing,
            'Missing (%)': round(missing_pct, 2),
            'Outliers (Z>3)': outliers if dtype == 'Numeric' else 'N/A'
        })
        
    return pd.DataFrame(summary)
