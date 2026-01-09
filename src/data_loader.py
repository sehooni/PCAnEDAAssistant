import pandas as pd
import numpy as np
from io import StringIO
import warnings

def load_csv(file) -> pd.DataFrame:
    """
    Load CSV from a file-like object, handling common encoding errors.
    """
    try:
        df = pd.read_csv(file)
        return df
    except UnicodeDecodeError:
        # Try CP949 (Common in Korea) or Latin1
        file.seek(0)
        try:
            return pd.read_csv(file, encoding='cp949')
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding='latin1')

def infer_column_types(df: pd.DataFrame):
    """
    Infers column types: Numeric, Categorical, Datetime, ID, Text (exclude).
    Returns a dictionary of col -> type.
    """
    types = {}
    
    for col in df.columns:
        # 1. ID Check: Unique and count equals length (and len > 10 to avoid small categorical)
        if df[col].nunique() == len(df) and len(df) > 50:
             # Heuristic: If it looks like an ID (int or strict string pattern)
             # For now, treat highly unique strings as potential IDs or Text
             # We'll default to 'ID' if it's the first column or explicitly named 'id'
             if 'id' in col.lower() or col.lower() == 'index':
                 types[col] = 'ID'
                 continue

        # 2. Datetime Check
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            types[col] = 'Datetime'
            continue
        
        # Try converting object to datetime if it looks like one
        if df[col].dtype == 'object':
            try:
                # Sample check to avoid expensive parsing on non-dates
                sample = df[col].dropna().iloc[:10]
                if len(sample) > 0:
                     pd.to_datetime(sample, errors='raise')
                     # If successful, verified
                     types[col] = 'Datetime'
                     # Actual conversion happens later or assumed handled
                     continue
            except (ValueError, TypeError):
                pass

        # 3. Numeric Check
        if pd.api.types.is_numeric_dtype(df[col]):
            # Check if it's actually categorical (low cardinality integers)
            if df[col].nunique() < 20 and df[col].nunique() < len(df) * 0.05:
                types[col] = 'Categorical'
            else:
                types[col] = 'Numeric'
            continue

        # 4. Categorical / Text Check
        # If number of unique values is relatively low -> Categorical
        if df[col].nunique() < 100 or df[col].nunique() < len(df) * 0.2:
             types[col] = 'Categorical'
        else:
             types[col] = 'Text (Excluded)'
             
    return types

def parse_datetime_cols(df, types):
    """
    Actually convert datetime columns.
    """
    for col, t in types.items():
        if t == 'Datetime':
            df[col] = pd.to_datetime(df[col], errors='coerce')
    return df
