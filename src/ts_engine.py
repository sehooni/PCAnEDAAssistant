import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def generate_date_features(df, time_col):
    """
    Extracts Month, Day, Weekday, Is_Weekend from a Datetime column.
    """
    if time_col not in df.columns:
        return df, []
    
    df_ts = df.copy()
    # Ensure datetime
    if not pd.api.types.is_datetime64_any_dtype(df_ts[time_col]):
        try:
            df_ts[time_col] = pd.to_datetime(df_ts[time_col])
        except:
            return df, []

    new_feats = []
    
    # Extract
    df_ts[f'{time_col}_month'] = df_ts[time_col].dt.month
    df_ts[f'{time_col}_day'] = df_ts[time_col].dt.day
    df_ts[f'{time_col}_weekday'] = df_ts[time_col].dt.weekday
    df_ts[f'{time_col}_is_weekend'] = df_ts[time_col].dt.weekday.isin([5, 6]).astype(int)
    
    new_feats.extend([f'{time_col}_month', f'{time_col}_day', f'{time_col}_weekday', f'{time_col}_is_weekend'])
    
    return df_ts, new_feats

def generate_lag_rolling(df, target_col, time_col, lags=[1, 7, 30], windows=[7, 30]):
    """
    Generates Lag and Rolling Mean/Std features for a specific target.
    Requires dataframe to be sorted by time.
    """
    if target_col not in df.columns or time_col not in df.columns:
        return df, []
        
    df_ts = df.sort_values(time_col).copy()
    n_rows = len(df_ts)
    new_feats = []
    
    # Dynamic Lag/Window Cap (Keep only those smaller than data size)
    safe_lags = [l for l in lags if l < n_rows]
    safe_windows = [w for w in windows if w < n_rows]
    
    if not safe_lags and n_rows > 1: safe_lags = [1]
    
    # Lags
    for lag in safe_lags:
        col_name = f'{target_col}_lag_{lag}'
        df_ts[col_name] = df_ts[target_col].shift(lag)
        new_feats.append(col_name)
        
    # Rolling (Shift first to avoid leakage in current step prediction tasks)
    for w in safe_windows:
        # Rolling Mean
        col_mean = f'{target_col}_roll_mean_{w}'
        # shift(1) means we use PAST data to calc mean for current row
        df_ts[col_mean] = df_ts[target_col].shift(1).rolling(window=w).mean()
        new_feats.append(col_mean)
        
        # Rolling Std
        col_std = f'{target_col}_roll_std_{w}'
        df_ts[col_std] = df_ts[target_col].shift(1).rolling(window=w).std()
        new_feats.append(col_std)
        
    return df_ts, new_feats

def analyze_drift(df, time_col, target_col, window=30):
    """
    Returns a Plotly Figure showing the Value vs Rolling Mean over time.
    Good for detecting distributional drift.
    """
    if time_col not in df.columns or target_col not in df.columns:
        return None

    df_sorted = df.sort_values(time_col)
    
    # Rolling stats for visualization
    roll_mean = df_sorted[target_col].rolling(window=window).mean()
    roll_std = df_sorted[target_col].rolling(window=window).std()
    
    fig = go.Figure()
    
    # Raw Data (dimmed)
    fig.add_trace(go.Scatter(
        x=df_sorted[time_col], 
        y=df_sorted[target_col], 
        mode='lines', 
        name='Raw Value', 
        line=dict(color='rgba(255,255,255,0.2)')))
        
    # Trend
    fig.add_trace(go.Scatter(
        x=df_sorted[time_col], 
        y=roll_mean, 
        mode='lines', 
        name=f'{window}-Step Trend', 
        line=dict(color='#38bdf8', width=2)))
        
    # Bands
    fig.add_trace(go.Scatter(
        x=df_sorted[time_col], 
        y=roll_mean + 2*roll_std, 
        mode='lines', 
        name='Upper Bound (2σ)', 
        line=dict(width=0), 
        showlegend=False))
        
    fig.add_trace(go.Scatter(
        x=df_sorted[time_col], 
        y=roll_mean - 2*roll_std, 
        mode='lines', 
        name='Lower Bound', 
        line=dict(width=0), 
        fill='tonexty', 
        fillcolor='rgba(56, 189, 248, 0.1)'))
        
    fig.update_layout(
        title=f"Time Series Drift Analysis: {target_col}",
        xaxis_title="Time",
        yaxis_title="Value",
        template='plotly_dark',
        height=400
    )
    return fig
