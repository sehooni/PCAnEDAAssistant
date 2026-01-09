import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_csv, infer_column_types, parse_datetime_cols
from src.eda_engine import summarize_data, get_numeric_correlation, get_categorical_correlation
from src.pca_engine import run_pca_analysis
from src.report_generator import ReportGenerator

def test_pipeline():
    print("--- Starting Pipeline Verification ---")
    
    # 1. Load Data
    file_path = 'data/iris.csv'
    with open(file_path, 'r') as f:
        df = load_csv(f)
    print(f"Data Loaded: {df.shape}")
    
    # 2. Inference
    types = infer_column_types(df)
    print(f"Inferred Types: {types}")
    
    # Simulate user correction (if needed, but for Iris it should be correct)
    # sepal/petal -> Numeric, species -> Categorical
    
    df_clean = parse_datetime_cols(df, types)
    
    numeric_cols = [c for c, t in types.items() if t == 'Numeric']
    categorical_cols = [c for c, t in types.items() if t == 'Categorical']
    
    print(f"Numeric: {numeric_cols}")
    print(f"Categorical: {categorical_cols}")
    
    # 3. EDA
    summary = summarize_data(df_clean, types)
    print("Summary Generated")
    
    num_corr = get_numeric_correlation(df_clean, numeric_cols)
    print("Numeric Correlation Done")
    
    cat_corr = pd.DataFrame()
    if len(categorical_cols) > 1:
        cat_corr = get_categorical_correlation(df_clean, categorical_cols)
        print("Categorical Correlation Done")
    
    # 4. PCA
    pca_results, error = run_pca_analysis(df_clean, numeric_cols, n_components=3)
    if error:
        print(f"PCA Error: {error}")
    else:
        print("PCA Successful")
        print(f"Explained Variance: {pca_results['explained_variance_ratio']}")
        
    # 5. Report
    os.makedirs('tests/output', exist_ok=True)
    report_path = 'tests/output/test_report.html'
    
    gen = ReportGenerator()
    gen.generate(df_clean, summary, num_corr, cat_corr, pca_results, report_path)
    
    if os.path.exists(report_path):
        print(f"✅ Report successfully generated at {report_path}")
        print(f"Size: {os.path.getsize(report_path) / 1024:.2f} KB")
    else:
        print("❌ Report generation failed")

if __name__ == "__main__":
    test_pipeline()
