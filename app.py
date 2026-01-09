import streamlit as st
import pandas as pd
import os
from src.data_loader import load_csv, infer_column_types, parse_datetime_cols
from src.eda_engine import summarize_data, get_numeric_correlation, get_categorical_correlation
from src.pca_engine import run_pca_analysis
from src.report_generator import ReportGenerator
import plotly.express as px
import plotly.graph_objects as go

# 1. Page Config
st.set_page_config(
    page_title="PCAnEDA Studio", 
    layout="centered",  # Changed to centered for better focus
    page_icon="🔮"
)

# 2. Custom CSS for Clean, Centered UI
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Background - Clean Dark/Gradient */
    .stApp {
        background: radial-gradient(circle at 50% 10%, #1e1b4b 0%, #0f172a 100%);
        color: #f1f5f9;
    }

    /* Hero Section Styling */
    .hero-container {
        text-align: center;
        padding: 4rem 0 2rem 0;
    }
    .hero-title {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(to right, #60a5fa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .hero-subtitle {
        font-size: 1.25rem;
        color: #94a3b8;
        font-weight: 300;
        max-width: 600px;
        margin: 0 auto;
    }

    /* File Uploader Customization */
    [data-testid="stFileUploader"] {
        max-width: 700px;
        margin: 2rem auto;
        padding: 2rem;
        background: rgba(30, 41, 59, 0.5);
        border: 2px dashed rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        transition: border-color 0.3s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #818cf8;
    }

    /* Config Cards */
    .config-card {
        background: rgba(30, 41, 59, 0.7);
        border-radius: 12px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin: 1.5rem 0;
    }

    /* Button */
    .stButton button {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        padding: 0.8rem 3rem;
        font-size: 1.1rem;
        border-radius: 12px;
        border: none;
        color: white;
        width: 100%;
        margin-top: 1rem;
        box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.3);
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 20px 25px -5px rgba(99, 102, 241, 0.4);
    }

</style>
""", unsafe_allow_html=True)

def main():
    
    # --- HERO SECTION ---
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">PCAnEDA</div>
        <div class="hero-subtitle">
            Drop your dataset. Get world-class insights. <br>
            Automated EDA and Principal Component Analysis in one report.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- CENTERED INPUT ---
    uploaded_file = st.file_uploader("", type=['csv', 'txt'], label_visibility="collapsed")

    if uploaded_file is not None:
        # Load Logic
        df = load_csv(uploaded_file)
        
from src.ts_engine import generate_date_features, generate_lag_rolling, analyze_drift

# ... (Previous Imports)

# ... (Layout Config & CSS)

def main():
    
    # ... (Hero Section) ...

    # --- CENTERED INPUT ---
    uploaded_file = st.file_uploader("", type=['csv', 'txt'], label_visibility="collapsed")

    if uploaded_file is not None:
        # Load Logic
        df = load_csv(uploaded_file)
        
        # --- DATA PREVIEW / CONFIG SECTION ---
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container():
            st.markdown("##### 1️⃣ Data Snapshot")
            
            # ... (Metrics) ...
            m1, m2, m3 = st.columns(3)
            m1.metric("Rows", df.shape[0])
            m2.metric("Columns", df.shape[1])
            m3.metric("Size", f"{uploaded_file.size / 1024:.1f} KB")

        # Inference & Type Editor
        # Logic to reset state if file changed (columns don't match)
        if 'column_types' in st.session_state:
            stored_cols = set(st.session_state.column_types.keys())
            current_cols = set(df.columns)
            if stored_cols != current_cols:
                st.session_state.column_types = infer_column_types(df)
        
        if 'column_types' not in st.session_state:
            st.session_state.column_types = infer_column_types(df)

            st.markdown("##### 2️⃣ Intelligent Type Detection")
            type_df = pd.DataFrame(list(st.session_state.column_types.items()), columns=['Feature', 'Detected Type'])
            
            edited_type_df = st.data_editor(
                type_df,
                column_config={
                    "Feature": st.column_config.TextColumn("Feature Name", disabled=True),
                    "Detected Type": st.column_config.SelectboxColumn(
                        "Data Type",
                        options=['Numeric', 'Categorical', 'Datetime', 'ID', 'Text (Excluded)'],
                        required=True
                    )
                },
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="editor"
            )
            st.session_state.column_types = dict(zip(edited_type_df['Feature'], edited_type_df['Detected Type']))

            # --- DOMAIN CONFIGURATION ---
            st.markdown("##### 3️⃣ Analysis Mode")
            mode_cols = st.columns([1, 2])
            with mode_cols[0]:
                analysis_mode = st.selectbox("Select Domain", ["Standard Mode", "Time Series Mode", "Bio/High-Dim Mode"])
            
            # Domain Specific Inputs
            ts_time_col = None
            ts_target_col = None
            
            if analysis_mode == "Time Series Mode":
                # Filter for Datetime columns
                dt_cols = [c for c, t in st.session_state.column_types.items() if t == 'Datetime']
                num_cols = [c for c, t in st.session_state.column_types.items() if t == 'Numeric']
                
                if not dt_cols:
                    st.error("No Datetime columns detected. Please define a Datetime column in Step 2.")
                
                with mode_cols[1]:
                    c_ts1, c_ts2 = st.columns(2)
                    ts_time_col = c_ts1.selectbox("Time Column", dt_cols if dt_cols else [])
                    ts_target_col = c_ts2.selectbox("Target Variable", num_cols if num_cols else [])
                    
                    st.caption("Auto-Feature Engineering: Lags (1,7,30), Rolling Stats, Holiday/DoW.")


            # --- CONFIGURATION (Toggles) ---
            st.markdown("##### 4️⃣ Engine Configuration")
            c_conf1, c_conf2, c_conf3 = st.columns(3)
            with c_conf1:
                enable_eda = st.checkbox("Run Deep EDA", value=True, help="Includes Distributions, Correlations, and Data Health.")
            with c_conf2:
                enable_pca = st.checkbox("Run PCA Model", value=True, help="Dimensionality Reduction.")
            
            with c_conf3:
                if enable_pca:
                    n_components = st.slider("PCA Dimensions", 2, 5, 3, label_visibility="collapsed")

            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button("Generate Intelligence Report ✨", type="primary"):
                 with st.spinner("Crunching numbers..."):
                    # Logic
                    final_types = st.session_state.column_types
                    df_clean = parse_datetime_cols(df.copy(), final_types)
                    
                    # --- TIME SERIES PROCESSING ---
                    ts_drift_fig = None
                    ts_features = []
                    
                    if analysis_mode == "Time Series Mode" and ts_time_col and ts_target_col:
                        # 1. Date Features
                        df_clean, date_feats = generate_date_features(df_clean, ts_time_col)
                        # 2. Lag/Rolling
                        df_clean, lag_feats = generate_lag_rolling(df_clean, ts_target_col, ts_time_col)
                        
                        ts_features = date_feats + lag_feats
                        
                        # Update Types for PCA to see new features
                        for f in date_feats + lag_feats:
                             final_types[f] = 'Numeric'
                        
                        # 3. Drift Analysis
                        ts_drift_fig = analyze_drift(df_clean, ts_time_col, ts_target_col)

                        # Drop NaNs generated by lags for PCA stability
                        df_clean = df_clean.dropna()

                    
                    # Recalculate columns based on potentially new features
                    numeric_cols = [c for c, t in final_types.items() if t == 'Numeric']
                    categorical_cols = [c for c, t in final_types.items() if t == 'Categorical']

                    # --- EDA BLOCK ---
                    summary_df = None
                    num_corr = pd.DataFrame()
                    cat_corr = pd.DataFrame()
                    figs_distribution = []

                    if enable_eda:
                        summary_df = summarize_data(df_clean, final_types)
                        num_corr = get_numeric_correlation(df_clean, numeric_cols) if len(numeric_cols) > 1 else pd.DataFrame()
                        cat_corr = get_categorical_correlation(df_clean, categorical_cols) if len(categorical_cols) > 1 else pd.DataFrame()
                        
                        # Generate Univariate Distributions (Limit to first 8)
                        for col in (numeric_cols[:8] + categorical_cols[:8]):
                            if col in numeric_cols:
                                fig = px.histogram(df_clean, x=col, title=f"Dist: {col}", marginal="box", template="plotly_dark")
                            else:
                                counts_df = df_clean[col].value_counts().reset_index()
                                # Robust column selection for Pandas 2.x (Col 0 = Category, Col 1 = Count)
                                fig = px.bar(counts_df, x=counts_df.columns[0], y=counts_df.columns[1], title=f"Count: {col}", template="plotly_dark")
                            fig.update_layout(height=300, showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                            figs_distribution.append(fig)

                    # --- PCA BLOCK ---
                    if enable_pca:
                        use_cols = numeric_cols
                        if len(use_cols) >= 2:
                            pca_results, error = run_pca_analysis(df_clean, use_cols, n_components=n_components)
                            if error: st.warning(error)
                            
                            # SAFETY FIX: Add target column to PCA df for coloring
                            if pca_results and analysis_mode == "Time Series Mode" and ts_target_col:
                                # Ensure alignment (PCA df index should match df_clean if no separate drops happened inside, 
                                # but run_pca_analysis re-indexes. Use index alignment.)
                                pca_results['transformed_data'][ts_target_col] = df_clean[ts_target_col].values


                    # --- IN-APP PREVIEW ---
                    st.divider()
                    
                    # Tabs
                    tab_names = []
                    if analysis_mode == "Time Series Mode": tab_names.append("🕰️ Time Series")
                    if enable_eda: tab_names.extend(["📊 Data Health", "📈 Distributions", "🔗 Correlations"])
                    if enable_pca and pca_results: tab_names.append("🔮 PCA Space")
                    
                    st.subheader("Results Preview")
                    if not tab_names:
                        st.warning("No analysis configured.")
                    else:
                        tabs = st.tabs(tab_names)
                        t_idx = 0

                        # TS Tab
                        if analysis_mode == "Time Series Mode":
                            with tabs[t_idx]:
                                st.markdown(f"**Target Drift Analysis**: {ts_target_col}")
                                if ts_drift_fig: st.plotly_chart(ts_drift_fig, use_container_width=True)
                                
                                st.markdown("##### Engineered Features (Lags & DateParts)")
                                st.write(ts_features)
                            t_idx += 1

                        # Data Health
                        if enable_eda:
                            with tabs[t_idx]:
                                st.dataframe(summary_df, use_container_width=True)
                            t_idx += 1
                        
                        # Distributions
                        if enable_eda:
                            with tabs[t_idx]:
                                d_cols = st.columns(2)
                                for i, fig in enumerate(figs_distribution):
                                    with d_cols[i % 2]:
                                        st.plotly_chart(fig, use_container_width=True)
                            t_idx += 1

                        # Correlations
                        if enable_eda:
                            with tabs[t_idx]:
                                c1, c2 = st.columns(2)
                                with c1:
                                    if not num_corr.empty:
                                        fig_num = px.imshow(num_corr, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
                                        fig_num.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=500)
                                        st.plotly_chart(fig_num, use_container_width=True)
                                with c2:
                                    if not cat_corr.empty:
                                        fig_cat = px.imshow(cat_corr, text_auto=True, color_continuous_scale='Greens', zmin=0, zmax=1)
                                        fig_cat.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=500)
                                        st.plotly_chart(fig_cat, use_container_width=True)
                            t_idx += 1

                        # PCA
                        if enable_pca and pca_results:
                            with tabs[t_idx]:
                                st.markdown("##### Principal Component Analysis")
                                
                                scree_col, load_col = st.columns(2)
                                with scree_col:
                                    cum_var = pca_results['cumulative_variance']
                                    exp_var = pca_results['explained_variance_ratio']
                                    scree_fig = go.Figure()
                                    scree_fig.add_trace(go.Bar(x=[f'PC{i+1}' for i in range(len(exp_var))], y=exp_var, name='Individual'))
                                    scree_fig.add_trace(go.Scatter(x=[f'PC{i+1}' for i in range(len(cum_var))], y=cum_var, name='Cumulative', mode='lines+markers'))
                                    scree_fig.update_layout(title='Explained Variance', height=400, paper_bgcolor='rgba(0,0,0,0)')
                                    st.plotly_chart(scree_fig, use_container_width=True)

                                with load_col:
                                    loadings_fig = px.imshow(pca_results['loadings'], text_auto=True, color_continuous_scale='RdBu_r')
                                    loadings_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)')
                                    st.plotly_chart(loadings_fig, use_container_width=True)
                                
                                pca_2d_fig = px.scatter(pca_results['transformed_data'], x='PC1', y='PC2', color=ts_target_col if ts_target_col else None)
                                pca_2d_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                st.plotly_chart(pca_2d_fig, use_container_width=True)

                    # Export
                    os.makedirs('output', exist_ok=True)
                    report_path = 'output/PCAnEDA_Report.html'
                    generator = ReportGenerator()
                    empty_summary = pd.DataFrame() if summary_df is None else summary_df
                    generator.generate(df_clean, empty_summary, num_corr, cat_corr, pca_results, report_path)

                    st.success("Analysis Complete!")
                    with open(report_path, 'r') as f:
                        st.download_button(
                            label="📥 Download Full HTML Report",
                            data=f,
                            file_name="PCAnEDA_Report.html",
                            mime="text/html",
                            type="primary"
                        )

if __name__ == "__main__":
    main()
