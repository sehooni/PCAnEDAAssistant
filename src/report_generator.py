import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Environment, FileSystemLoader
import os
from datetime import datetime

class ReportGenerator:
    def __init__(self, template_dir='src/templates'):
        self.env = Environment(loader=FileSystemLoader(template_dir))
        self.template = self.env.get_template('report_template.html')

    def _fig_to_html(self, fig):
        if fig is None: return None
        return pio.to_html(fig, full_html=False, include_plotlyjs='cdn')

    def generate(self, df, summary_df, num_corr, cat_corr, pca_results, output_path):
        
        # 1. Summary Table
        summary_html = summary_df.to_html(classes='table table-striped table-hover', index=False)

        # 2. Correlation Plots
        num_corr_fig = None
        if not num_corr.empty:
            num_corr_fig = px.imshow(num_corr, text_auto=True, title='Numeric Correlation (Pearson)', color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
        
        cat_corr_fig = None
        if not cat_corr.empty:
            cat_corr_fig = px.imshow(cat_corr, text_auto=True, title='Categorical Association (Cramér\'s V)', color_continuous_scale='Greens', zmin=0, zmax=1)

        # 3. PCA Plots
        scree_html = None
        loadings_html = None
        pca_2d_html = None
        pca_3d_html = None
        pca_avail = pca_results is not None

        if pca_avail:
            # Scree Plot
            cum_var = pca_results['cumulative_variance']
            exp_var = pca_results['explained_variance_ratio']
            scree_fig = go.Figure()
            scree_fig.add_trace(go.Bar(x=[f'PC{i+1}' for i in range(len(exp_var))], y=exp_var, name='Individual'))
            scree_fig.add_trace(go.Scatter(x=[f'PC{i+1}' for i in range(len(cum_var))], y=cum_var, name='Cumulative', mode='lines+markers'))
            scree_fig.update_layout(title='Explained Variance by Component')
            scree_html = self._fig_to_html(scree_fig)

            # Loadings Plot (Heatmap)
            loadings = pca_results['loadings']
            loadings_fig = px.imshow(loadings, text_auto=True, title='Principal Component Loadings', color_continuous_scale='RdBu_r')
            loadings_html = self._fig_to_html(loadings_fig)

            # 2D Scatter
            data_pca = pca_results['transformed_data']
            # Try to find a color column (e.g. target or categorical)
            # For now, just black
            pca_2d_fig = px.scatter(data_pca, x='PC1', y='PC2', title='PCA 2D Projection')
            pca_2d_html = self._fig_to_html(pca_2d_fig)

            # 3D Scatter (if >= 3 components)
            if pca_results['n_components'] >= 3:
                pca_3d_fig = px.scatter_3d(data_pca, x='PC1', y='PC2', z='PC3', title='PCA 3D Projection')
                pca_3d_html = self._fig_to_html(pca_3d_fig)

        # Render
        html_content = self.template.render(
            generation_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            n_rows=len(df),
            n_cols=len(df.columns),
            summary_table=summary_html,
            numeric_corr_plot=self._fig_to_html(num_corr_fig),
            categorical_corr_plot=self._fig_to_html(cat_corr_fig),
            pca_available=pca_avail,
            scree_plot=scree_html,
            loadings_plot=loadings_html,
            pca_2d_plot=pca_2d_html,
            pca_3d_plot=pca_3d_html
        )

        with open(output_path, 'w') as f:
            f.write(html_content)
        
        return output_path
