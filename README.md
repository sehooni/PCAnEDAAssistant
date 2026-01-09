# 📊 PCAnEDA Assistant
### Intelligent Exploratory Data Analysis & PCA Tool

PCAnEDA Assistant is a powerful, web-based tool designed to democratize advanced data analysis. It allows users to upload raw CSV/TXT data, perform deep Exploratory Data Analysis (EDA), and execute Principal Component Analysis (PCA) without writing a single line of code.

Key deliverables include an interactive Streamlit dashboard and a standalone, shareable HTML report containing all insights.

## ✨ Key Features

### 1. 🧠 Intelligent Type Inference
- Automatically detects **Numeric**, **Categorical**, **Datetime**, and **ID** columns.
- Provides an interactive editor to correct inferred types before analysis.

### 2. 🔍 Deep EDA (Exploratory Data Analysis)
- **Data Health Check**: Summary of missing values, unique counts, and basic statistics.
- **Univariate Analysis**: Automatic generation of Histograms (Numeric) and Bar Charts (Categorical) to visualize distributions.
- **Correlation Engine**:
    - **Pearson/Spearman** for Numeric relationships.
    - **Cramér's V** for Categorical associations.

### 3. 🕰️ Time Series Mode
- **Drift Detection**: Visualizes target variable trends over time with 2-sigma confidence bands.
- **Auto-Feature Engineering**: Automatically generates:
    - **Lags** (e.g., t-1, t-7)
    - **Rolling Statistics** (Mean/Std)
    - **Date Parts** (Month, Day, Weekday, Weekend)
- **Specialized PCA**: Runs PCA on the engineered temporal feature set to extract seasonal components.

### 4. 🔮 Interactive PCA
- **Standardization**: robust covariance scaling.
- **Scree Plot**: Visualize explained variance to determine the optimal number of components.
- **Loadings Heatmap**: Understand which original features contribute to each Principal Component.
- **2D/3D Projection**: Interactive scatter plots of the transformed feature space.

### 5. 📄 Single-File HTML Report
- Generates a standalone `PCAnEDA_Report.html` file using **Jinja2** and **Plotly**.
- The report is fully interactive (zoom/pan) and requires no external dependencies to view—perfect for sharing with stakeholders.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-repo/PCAnEDAAssistant.git
cd PCAnEDAAssistant
pip install -r requirements.txt
```

### Usage
Run the application locally:
```bash
streamlit run app.py
```
1. **Upload**: Drag and drop your `.csv` file.
2. **Review Types**: Check the auto-detected column types.
3. **Select Mode**: Choose between **Standard Mode** or **Time Series Mode**.
4. **Configure**: Toggle EDA/PCA and adjust settings.
5. **Generate**: Click "Generate Intelligence Report" to see the preview and download the full HTML report.

---

## 📂 Project Structure
```
PCAnEDAAssistant/
├── app.py                  # Main Streamlit Application
├── requirements.txt        # Python Dependencies
├── data/                   # Sample Datasets
│   ├── iris.csv
│   └── synthetic_ts.csv
├── src/
│   ├── data_loader.py      # CSV Loading & Type Inference
│   ├── eda_engine.py       # Correlation & Summary Logic
│   ├── pca_engine.py       # PCA Modeling
│   ├── ts_engine.py        # Time Series Feature Engineering
│   ├── report_generator.py # HTML Report Builder
│   └── templates/
│       └── report_template.html
└── output/                 # Generated Reports
```

## 🛠️ Built With
- **Streamlit**: For the interactive web UI.
- **Pandas & NumPy**: For high-performance data manipulation.
- **Scikit-Learn**: For PCA and preprocessing.
- **Plotly**: For interactive, publication-quality visualizations.
- **Jinja2**: For templating the standalone HTML report.
