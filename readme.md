# Tesla EV Analytics & Classification Project

This project implements an end-to-end data pipeline for analyzing Tesla Electric Vehicle data. It involves data integration using PySpark, machine learning classification, and an interactive analytics dashboard.

## 📂 Project Structure & Workflow

The project consists of three main stages:

### 1. Data Preparation (PySpark)
- **File**: `dataset_pyspark/joint_pyspark.ipynb`
- **Description**: A Jupyter Notebook that utilizes **PySpark** to:
  - Load raw datasets (`EV_dataset.csv` and `tesla_deliveries_dataset_2015_2025.csv`).
  - Clean and standardize column names.
  - **Join** the datasets based on 'Model' and 'Year'.
  - **Aggregate** data to calculate average specifications and total deliveries per model/year.
  - Export the processed data to `dataset_new.csv`.

### 2. Machine Learning (Logistic Regression)
- **File**: `pyspark_logistic_regression.py`
- **Description**: A PySpark script that performs:
  - Loading the processed `dataset_new.csv`.
  - Feature engineering (Vector Assembly, Standardization).
  - Training a **Logistic Regression** model to classify Tesla models (Model 3, S, X) based on technical specs.
  - Evaluation and saving results to `logistic_regression_result.txt`.

### 3. Interactive Dashboard (Streamlit)
- **File**: `streamlit_dashboard.py`
- **Description**: A web-based dashboard built with **Streamlit** and **Plotly** to visualize:
  - Clean, modern UI for exploring the dataset.
  - Key Performance Indicators (Range, Price, Deliveries, CO2 Saved).
  - Time series analysis of deliveries and environmental impact.
  - Visual comparisons of different Tesla models (Price vs Range, Efficiency, etc.).

## 🛠️ Requirements
- Python 3.x
- **PySpark** and Java 17+ (for Spark compatibility)
- **Streamlit**
- **Plotly**
- **Pandas** -> `pip install pandas plotly streamlit pyspark`

## 🚀 How to Run

1. **Generate Data** (Optional if `dataset_new.csv` exists):
   Run the notebook `dataset_pyspark/joint_pyspark.ipynb` to create `dataset_new.csv`.

2. **Run Machine Learning Model**:
   ```bash
   python pyspark_logistic_regression.py
   ```
   Check `logistic_regression_result.txt` for the output.

3. **Launch Dashboard**:
   ```bash
   streamlit run streamlit_dashboard.py
   ```

## 📊 Results Summary
- **ML Model Accuracy**: ~46.7% (Multinomial Logistic Regression).
- **Dashboard**: Provides interactive insights into the correlation between EV price, range, and sales performance.
