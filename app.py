import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
MODEL_PATH = 'models/best_model.joblib'
DATA_PATH = 'data/test_subset.csv'

# Set up the aesthetic of the page (Matching Expense Tracker UI)
st.set_page_config(page_title="Energy Forecast Dashboard", page_icon="⚡", layout="wide")

st.title("⚡ Hourly Energy Consumption Forecast")
st.markdown("Track and visualize your predicted household power consumption vs actual usage. This dashboard demonstrates a Time-Series Forecasting model (XGBoost) output.")

@st.cache_resource
def load_model_and_data():
    try:
        model = joblib.load(MODEL_PATH)
        df = pd.read_csv(DATA_PATH, index_col='Datetime', parse_dates=True)
        return model, df
    except FileNotFoundError:
        st.error("Cannot find model or data. Please ensure 'train_evaluate.py' has been run successfully.")
        return None, None

model, df = load_model_and_data()

if df is not None:
    # Sidebar for user inputs (matching previous UI style)
    st.sidebar.header("Dashboard Controls")
    hours_to_plot = st.sidebar.slider(
        "Select Hours to View:",
        min_value=24,
        max_value=len(df),
        value=168,  # Default to 1 week
        step=24,
        help="View the last N hours of the test data."
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("Model relies heavily on the `lag_1hour` (previous hour's consumption) and `rolling_mean_24h` to accurately predict future usage patterns.")

    # Data Calculation
    subset = df.iloc[-hours_to_plot:]
    mae = abs(subset['actual'] - subset['predicted']).mean()
    rmse = ((subset['actual'] - subset['predicted']) ** 2).mean() ** 0.5
    
    # Main dashboard area (Matching the previous layout)
    st.subheader(f"📊 Model Performance (Last {hours_to_plot}h)")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected Hours", f"{hours_to_plot}h")
    col2.metric("Mean Absolute Error", f"{mae:.2f} kW")
    col3.metric("Root Mean Squared Error", f"{rmse:.2f} kW")
    
    # Show DataFrame natively
    st.markdown("---")
    st.subheader("📋 Forecast Data Table")
    # Display subset but make it user friendly
    st.dataframe(subset[['actual', 'predicted', 'hour', 'day_of_week', 'month']], use_container_width=True)

    st.markdown("---")
    st.subheader("📈 Energy Forecasting Analysis")
    
    # Create Columns for Visualizations (Matching Expense Tracker UI)
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("<h4 style='text-align: center;'>Actual vs Predicted Consumption Line</h4>", unsafe_allow_html=True)
        fig_line, ax_line = plt.subplots(figsize=(6, 5))
        
        # Plot styling
        ax_line.plot(subset.index, subset['actual'], label='Actual', color='blue', alpha=0.7)
        ax_line.plot(subset.index, subset['predicted'], label='Predicted', color='orange', linestyle='--', alpha=0.7)
        
        plt.xlabel("Date/Time")
        plt.ylabel("Global Active Power (kW)")
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        st.pyplot(fig_line)
        
    with col_chart2:
        st.markdown("<h4 style='text-align: center;'>Prediction Error Distribution</h4>", unsafe_allow_html=True)
        fig_dist, ax_dist = plt.subplots(figsize=(6, 5))
        
        # Calculate errors
        errors = subset['predicted'] - subset['actual']
        
        # Seaborn distribution plot
        sns.histplot(errors, kde=True, color='purple', ax=ax_dist)
        plt.xlabel("Error (Predicted - Actual) in kW")
        plt.ylabel("Frequency")
        plt.grid(True, alpha=0.3)
        st.pyplot(fig_dist)
        
else:
    st.info("Waiting for data. Run the ML pipeline first!")
