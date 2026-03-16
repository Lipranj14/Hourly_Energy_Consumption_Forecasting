import os
import zipfile
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
DATA_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip'
ZIP_FILENAME = 'household_power_consumption.zip'
TXT_FILENAME = 'household_power_consumption.txt'
DATA_DIR = 'data'
RESULTS_DIR = 'results'
PROCESSED_FILE = 'processed_data.csv'

def download_data():
    """Download and extract the dataset if it doesn't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, ZIP_FILENAME)
    txt_path = os.path.join(DATA_DIR, TXT_FILENAME)
    
    if os.path.exists(txt_path):
        print("Data already extracted.")
        return txt_path
        
    if not os.path.exists(zip_path):
        print(f"Downloading data from {DATA_URL}...")
        response = requests.get(DATA_URL, stream=True)
        response.raise_for_status()
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
        
    print("Extracting data...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("Extraction complete.")
    return txt_path

def generate_eda_plots(df):
    """Generate and save EDA plots."""
    print("Generating EDA plots...")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 1. Consumption by Hour
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='hour', y='Global_active_power', data=df)
    plt.title('Energy Consumption by Hour of Day')
    plt.xlabel('Hour (0-23)')
    plt.ylabel('Global Active Power (kW)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'eda_hourly_consumption.png'))
    plt.close()
    
    # 2. Consumption by Day of Week
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='day_of_week', y='Global_active_power', data=df)
    plt.title('Energy Consumption by Day of Week (0=Mon, 6=Sun)')
    plt.xlabel('Day of Week')
    plt.ylabel('Global Active Power (kW)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'eda_day_of_week_consumption.png'))
    plt.close()
    
    # 3. Consumption by Month (Seasonality)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='month', y='Global_active_power', data=df)
    plt.title('Energy Consumption by Month')
    plt.xlabel('Month (1-12)')
    plt.ylabel('Global Active Power (kW)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'eda_monthly_consumption.png'))
    plt.close()
    
    print("EDA plots saved to results/ directory.")

def preprocess_data(filepath):
    """Load, clean, and preprocess the dataset into hourly frequency."""
    print("Loading data... This may take a moment for 2M+ rows.")
    df = pd.read_csv(filepath, sep=';', na_values=['?'], low_memory=False)
    
    print("Parsing datetimes...")
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df.set_index('Datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)
    
    print("Converting data types...")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    print(f"Handling missing values: {df.isna().sum().sum()} found.")
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # Resample to HOURLY frequency
    print("Resampling data to hourly frequency...")
    hourly_df = df.resample('H').agg({
        'Global_active_power': 'mean', # Mean power per hour instead of sum
        'Global_reactive_power': 'mean',
        'Voltage': 'mean',
        'Global_intensity': 'mean',
        'Sub_metering_1': 'sum',
        'Sub_metering_2': 'sum',
        'Sub_metering_3': 'sum'
    })
    
    print("Performing feature engineering...")
    
    # Datetime features
    hourly_df['hour'] = hourly_df.index.hour
    hourly_df['day_of_week'] = hourly_df.index.dayofweek
    hourly_df['month'] = hourly_df.index.month
    hourly_df['is_weekend'] = hourly_df['day_of_week'].isin([5, 6]).astype(int)
    
    # Generate EDA plots BEFORE dropping NA values
    generate_eda_plots(hourly_df)
    
    # Lag features (past 24 hours == 1 day)
    hourly_df['lag_1hour'] = hourly_df['Global_active_power'].shift(1)
    hourly_df['lag_24hour'] = hourly_df['Global_active_power'].shift(24) # lag_1day
    
    # Rolling window statistics (24h and 168h=7days)
    hourly_df['rolling_mean_24h'] = hourly_df['Global_active_power'].rolling(window=24).mean()
    hourly_df['rolling_mean_7day'] = hourly_df['Global_active_power'].rolling(window=168).mean()
    
    # Create Target Variable: Next hour's Global Active Power
    hourly_df['target_next_hour'] = hourly_df['Global_active_power'].shift(-1)
    
    print("Dropping rows with NaN values from feature engineering...")
    hourly_df.dropna(inplace=True)
    
    processed_path = os.path.join(DATA_DIR, PROCESSED_FILE)
    print(f"Saving processed data to {processed_path}...")
    hourly_df.to_csv(processed_path)
    print(f"Final dataset shape: {hourly_df.shape}")
    
    return processed_path

if __name__ == "__main__":
    txt_path = download_data()
    preprocess_data(txt_path)
    print("Data pipeline and EDA completed successfully!")
