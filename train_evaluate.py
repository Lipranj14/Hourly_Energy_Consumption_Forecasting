import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as plt_sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Configuration
DATA_DIR = 'data'
PROCESSED_FILE = 'processed_data.csv'
RESULTS_DIR = 'results'
MODEL_DIR = 'models'

def load_data():
    """Load the processed hourly dataset."""
    filepath = os.path.join(DATA_DIR, PROCESSED_FILE)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data file not found at {filepath}. Run data_pipeline.py first.")
    
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, index_col='Datetime', parse_dates=True)
    return df

def prepare_features_and_target(df):
    """Separate features (X) and target (y)."""
    # Exclude the target variable from features
    X = df.drop(columns=['target_next_hour'])
    y = df['target_next_hour']
    return X, y

def evaluate_model(y_true, y_pred, model_name):
    """Calculate and print evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n--- {model_name} Results ---")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")
    
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def plot_predictions(y_true, y_pred, model_name, n_hours=168):
    """Plot actual vs predicted values for a subset of the test data (e.g., 1 week = 168 hours)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    plt.figure(figsize=(15, 6))
    
    # Plot only the last n_hours for better visibility
    subset_true = y_true.iloc[-n_hours:]
    subset_pred = y_pred[-n_hours:]
    
    plt.plot(subset_true.index, subset_true.values, label='Actual', marker='.', alpha=0.7)
    plt.plot(subset_true.index, subset_pred, label=f'Predicted ({model_name})', linestyle='--', alpha=0.7)
    
    plt.title(f'Next-Hour Energy Consumption Forecast: Actual vs {model_name} (Last {n_hours} hours)')
    plt.xlabel('Date/Time')
    plt.ylabel('Global Active Power (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(RESULTS_DIR, f'predictions_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(filepath)
    print(f"Saved prediction plot to {filepath}")
    plt.close()

def plot_feature_importance(model, feature_names, model_name, top_n=15):
    """Plot feature importance for tree-based models."""
    if not hasattr(model, 'feature_importances_'):
        return
        
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(12, 8))
    plt.title(f"Top {top_n} Feature Importances ({model_name})")
    plt.bar(range(top_n), importances[indices], align="center")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, top_n])
    plt.tight_layout()
    
    filepath = os.path.join(RESULTS_DIR, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(filepath)
    print(f"Saved feature importance plot to {filepath}")
    plt.close()

def run_modeling_pipeline():
    """Main execution function for model training."""
    print("--- Starting ML Modeling Pipeline ---")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # 1. Load Data
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    
    # 2. Prepare Data
    X, y = prepare_features_and_target(df)
    
    # Temporal split (80% train, 20% test)
    split_idx = int(len(X) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # --- MODELING ---
    results = {}
    best_model_name = None
    best_r2 = -float("inf")
    best_model_preds = None
    best_model = None

    # A) Naive Baseline (Predict next hour using previous hour)
    # Target is next hour, so 'lag_1hour' perfectly represents using the most recent hour's value
    print("\nTraining Naive Baseline...")
    y_pred_naive = X_test['lag_1hour']
    metrics = evaluate_model(y_test, y_pred_naive, "Naive Baseline")
    results["Naive Baseline"] = metrics

    # ML Models Setup
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    }
    
    # B) Train ML Models
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        print(f"Predicting with {name}...")
        y_pred = model.predict(X_test)
        
        metrics = evaluate_model(y_test, y_pred, name)
        results[name] = metrics
        
        # Track the best model based on R2
        if metrics["R2"] > best_r2:
            best_r2 = metrics["R2"]
            best_model_name = name
            best_model_preds = y_pred
            best_model = model
            
        # Plot feature importance for tree models
        if hasattr(model, 'feature_importances_'):
            plot_feature_importance(model, X_train.columns, name)

    # 3. Generate visual evaluation for the best ML model
    print(f"\nGenerating plots for best model: {best_model_name}")
    plot_predictions(y_test, best_model_preds, best_model_name)
    
    # 4. Export the best model
    model_path = os.path.join(MODEL_DIR, 'best_model.joblib')
    print(f"\nExporting {best_model_name} to {model_path}...")
    joblib.dump(best_model, model_path)
    
    # Save a small subset of test data for the Streamlit app specifically
    test_data_path = os.path.join(DATA_DIR, 'test_subset.csv')
    test_df = X_test.copy()
    test_df['actual'] = y_test
    test_df['predicted'] = best_model_preds
    # Save the last 2 weeks (336 hours) for the dashboard
    test_df.iloc[-336:].to_csv(test_data_path)
    print(f"Saved test subset for Streamlit to {test_data_path}")
    
    print("\n--- ML Modeling Pipeline Completed ---")
    
if __name__ == "__main__":
    run_modeling_pipeline()
