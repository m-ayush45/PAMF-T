"""
Streamlined Baseline Comparison for PM2.5 Forecasting
======================================================

Compares pre-trained PAMF-T against 3 strong baselines:
1. Persistence (naïve)
2. LSTM
3. XGBoost

Author: Research Team
Date: February 2026
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
from pathlib import Path
import time

warnings.filterwarnings('ignore')

# Import PAMF-T components
from pamft_model import PAMFTransformer
from pamft_config import MODEL_CONFIG
from pamft_data_preprocessing import MissingnessAwareDataset, PAMFTDataset

# Set random seeds
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")


# ============================================================================
# DATA PREPROCESSING FOR BASELINES
# ============================================================================

class BaselineDataPreprocessor:
    """Simple preprocessing for baseline models (no mask embeddings)."""
    
    def __init__(self, input_window=48, forecast_horizon=24):
        self.input_window = input_window
        self.forecast_horizon = forecast_horizon
        self.scaler_params = {}
        
    def fit_transform(self, df: pd.DataFrame, target_col='PM2.5'):
        """Preprocess data with simple imputation."""
        data = df.copy()
        
        # Keep only numeric columns
        feature_cols = [col for col in data.select_dtypes(include=[np.number]).columns]
        data = data[feature_cols].copy()
        
        # Simple imputation
        data = data.ffill()  # Forward fill
        data = data.fillna(data.mean())  # Mean fill
        
        # Normalize
        for col in feature_cols:
            mean_val = data[col].mean()
            std_val = data[col].std()
            self.scaler_params[col] = {'mean': mean_val, 'std': std_val}
            data[col] = (data[col] - mean_val) / (std_val + 1e-8)
        
        # Create sequences
        X, y = self._create_sequences(data[feature_cols].values, target_col_idx=feature_cols.index(target_col))
        
        # Split (70/15/15)
        n = len(X)
        train_size = int(0.7 * n)
        val_size = int(0.15 * n)
        
        return {
            'X_train': X[:train_size],
            'y_train': y[:train_size],
            'X_val': X[train_size:train_size+val_size],
            'y_val': y[train_size:train_size+val_size],
            'X_test': X[train_size+val_size:],
            'y_test': y[train_size+val_size:],
            'feature_cols': feature_cols
        }
    
    def _create_sequences(self, data, target_col_idx):
        """Create input-output sequences."""
        X, y = [], []
        total_window = self.input_window + self.forecast_horizon
        
        for i in range(len(data) - total_window + 1):
            X.append(data[i:i+self.input_window])
            y.append(data[i+self.input_window:i+total_window, target_col_idx])
        
        return np.array(X), np.array(y)
    
    def inverse_transform(self, values, col_name):
        """Reverse normalization."""
        params = self.scaler_params[col_name]
        return values * params['std'] + params['mean']


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================================
# BASELINE MODELS
# ============================================================================

class PersistenceModel:
    """Persistence baseline."""
    def __init__(self, forecast_horizon=24):
        self.forecast_horizon = forecast_horizon
    def fit(self, X_train, y_train):
        pass
    def predict(self, X):
        last_values = X[:, -1, 0]
        return np.tile(last_values.reshape(-1, 1), (1, self.forecast_horizon))


class LSTMBaseline(nn.Module):
    """Simple LSTM baseline."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, forecast_horizon=24):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, forecast_horizon)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_pytorch_model(model, train_loader, val_loader, num_epochs=15, lr=0.001, model_name="Model"):
    """Train PyTorch model with early stopping."""
    print(f"\nTraining {model_name}...")
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 3
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Train
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        
        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                val_losses.append(criterion(model(X_batch), y_batch).item())
        
        avg_val_loss = np.mean(val_losses)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    model.load_state_dict(best_model_state)
    print(f"  Completed in {time.time() - start_time:.1f}s (Best val loss: {best_val_loss:.6f})")
    return model


# ============================================================================
# EVALUATION
# ============================================================================

def compute_metrics(y_true, y_pred):
    """Compute RMSE, MAE, MAPE."""
    rmse = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
    mae = mean_absolute_error(y_true.flatten(), y_pred.flatten())
    mask = y_true.flatten() != 0
    mape = np.mean(np.abs((y_true.flatten()[mask] - y_pred.flatten()[mask]) / y_true.flatten()[mask])) * 100
    return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}


# ============================================================================
# LOAD PAMF-T
# ============================================================================

def load_and_evaluate_pamft(df):
    """Load pre-trained PAMF-T and evaluate."""
    print("\n" + "="*70)
    print("LOADING PRE-TRAINED PAMF-T")
    print("="*70)
    
    # Load model
    checkpoint_path = Path('checkpoints/pamft/global/best_model.pt')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    n_features = checkpoint.get('n_features', 12)
    model = PAMFTransformer(n_features=n_features, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.1, forecast_horizon=24, quantiles=[0.1, 0.5, 0.9])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"✓ Loaded from: {checkpoint_path}")
    
    # Prepare data
    pamft_dataset = MissingnessAwareDataset(df, target_col='PM2.5', feature_cols=['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene'], input_window=48, forecast_horizon=24, train_ratio=0.7, val_ratio=0.15)
    
    X_test, M_test, delta_test, y_test, y_mask_test = pamft_dataset.create_sequences('test')
    
    # Load normalization from metadata
    with open('checkpoints/pamft/global/metadata.json', 'r') as f:
        metadata = json.load(f)
    mean = np.array(metadata['mean'])
    std = np.array(metadata['std'])
    
    test_dataset = PAMFTDataset(X_test, M_test, delta_test, y_test, y_mask_test, mean, std)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Inference
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            predictions_dict = model(batch['X'].to(device), batch['M'].to(device), batch['delta'].to(device))
            all_pred.append(predictions_dict['q50'].cpu().numpy())
            all_true.append(batch['y'].cpu().numpy())
    
    y_pred = np.concatenate(all_pred, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    
    # Clip predictions (targets are already in real units)
    y_pred = np.clip(y_pred, 0, None)
    
    print(f"✓ Predictions range: [{y_pred.min():.2f}, {y_pred.max():.2f}] µg/m³")
    print(f"✓ Targets range: [{y_true.min():.2f}, {y_true.max():.2f}] µg/m³")
    
    metrics = compute_metrics(y_true, y_pred)
    print(f"✓ RMSE: {metrics['RMSE']:.4f} µg/m³, MAE: {metrics['MAE']:.4f} µg/m³, MAPE: {metrics['MAPE']:.2f}%")
    
    return metrics, y_pred, y_true


# ============================================================================
# MAIN COMPARISON
# ============================================================================

def run_comparison():
    """Main comparison pipeline."""
    print("\n" + "="*70)
    print("BASELINE COMPARISON FOR PM2.5 FORECASTING")
    print("="*70)
    print(f"Date: February 12, 2026")
    print(f"Device: {device}")
    print(f"Random Seed: {RANDOM_SEED}\n")
    
    # Load data
    print("[1] Loading data...")
    df = pd.read_csv('air_quality_model_ready.csv')
    print(f"✓ Loaded {len(df)} samples\n")
    
    # Evaluate PAMF-T
    pamft_metrics, pamft_pred, pamft_true = load_and_evaluate_pamft(df)
    
    # Prepare baseline data
    print("\n" + "="*70)
    print("TRAINING BASELINE MODELS")
    print("="*70)
    
    preprocessor = BaselineDataPreprocessor(input_window=48, forecast_horizon=24)
    baseline_data = preprocessor.fit_transform(df, target_col='PM2.5')
    
    X_train = baseline_data['X_train']
    y_train = baseline_data['y_train']
    X_val = baseline_data['X_val']
    y_val = baseline_data['y_val']
    X_test = baseline_data['X_test']
    y_test = baseline_data['y_test']
    
    print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"✓ Features: {X_train.shape[2]}\n")
    
    y_test_original = preprocessor.inverse_transform(y_test, 'PM2.5')
    
    results = {}
    results['PAMF-T (Pre-trained)'] = pamft_metrics
    
    # Baseline 1: Persistence
    print("[2] Persistence Baseline...")
    persistence = PersistenceModel(forecast_horizon=24)
    persistence.fit(X_train, y_train)
    pers_pred = persistence.predict(X_test)
    pers_pred_original = preprocessor.inverse_transform(pers_pred, 'PM2.5')
    pers_metrics = compute_metrics(y_test_original, pers_pred_original)
    results['Persistence'] = pers_metrics
    print(f"✓ RMSE: {pers_metrics['RMSE']:.4f}, MAE: {pers_metrics['MAE']:.4f}, MAPE: {pers_metrics['MAPE']:.2f}%\n")
    
    # Baseline 2: LSTM
    print("[3] LSTM Baseline...")
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    lstm_model = LSTMBaseline(input_dim=X_train.shape[2], hidden_dim=64, num_layers=1, forecast_horizon=24)
    lstm_model = train_pytorch_model(lstm_model, train_loader, val_loader, num_epochs=15, lr=0.001, model_name="LSTM")
    
    lstm_model.eval()
    lstm_predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            lstm_predictions.append(lstm_model(X_batch.to(device)).cpu().numpy())
    lstm_pred = np.concatenate(lstm_predictions, axis=0)
    lstm_pred_original = preprocessor.inverse_transform(lstm_pred, 'PM2.5')
    lstm_metrics = compute_metrics(y_test_original, lstm_pred_original)
    results['LSTM'] = lstm_metrics
    print(f"✓ RMSE: {lstm_metrics['RMSE']:.4f}, MAE: {lstm_metrics['MAE']:.4f}, MAPE: {lstm_metrics['MAPE']:.2f}%\n")
    
    # Baseline 3: XGBoost
    print("[4] XGBoost Baseline...")
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    xgb_predictions = []
    start_time = time.time()
    for h in range(24):
        if (h + 1) % 6 == 0:
            print(f"  Training horizon {h+1}/24...")
        xgb_model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, tree_method='hist', random_state=RANDOM_SEED, verbosity=0)
        xgb_model.fit(X_train_flat, y_train[:, h])
        xgb_predictions.append(xgb_model.predict(X_test_flat))
    
    xgb_pred = np.column_stack(xgb_predictions)
    xgb_pred_original = preprocessor.inverse_transform(xgb_pred, 'PM2.5')
    xgb_metrics = compute_metrics(y_test_original, xgb_pred_original)
    results['XGBoost'] = xgb_metrics
    print(f"  Completed in {time.time() - start_time:.1f}s")
    print(f"✓ RMSE: {xgb_metrics['RMSE']:.4f}, MAE: {xgb_metrics['MAE']:.4f}, MAPE: {xgb_metrics['MAPE']:.2f}%\n")
    
    # Print results
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    print(f"{'Model':<25} {'RMSE':<12} {'MAE':<12} {'MAPE (%)':<12}")
    print("-"*70)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['RMSE'])
    for model_name, metrics in sorted_results:
        marker = "★" if model_name == sorted_results[0][0] else " "
        print(f"{marker} {model_name:<23} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.2f}")
    
    print("="*70)
    print(f"★ Best model: {sorted_results[0][0]}")
    
    # Save results
    print("\n[5] Saving results...")
    Path('results').mkdir(exist_ok=True)
    results_df = pd.DataFrame(results).T
    results_df.index.name = 'Model'
    results_df.to_csv('results/baseline_comparison.csv')
    print("✓ Saved to: results/baseline_comparison.csv\n")
    
    return results


if __name__ == '__main__':
    results = run_comparison()
