"""
Baseline Comparison Pipeline for PM2.5 Forecasting
===================================================

This script provides a fair comparison between the pre-trained PAMF-T model
and standard baseline models for air quality forecasting.

PAMF-T: Pre-trained model loaded from checkpoint (inference only)
Baselines: Trained from scratch on the same data

Author: Research Team
Date: February 2026
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
from pathlib import Path
from typing import Dict, Tuple, Any
import time

warnings.filterwarnings('ignore')

# Import PAMF-T components
from pamft_model import PAMFTransformer
from pamft_config import MODEL_CONFIG, DATA_CONFIG
from pamft_data_preprocessing import MissingnessAwareDataset

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ============================================================================
# DATA PREPROCESSING FOR BASELINES
# ============================================================================

class BaselineDataPreprocessor:
    """
    Data preprocessor for baseline models.
    Uses simple imputation (forward-fill + mean-fill) instead of PAMF-T's
    mask and time-gap embeddings.
    """
    
    def __init__(self, input_window=48, forecast_horizon=24):
        self.input_window = input_window
        self.forecast_horizon = forecast_horizon
        self.scaler_params = {}
        
    def fit_transform(self, df: pd.DataFrame, target_col='PM2.5') -> Dict:
        """
        Preprocess data with simple imputation for baseline models.
        
        Args:
            df: Raw dataframe
            target_col: Target column name
            
        Returns:
            Dictionary containing processed data splits
        """
        # Make a copy
        data = df.copy()
        
        # Identify feature columns first (exclude datetime, city, and other non-numeric)
        feature_cols = [col for col in data.select_dtypes(include=[np.number]).columns]
        
        # Keep only numeric feature columns
        data = data[feature_cols].copy()
        
        # Handle missing values with simple imputation
        # Method 1: Forward fill (carry last observation forward)
        data = data.ffill()
        # Method 2: Fill remaining NaNs with column mean (now safe since all numeric)
        data = data.fillna(data.mean())
        
        # Normalize features (z-score normalization)
        for col in feature_cols:
            mean_val = data[col].mean()
            std_val = data[col].std()
            self.scaler_params[col] = {'mean': mean_val, 'std': std_val}
            data[col] = (data[col] - mean_val) / (std_val + 1e-8)
        
        # Create sequences
        X, y = self._create_sequences(data[feature_cols].values, target_col_idx=feature_cols.index(target_col))
        
        # Train/Val/Test split (70/15/15)
        n_samples = len(X)
        train_size = int(0.7 * n_samples)
        val_size = int(0.15 * n_samples)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        X_test = X[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'feature_cols': feature_cols,
            'target_col': target_col
        }
    
    def _create_sequences(self, data: np.ndarray, target_col_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create input-output sequences."""
        X, y = [], []
        total_window = self.input_window + self.forecast_horizon
        
        for i in range(len(data) - total_window + 1):
            X.append(data[i:i+self.input_window])
            y.append(data[i+self.input_window:i+total_window, target_col_idx])
        
        return np.array(X), np.array(y)
    
    def inverse_transform(self, values: np.ndarray, col_name: str) -> np.ndarray:
        """Reverse normalization."""
        params = self.scaler_params[col_name]
        return values * params['std'] + params['mean']


# ============================================================================
# PYTORCH DATASET FOR DEEP LEARNING BASELINES
# ============================================================================

class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series forecasting."""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================================
# BASELINE MODEL IMPLEMENTATIONS
# ============================================================================

class PersistenceModel:
    """
    Persistence baseline: Forecast = last observed value.
    Simple but effective baseline for time series.
    """
    
    def __init__(self, forecast_horizon=24):
        self.forecast_horizon = forecast_horizon
    
    def fit(self, X_train, y_train):
        """No training needed for persistence."""
        pass
    
    def predict(self, X):
        """Repeat last value for forecast horizon."""
        # X shape: (n_samples, seq_len, n_features)
        # Assume target is first feature (PM2.5)
        last_values = X[:, -1, 0]  # Last timestep, first feature
        predictions = np.tile(last_values.reshape(-1, 1), (1, self.forecast_horizon))
        return predictions


class LSTMBaseline(nn.Module):
    """
    Simple LSTM baseline for time series forecasting.
    Lightweight and fast for fair comparison.
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, forecast_horizon=24):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim, forecast_horizon)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        # Use last hidden state
        last_hidden = lstm_out[:, -1, :]
        predictions = self.fc(last_hidden)
        return predictions


# ============================================================================
# TRAINING FUNCTION FOR DEEP LEARNING MODELS
# ============================================================================

def train_pytorch_model(model, train_loader, val_loader, num_epochs=15, lr=0.001, model_name="Model"):
    """
    Train a PyTorch model with early stopping.
    Optimized for speed with reduced epochs.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Maximum number of epochs (reduced to 15 for speed)
        lr: Learning rate
        model_name: Name for logging
        
    Returns:
        Trained model and training history
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 3  # Reduced for faster training
    history = {'train_loss': [], 'val_loss': []}
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
        
        avg_train_loss = np.mean(train_losses)
        
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_losses.append(loss.item())
        
        avg_val_loss = np.mean(val_losses)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    return model, history


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def compute_metrics(y_true, y_pred):
    """
    Compute RMSE, MAE, and MAPE.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        Dictionary of metrics
    """
    rmse = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
    mae = mean_absolute_error(y_true.flatten(), y_pred.flatten())
    
    # MAPE (avoid division by zero)
    mask = y_true.flatten() != 0
    mape = np.mean(np.abs((y_true.flatten()[mask] - y_pred.flatten()[mask]) / y_true.flatten()[mask])) * 100
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }


# ============================================================================
# LOAD PRE-TRAINED PAMF-T MODEL
# ============================================================================

def load_pamft_model(checkpoint_path='checkpoints/pamft/global/best_model.pt'):
    """
    Load pre-trained PAMF-T model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Loaded model and configuration
    """
    print(f"\n{'='*60}")
    print("Loading Pre-trained PAMF-T Model")
    print(f"{'='*60}")
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model configuration from checkpoint or use defaults
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
    else:
        model_config = MODEL_CONFIG.copy()
    
    # Initialize model with configuration
    n_features = checkpoint.get('n_features', 12)  # Default feature count
    forecast_horizon = checkpoint.get('forecast_horizon', 24)
    
    model = PAMFTransformer(
        n_features=n_features,
        d_model=model_config.get('d_model', 128),
        n_heads=model_config.get('n_heads', 4),
        n_layers=model_config.get('n_layers', 4),
        d_ff=model_config.get('d_ff', 512),
        dropout=model_config.get('dropout', 0.1),
        forecast_horizon=forecast_horizon,
        quantiles=model_config.get('quantiles', [0.1, 0.5, 0.9])
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded from: {checkpoint_path}")
    print(f"✓ Training epochs: {checkpoint.get('epoch', 'N/A')}")
    best_val_loss = checkpoint.get('best_val_loss', None)
    if best_val_loss is not None:
        print(f"✓ Best validation loss: {best_val_loss:.6f}")
    
    return model, model_config


def evaluate_pamft(model, test_loader, scaler_params):
    """
    Evaluate pre-trained PAMF-T model on test set.
    
    Args:
        model: Pre-trained PAMF-T model
        test_loader: Test data loader with mask and time-gap info
        scaler_params: Dictionary with mean/std for inverse transform
        
    Returns:
        Dictionary of metrics and predictions
    """
    print(f"\n{'='*60}")
    print("Evaluating Pre-trained PAMF-T (Inference Only)")
    print(f"{'='*60}")
    
    model.eval()
    all_predictions = []
    all_targets = []
    debug_printed = False
    
    with torch.no_grad():
        for batch in test_loader:
            x = batch['X'].to(device)
            y = batch['y'].to(device)
            mask = batch['M'].to(device)
            time_gaps = batch['delta'].to(device)
            
            # Model returns dictionary: {'q10': tensor, 'q50': tensor, 'q90': tensor}
            # Use median (q50) for evaluation
            predictions_dict = model(x, mask, time_gaps)
            
            # Debug print once
            if not debug_printed:
                print(f"[DEBUG] Model output type: {type(predictions_dict)}")
                print(f"[DEBUG] Model output keys: {predictions_dict.keys()}")
                print(f"[DEBUG] q50 shape: {predictions_dict['q50'].shape}")
                print(f"[DEBUG] Normalized prediction range: [{predictions_dict['q50'].min():.4f}, {predictions_dict['q50'].max():.4f}]")
                print(f"[DEBUG] Normalized target range: [{y.min():.4f}, {y.max():.4f}]")
                debug_printed = True
            
            pred_median = predictions_dict['q50']  # Shape: (batch, horizon)
            
            all_predictions.append(pred_median.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    y_pred = np.concatenate(all_predictions, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    
    print(f"\n[DEBUG] Concatenated shapes:")
    print(f"  y_pred: {y_pred.shape}")
    print(f"  y_true: {y_true.shape}")
    
    # CRITICAL: PAMF-T targets (y) are NOT normalized in PAMFTDataset
    # Model was trained on unnormalized targets, so predictions are also unnormalized
    # DO NOT apply inverse transform - values are already in real PM2.5 units (µg/m³)
    
    print(f"\n[IMPORTANT] PAMF-T predictions and targets are ALREADY in real PM2.5 units")
    print(f"  NO inverse transform applied (targets were never normalized during training)")
    
    y_pred_original = y_pred  # Already in real units
    y_true_original = y_true  # Already in real units
    
    print(f"\n[DEBUG] Real PM2.5 values BEFORE clipping (µg/m³):")
    print(f"  Predictions - min: {y_pred_original.min():.2f}, max: {y_pred_original.max():.2f}, mean: {y_pred_original.mean():.2f}")
    print(f"  Targets - min: {y_true_original.min():.2f}, max: {y_true_original.max():.2f}, mean: {y_true_original.mean():.2f}")
    
    # Clip predictions to non-negative (handle regression noise that can produce slightly negative values)
    y_pred_original = np.clip(y_pred_original, 0, None)
    
    print(f"\n[DEBUG] Real PM2.5 values AFTER clipping (µg/m³):")
    print(f"  Predictions - min: {y_pred_original.min():.2f}, max: {y_pred_original.max():.2f}, mean: {y_pred_original.mean():.2f}")
    
    # Sanity check: PM2.5 values should be reasonable (< 2000 µg/m³)
    assert y_pred_original.max() < 2000, f"Predictions unrealistic: max={y_pred_original.max():.2f}"
    assert y_true_original.max() < 2000, f"Targets unrealistic: max={y_true_original.max():.2f}"
    
    # Compute metrics
    metrics = compute_metrics(y_true_original, y_pred_original)
    
    print(f"\n{'='*60}")
    print(f"✓ Test RMSE: {metrics['RMSE']:.4f} µg/m³")
    print(f"✓ Test MAE: {metrics['MAE']:.4f} µg/m³")
    print(f"✓ Test MAPE: {metrics['MAPE']:.2f}%")
    print(f"{'='*60}")
    
    return metrics, y_pred_original, y_true_original


# ============================================================================
# MAIN COMPARISON PIPELINE
# ============================================================================

def run_baseline_comparison():
    """
    Main function to run complete baseline comparison.
    """
    print("\n" + "="*80)
    print("BASELINE COMPARISON PIPELINE FOR PM2.5 FORECASTING")
    print("="*80)
    print(f"Date: February 12, 2026")
    print(f"Random Seed: {RANDOM_SEED}")
    print(f"Device: {device}")
    print("="*80)
    
    # ========================================================================
    # 1. LOAD DATA
    # ========================================================================
    print("\n[Step 1] Loading Data...")
    df = pd.read_csv('air_quality_model_ready.csv')
    print(f"✓ Loaded {len(df)} samples from air_quality_model_ready.csv")
    
    # ========================================================================
    # 2. EVALUATE PRE-TRAINED PAMF-T (INFERENCE ONLY)
    # ========================================================================
    print("\n[Step 2] Evaluating Pre-trained PAMF-T Model...")
    
    # Load PAMF-T model
    pamft_model, pamft_config = load_pamft_model()
    
    # Prepare PAMF-T data (with mask and time-gap embeddings)
    print("Preparing PAMF-T dataset with missingness awareness...")
    pamft_dataset = MissingnessAwareDataset(
        df=df,
        target_col='PM2.5',
        feature_cols=['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene'],
        input_window=48,
        forecast_horizon=24,
        train_ratio=0.7,
        val_ratio=0.15
    )
    
    # Create test sequences
    X_test, M_test, delta_test, y_test_pamft, y_mask_test = pamft_dataset.create_sequences('test')
    
    # Load normalization stats from training metadata (CRITICAL: use exact same scaler)
    metadata_path = Path('checkpoints/pamft/global/metadata.json')
    print(f"✓ Loading normalization from training metadata: {metadata_path}")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    mean = np.array(metadata['mean'])
    std = np.array(metadata['std'])
    feature_cols_from_training = metadata['feature_cols']
    
    print(f"✓ Using EXACT normalization from training:")
    print(f"  Mean[PM2.5]: {mean[0]:.2f}")
    print(f"  Std[PM2.5]: {std[0]:.2f}")
    
    # Create PyTorch dataset and loader
    from pamft_data_preprocessing import PAMFTDataset
    test_dataset_pamft = PAMFTDataset(X_test, M_test, delta_test, y_test_pamft, y_mask_test, mean, std)
    test_loader_pamft = DataLoader(test_dataset_pamft, batch_size=32, shuffle=False)
    
    # Store scaler params for inverse transform (PM2.5 is first feature)
    pm25_mean = mean[0]
    pm25_std = std[0]
    scaler_params = {'PM2.5': {'mean': pm25_mean, 'std': pm25_std}}
    
    # Evaluate PAMF-T (inference only, no training)
    pamft_metrics, pamft_pred, pamft_true = evaluate_pamft(
        pamft_model, 
        test_loader_pamft,
        scaler_params
    )
    
    # ========================================================================
    # 3. PREPARE DATA FOR BASELINES (SIMPLE IMPUTATION)
    # ========================================================================
    print("\n[Step 3] Preparing Data for Baseline Models...")
    print("Imputation method: Forward-fill + Mean-fill (no mask embeddings)")
    
    baseline_preprocessor = BaselineDataPreprocessor(
        input_window=48,
        forecast_horizon=24
    )
    baseline_data = baseline_preprocessor.fit_transform(df, target_col='PM2.5')
    
    X_train = baseline_data['X_train']
    y_train = baseline_data['y_train']
    X_val = baseline_data['X_val']
    y_val = baseline_data['y_val']
    X_test = baseline_data['X_test']
    y_test = baseline_data['y_test']
    
    print(f"✓ Train samples: {len(X_train)}")
    print(f"✓ Validation samples: {len(X_val)}")
    print(f"✓ Test samples: {len(X_test)}")
    print(f"✓ Input features: {X_train.shape[2]}")
    
    # Inverse transform test targets for evaluation
    y_test_original = baseline_preprocessor.inverse_transform(y_test, 'PM2.5')
    
    # ========================================================================
    # 4. TRAIN AND EVALUATE BASELINES
    # ========================================================================
    results = {}
    predictions = {}
    
    # Model 1: Persistence
    print("\n[Step 4.1] Evaluating Persistence Baseline...")
    persistence = PersistenceModel(forecast_horizon=24)
    persistence.fit(X_train, y_train)
    persistence_pred = persistence.predict(X_test)
    persistence_pred_original = baseline_preprocessor.inverse_transform(persistence_pred, 'PM2.5')
    persistence_metrics = compute_metrics(y_test_original, persistence_pred_original)
    results['Persistence'] = persistence_metrics
    predictions['Persistence'] = persistence_pred_original
    print(f"✓ RMSE: {persistence_metrics['RMSE']:.4f}, MAE: {persistence_metrics['MAE']:.4f}, MAPE: {persistence_metrics['MAPE']:.2f}%")
    
    # Model 2: Linear Regression
    print("\n[Step 4.2] Training Linear Regression...")
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    lr_model = LinearRegression()
    lr_model.fit(X_train_flat, y_train)
    lr_pred = lr_model.predict(X_test_flat)
    lr_pred_original = baseline_preprocessor.inverse_transform(lr_pred, 'PM2.5')
    lr_metrics = compute_metrics(y_test_original, lr_pred_original)
    results['Linear Regression'] = lr_metrics
    predictions['Linear Regression'] = lr_pred_original
    print(f"✓ RMSE: {lr_metrics['RMSE']:.4f}, MAE: {lr_metrics['MAE']:.4f}, MAPE: {lr_metrics['MAPE']:.2f}%")
    
    # Model 3: Random Forest
    print("\n[Step 4.3] Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1)
    
    # Train on each horizon separately for efficiency
    rf_predictions = []
    for h in range(24):
        print(f"  Training horizon {h+1}/24...", end='\r')
        rf_model.fit(X_train_flat, y_train[:, h])
        rf_predictions.append(rf_model.predict(X_test_flat))
    print()
    
    rf_pred = np.column_stack(rf_predictions)
    rf_pred_original = baseline_preprocessor.inverse_transform(rf_pred, 'PM2.5')
    rf_metrics = compute_metrics(y_test_original, rf_pred_original)
    results['Random Forest'] = rf_metrics
    predictions['Random Forest'] = rf_pred_original
    print(f"✓ RMSE: {rf_metrics['RMSE']:.4f}, MAE: {rf_metrics['MAE']:.4f}, MAPE: {rf_metrics['MAPE']:.2f}%")
    
    # Prepare PyTorch dataloaders for deep learning models
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    input_dim = X_train.shape[2]
    
    # Model 4: LSTM
    print("\n[Step 4.4] Training LSTM Baseline...")
    lstm_model = LSTMBaseline(input_dim=input_dim, hidden_dim=128, num_layers=2, forecast_horizon=24)
    lstm_model, lstm_history = train_pytorch_model(lstm_model, train_loader, val_loader, num_epochs=50, lr=0.001, model_name="LSTM")
    
    lstm_model.eval()
    lstm_predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            pred = lstm_model(X_batch)
            lstm_predictions.append(pred.cpu().numpy())
    lstm_pred = np.concatenate(lstm_predictions, axis=0)
    lstm_pred_original = baseline_preprocessor.inverse_transform(lstm_pred, 'PM2.5')
    lstm_metrics = compute_metrics(y_test_original, lstm_pred_original)
    results['LSTM'] = lstm_metrics
    predictions['LSTM'] = lstm_pred_original
    print(f"✓ RMSE: {lstm_metrics['RMSE']:.4f}, MAE: {lstm_metrics['MAE']:.4f}, MAPE: {lstm_metrics['MAPE']:.2f}%")
    
    # Model 5: GRU
    print("\n[Step 4.5] Training GRU Baseline...")
    gru_model = GRUBaseline(input_dim=input_dim, hidden_dim=128, num_layers=2, forecast_horizon=24)
    gru_model, gru_history = train_pytorch_model(gru_model, train_loader, val_loader, num_epochs=50, lr=0.001, model_name="GRU")
    
    gru_model.eval()
    gru_predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            pred = gru_model(X_batch)
            gru_predictions.append(pred.cpu().numpy())
    gru_pred = np.concatenate(gru_predictions, axis=0)
    gru_pred_original = baseline_preprocessor.inverse_transform(gru_pred, 'PM2.5')
    gru_metrics = compute_metrics(y_test_original, gru_pred_original)
    results['GRU'] = gru_metrics
    predictions['GRU'] = gru_pred_original
    print(f"✓ RMSE: {gru_metrics['RMSE']:.4f}, MAE: {gru_metrics['MAE']:.4f}, MAPE: {gru_metrics['MAPE']:.2f}%")
    
    # Model 6: Vanilla Transformer
    print("\n[Step 4.6] Training Vanilla Transformer Baseline...")
    vanilla_transformer = VanillaTransformer(input_dim=input_dim, d_model=128, nhead=8, num_layers=4, forecast_horizon=24)
    vanilla_transformer, transformer_history = train_pytorch_model(
        vanilla_transformer, train_loader, val_loader, num_epochs=50, lr=0.0005, model_name="Vanilla Transformer"
    )
    
    vanilla_transformer.eval()
    transformer_predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            pred = vanilla_transformer(X_batch)
            transformer_predictions.append(pred.cpu().numpy())
    transformer_pred = np.concatenate(transformer_predictions, axis=0)
    transformer_pred_original = baseline_preprocessor.inverse_transform(transformer_pred, 'PM2.5')
    transformer_metrics = compute_metrics(y_test_original, transformer_pred_original)
    results['Vanilla Transformer'] = transformer_metrics
    predictions['Vanilla Transformer'] = transformer_pred_original
    print(f"✓ RMSE: {transformer_metrics['RMSE']:.4f}, MAE: {transformer_metrics['MAE']:.4f}, MAPE: {transformer_metrics['MAPE']:.2f}%")
    
    # Add PAMF-T results
    results['PAMF-T (Pre-trained)'] = pamft_metrics
    predictions['PAMF-T (Pre-trained)'] = pamft_pred
    
    # ========================================================================
    # 5. PRINT COMPARISON TABLE
    # ========================================================================
    print("\n" + "="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    print(f"{'Model':<25} {'RMSE':<12} {'MAE':<12} {'MAPE (%)':<12}")
    print("-"*80)
    
    # Sort by RMSE
    sorted_results = sorted(results.items(), key=lambda x: x[1]['RMSE'])
    
    for model_name, metrics in sorted_results:
        marker = "★" if model_name == sorted_results[0][0] else " "
        print(f"{marker} {model_name:<23} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.2f}")
    
    print("="*80)
    print(f"★ Best model: {sorted_results[0][0]}")
    print(f"Improvement over persistence: {((persistence_metrics['RMSE'] - sorted_results[0][1]['RMSE']) / persistence_metrics['RMSE'] * 100):.2f}%")
    
    # ========================================================================
    # 6. SAVE RESULTS TO CSV
    # ========================================================================
    print("\n[Step 5] Saving Results...")
    results_df = pd.DataFrame(results).T
    results_df.index.name = 'Model'
    results_df.to_csv('results/baseline_comparison_results.csv')
    print("✓ Results saved to: results/baseline_comparison_results.csv")
    
    # Save detailed results with methodology
    with open('results/baseline_comparison_report.txt', 'w') as f:
        f.write("BASELINE COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Date: February 12, 2026\n")
        f.write(f"Random Seed: {RANDOM_SEED}\n")
        f.write(f"Device: {device}\n\n")
        
        f.write("METHODOLOGY:\n")
        f.write("-"*80 + "\n")
        f.write("Dataset: air_quality_model_ready.csv\n")
        f.write("Data Split: 70% Train, 15% Validation, 15% Test\n")
        f.write("Input Window: 48 hours\n")
        f.write("Forecast Horizon: 24 hours\n\n")
        
        f.write("Missing Data Handling:\n")
        f.write("  - PAMF-T: Mask + Time-gap embeddings (learned representations)\n")
        f.write("  - Baselines: Forward-fill + Mean-fill (simple imputation)\n\n")
        
        f.write("Model Details:\n")
        f.write("  1. PAMF-T: Pre-trained model (INFERENCE ONLY, not retrained)\n")
        f.write("  2. Persistence: Last-value baseline\n")
        f.write("  3. Linear Regression: Multivariate linear model\n")
        f.write("  4. Random Forest: 100 trees, max_depth=10\n")
        f.write("  5. LSTM: 2 layers, 128 hidden units, dropout=0.2\n")
        f.write("  6. GRU: 2 layers, 128 hidden units, dropout=0.2\n")
        f.write("  7. Vanilla Transformer: 4 layers, 8 heads, d_model=128\n\n")
        
        f.write("RESULTS:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Model':<25} {'RMSE':<12} {'MAE':<12} {'MAPE (%)':<12}\n")
        f.write("-"*80 + "\n")
        for model_name, metrics in sorted_results:
            marker = "★" if model_name == sorted_results[0][0] else " "
            f.write(f"{marker} {model_name:<23} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.2f}\n")
        f.write("="*80 + "\n")
    
    print("✓ Detailed report saved to: results/baseline_comparison_report.txt")
    
    # ========================================================================
    # 7. PLOT COMPARISON BAR CHART
    # ========================================================================
    print("\n[Step 6] Generating Visualization...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Model Comparison: PM2.5 Forecasting Performance', fontsize=16, fontweight='bold')
    
    models = list(results.keys())
    rmse_values = [results[m]['RMSE'] for m in models]
    mae_values = [results[m]['MAE'] for m in models]
    mape_values = [results[m]['MAPE'] for m in models]
    
    # Color PAMF-T differently
    colors = ['#e74c3c' if 'PAMF-T' in m else '#3498db' for m in models]
    
    # RMSE plot
    axes[0].bar(range(len(models)), rmse_values, color=colors, alpha=0.8, edgecolor='black')
    axes[0].set_xticks(range(len(models)))
    axes[0].set_xticklabels(models, rotation=45, ha='right')
    axes[0].set_ylabel('RMSE', fontsize=12, fontweight='bold')
    axes[0].set_title('Root Mean Squared Error', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(rmse_values):
        axes[0].text(i, v + 1, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
    
    # MAE plot
    axes[1].bar(range(len(models)), mae_values, color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=45, ha='right')
    axes[1].set_ylabel('MAE', fontsize=12, fontweight='bold')
    axes[1].set_title('Mean Absolute Error', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(mae_values):
        axes[1].text(i, v + 0.5, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
    
    # MAPE plot
    axes[2].bar(range(len(models)), mape_values, color=colors, alpha=0.8, edgecolor='black')
    axes[2].set_xticks(range(len(models)))
    axes[2].set_xticklabels(models, rotation=45, ha='right')
    axes[2].set_ylabel('MAPE (%)', fontsize=12, fontweight='bold')
    axes[2].set_title('Mean Absolute Percentage Error', fontsize=12)
    axes[2].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(mape_values):
        axes[2].text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('results/baseline_comparison_chart.png', dpi=300, bbox_inches='tight')
    print("✓ Visualization saved to: results/baseline_comparison_chart.png")
    
    # ========================================================================
    # 8. PLOT SAMPLE PREDICTIONS
    # ========================================================================
    print("\n[Step 7] Generating Sample Predictions Plot...")
    
    # Select a random sample from test set
    sample_idx = np.random.randint(0, len(y_test_original))
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Plot ground truth
    hours = np.arange(1, 25)
    ax.plot(hours, y_test_original[sample_idx], 'ko-', label='Ground Truth', linewidth=2, markersize=6)
    
    # Plot predictions from each model
    for model_name, pred in predictions.items():
        if 'PAMF-T' in model_name:
            ax.plot(hours, pred[sample_idx], 's--', label=model_name, linewidth=2, markersize=5)
        else:
            ax.plot(hours, pred[sample_idx], 'o-', label=model_name, alpha=0.6)
    
    ax.set_xlabel('Forecast Horizon (hours)', fontsize=12, fontweight='bold')
    ax.set_ylabel('PM2.5 Concentration (µg/m³)', fontsize=12, fontweight='bold')
    ax.set_title(f'Sample Forecast Comparison (Test Sample #{sample_idx})', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/baseline_sample_predictions.png', dpi=300, bbox_inches='tight')
    print("✓ Sample predictions plot saved to: results/baseline_sample_predictions.png")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("COMPARISON PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nKey Findings:")
    print(f"1. Best Model: {sorted_results[0][0]}")
    print(f"   - RMSE: {sorted_results[0][1]['RMSE']:.4f}")
    print(f"   - MAE: {sorted_results[0][1]['MAE']:.4f}")
    print(f"   - MAPE: {sorted_results[0][1]['MAPE']:.2f}%")
    print(f"\n2. PAMF-T Performance:")
    print(f"   - Rank: {[m[0] for m in sorted_results].index('PAMF-T (Pre-trained)') + 1} out of {len(sorted_results)}")
    print(f"   - RMSE: {pamft_metrics['RMSE']:.4f}")
    
    if sorted_results[0][0] == 'PAMF-T (Pre-trained)':
        print(f"\n3. PAMF-T outperforms all baselines!")
        improvement = ((sorted_results[1][1]['RMSE'] - pamft_metrics['RMSE']) / sorted_results[1][1]['RMSE'] * 100)
        print(f"   Improvement over best baseline: {improvement:.2f}%")
    
    print("\n" + "="*80)
    
    return results, predictions


if __name__ == '__main__':
    results, predictions = run_baseline_comparison()
