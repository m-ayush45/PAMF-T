"""
PAMF-T Data Preprocessing Module
==================================
Implements sliding window generation with missingness-aware features:
- X: raw values (NaN allowed)
- M: missingness masks
- Δ: time-since-last-observed

Supports both global and city-wise training modes.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
import torch
from torch.utils.data import Dataset, DataLoader


class MissingnessAwareDataset:
    """
    Sliding window dataset with provenance tracking for missing values.
    Supports city-wise data filtering to prevent sequence mixing across cities.
    """
    
    def __init__(
        self, 
        df: pd.DataFrame, 
        target_col: str = 'PM2.5',
        feature_cols: List[str] = None,
        input_window: int = 48,
        forecast_horizon: int = 24,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        city_col: Optional[str] = None,
        city_name: Optional[str] = None
    ):
        """
        Args:
            df: DataFrame with datetime index and air quality features
            target_col: Column to forecast
            feature_cols: Input features (if None, use all numeric columns)
            input_window: T = lookback hours
            forecast_horizon: H = forecast hours
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            city_col: Name of city column (if city-wise mode)
            city_name: Specific city to filter (if None, use all data)
        """
        # Filter by city if specified
        if city_col and city_name:
            if city_col not in df.columns:
                raise ValueError(f"City column '{city_col}' not found in DataFrame")
            df = df[df[city_col] == city_name].copy()
            print(f"Filtered data for city: {city_name}")
        
        self.df = df.copy()
        self.target_col = target_col
        self.input_window = input_window
        self.forecast_horizon = forecast_horizon
        self.city_col = city_col
        self.city_name = city_name
        
        # Select feature columns
        if feature_cols is None:
            self.feature_cols = [col for col in df.select_dtypes(include=[np.number]).columns]
        else:
            self.feature_cols = feature_cols
        
        # Ensure target is in features
        if self.target_col not in self.feature_cols:
            self.feature_cols.append(self.target_col)
        
        self.n_features = len(self.feature_cols)
        
        # Split data
        n = len(df)
        self.train_end = int(n * train_ratio)
        self.val_end = int(n * (train_ratio + val_ratio))
        
        city_info = f" (City: {city_name})" if city_name else ""
        print(f"Dataset initialized{city_info}:")
        print(f"  Total samples: {n}")
        print(f"  Train: 0-{self.train_end}")
        print(f"  Val: {self.train_end}-{self.val_end}")
        print(f"  Test: {self.val_end}-{n}")
        print(f"  Features: {self.n_features}")
        
    def compute_time_gap(self, X: np.ndarray) -> np.ndarray:
        """
        Compute time-since-last-observed (Δ) for each feature.
        
        Args:
            X: (seq_len, n_features) array with NaNs
            
        Returns:
            delta: (seq_len, n_features) time gaps
        """
        seq_len, n_features = X.shape
        delta = np.zeros_like(X, dtype=np.float32)
        
        for f in range(n_features):
            time_since_last = 0
            for t in range(seq_len):
                if np.isnan(X[t, f]):
                    time_since_last += 1
                else:
                    time_since_last = 0
                delta[t, f] = time_since_last
        
        return delta
    
    def create_sequences(self, split: str = 'train') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate sliding window sequences with missingness awareness.
        
        Args:
            split: 'train', 'val', or 'test'
            
        Returns:
            X: (n_samples, T, n_features) - raw values with NaNs
            M: (n_samples, T, n_features) - missingness masks (1=observed)
            delta: (n_samples, T, n_features) - time gaps
            y: (n_samples, H) - target values
            y_mask: (n_samples, H) - target missingness mask
        """
        # Select split
        if split == 'train':
            data = self.df.iloc[:self.train_end]
        elif split == 'val':
            data = self.df.iloc[self.train_end:self.val_end]
        else:  # test
            data = self.df.iloc[self.val_end:]
        
        # Extract values
        values = data[self.feature_cols].values  # (n, n_features)
        target_idx = self.feature_cols.index(self.target_col)
        
        # Generate sequences
        X_list, M_list, delta_list, y_list, y_mask_list = [], [], [], [], []
        
        total_window = self.input_window + self.forecast_horizon
        n_sequences = len(data) - total_window + 1
        
        for i in range(n_sequences):
            # Input window
            X_window = values[i:i + self.input_window]  # (T, n_features)
            
            # Missingness mask
            M_window = (~np.isnan(X_window)).astype(np.float32)
            
            # Time gaps
            delta_window = self.compute_time_gap(X_window)
            
            # Target window (PM2.5 only)
            y_window = values[i + self.input_window:i + total_window, target_idx]  # (H,)
            y_mask_window = (~np.isnan(y_window)).astype(np.float32)
            
            X_list.append(X_window)
            M_list.append(M_window)
            delta_list.append(delta_window)
            y_list.append(y_window)
            y_mask_list.append(y_mask_window)
        
        X = np.stack(X_list)  # (n_samples, T, n_features)
        M = np.stack(M_list)
        delta = np.stack(delta_list)
        y = np.stack(y_list)  # (n_samples, H)
        y_mask = np.stack(y_mask_list)
        
        print(f"{split} sequences: {X.shape[0]}")
        print(f"  Input missingness: {(M == 0).mean():.2%}")
        print(f"  Target missingness: {(y_mask == 0).mean():.2%}")
        
        return X, M, delta, y, y_mask
    
    def normalize(self, X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute normalization statistics from training data (ignoring NaNs).
        
        Returns:
            mean: (n_features,)
            std: (n_features,)
        """
        mean = np.nanmean(X_train.reshape(-1, X_train.shape[-1]), axis=0)
        std = np.nanstd(X_train.reshape(-1, X_train.shape[-1]), axis=0)
        std = np.where(std < 1e-6, 1.0, std)  # Avoid division by zero
        
        return mean, std


class PAMFTDataset(Dataset):
    """PyTorch Dataset for PAMF-T model."""
    
    def __init__(self, X: np.ndarray, M: np.ndarray, delta: np.ndarray, 
                 y: np.ndarray, y_mask: np.ndarray,
                 mean: np.ndarray, std: np.ndarray):
        """
        Args:
            X: (n_samples, T, n_features) - raw values
            M: (n_samples, T, n_features) - missingness masks
            delta: (n_samples, T, n_features) - time gaps
            y: (n_samples, H) - targets
            y_mask: (n_samples, H) - target masks
            mean: (n_features,) - normalization mean
            std: (n_features,) - normalization std
        """
        # Zero-fill NaNs for forward pass (but keep M and delta!)
        X_filled = np.nan_to_num(X, nan=0.0)
        
        # Normalize
        X_norm = (X_filled - mean) / std
        
        # Log-transform time gaps
        delta_norm = np.log1p(delta)
        
        self.X = torch.FloatTensor(X_norm)
        self.M = torch.FloatTensor(M)
        self.delta = torch.FloatTensor(delta_norm)
        self.y = torch.FloatTensor(y)
        self.y_mask = torch.FloatTensor(y_mask)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return {
            'X': self.X[idx],
            'M': self.M[idx],
            'delta': self.delta[idx],
            'y': self.y[idx],
            'y_mask': self.y_mask[idx]
        }


def create_dataloaders(
    csv_path: str,
    batch_size: int = 64,
    num_workers: int = 0,
    input_window: int = 48,
    forecast_horizon: int = 24,
    target_col: str = 'PM2.5',
    feature_cols: List[str] = None,
    city_col: Optional[str] = None,
    city_name: Optional[str] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create train/val/test dataloaders from CSV file.
    
    Args:
        csv_path: Path to CSV file
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        input_window: Input sequence length (hours)
        forecast_horizon: Forecast sequence length (hours)
        target_col: Target column name
        feature_cols: List of feature columns
        city_col: Column name for city information (enables city-wise mode)
        city_name: Specific city to filter (if None, use all data)
    
    Returns:
        train_loader, val_loader, test_loader, metadata
    """
    # Load data
    print("Loading data...")
    df = pd.read_csv(csv_path, parse_dates=['Datetime'] if 'Datetime' in pd.read_csv(csv_path, nrows=1).columns else None)
    
    # If no datetime, assume hourly
    if 'Datetime' not in df.columns and 'datetime' not in df.columns:
        df['Datetime'] = pd.date_range(start='2020-01-01', periods=len(df), freq='H')
    
    if 'Datetime' in df.columns:
        df.set_index('Datetime', inplace=True)
    
    # Use default features if not specified
    if feature_cols is None:
        feature_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
        feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Initialize dataset generator
    dataset = MissingnessAwareDataset(
        df=df,
        target_col=target_col,
        feature_cols=feature_cols,
        input_window=input_window,
        forecast_horizon=forecast_horizon,
        city_col=city_col,
        city_name=city_name
    )
    
    # Generate sequences
    X_train, M_train, delta_train, y_train, y_mask_train = dataset.create_sequences('train')
    X_val, M_val, delta_val, y_val, y_mask_val = dataset.create_sequences('val')
    X_test, M_test, delta_test, y_test, y_mask_test = dataset.create_sequences('test')
    
    # Normalize
    mean, std = dataset.normalize(X_train)
    
    # Create PyTorch datasets
    train_dataset = PAMFTDataset(X_train, M_train, delta_train, y_train, y_mask_train, mean, std)
    val_dataset = PAMFTDataset(X_val, M_val, delta_val, y_val, y_mask_val, mean, std)
    test_dataset = PAMFTDataset(X_test, M_test, delta_test, y_test, y_mask_test, mean, std)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    metadata = {
        'n_features': dataset.n_features,
        'feature_cols': dataset.feature_cols,
        'target_col': target_col,
        'input_window': input_window,
        'forecast_horizon': forecast_horizon,
        'mean': mean,
        'std': std,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'test_samples': len(test_dataset),
        'city_name': city_name  # Include city info in metadata
    }
    
    return train_loader, val_loader, test_loader, metadata


def get_available_cities(csv_path: str, city_col: str = 'City') -> List[str]:
    """
    Get list of unique cities in the dataset.
    
    Args:
        csv_path: Path to CSV file
        city_col: Name of city column
        
    Returns:
        List of city names
    """
    df = pd.read_csv(csv_path, usecols=[city_col])
    cities = sorted(df[city_col].unique())
    return cities


if __name__ == '__main__':
    # Test
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        csv_path='air_quality_model_ready.csv',
        batch_size=32
    )
    
    print("\nMetadata:", metadata)
    
    # Check one batch
    batch = next(iter(train_loader))
    print("\nBatch shapes:")
    for k, v in batch.items():
        print(f"  {k}: {v.shape}")
