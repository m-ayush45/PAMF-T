"""
Missingness Stress-Testing Module
==================================
Simulate different missingness patterns:
- MCAR: Missing Completely At Random
- Block outage: Consecutive sensor failures
- Test at multiple severity levels
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
import torch
from torch.utils.data import DataLoader
from copy import deepcopy


class MissingnessSimulator:
    """Simulate different missingness patterns."""
    
    def __init__(self, random_seed: int = 42):
        """
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def apply_mcar(self, data: np.ndarray, missing_rate: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply Missing Completely At Random (MCAR) pattern.
        
        Args:
            data: (n_samples, seq_len, n_features) or (n_samples, seq_len)
            missing_rate: Fraction of values to remove (0-1)
            
        Returns:
            corrupted_data: Data with missing values (NaN)
            mask: Binary mask (1=removed, 0=kept)
        """
        shape = data.shape
        corrupted = data.copy()
        
        # Generate random mask
        mask = np.random.rand(*shape) < missing_rate
        
        # Apply mask
        corrupted[mask] = np.nan
        
        return corrupted, mask.astype(np.float32)
    
    def apply_block_outage(
        self, 
        data: np.ndarray, 
        missing_rate: float,
        block_size: int = 12
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply block sensor outage (consecutive missing values).
        
        Args:
            data: (n_samples, seq_len, n_features) or (n_samples, seq_len)
            missing_rate: Target fraction of values to remove
            block_size: Length of consecutive missing blocks
            
        Returns:
            corrupted_data: Data with missing blocks
            mask: Binary mask (1=removed, 0=kept)
        """
        corrupted = data.copy()
        mask = np.zeros_like(data, dtype=np.float32)
        
        if len(data.shape) == 3:
            n_samples, seq_len, n_features = data.shape
            
            # Calculate number of blocks needed
            n_values = n_samples * seq_len * n_features
            n_blocks = int(n_values * missing_rate / block_size)
            
            for _ in range(n_blocks):
                # Random sample and feature
                sample_idx = np.random.randint(n_samples)
                feature_idx = np.random.randint(n_features)
                
                # Random start position
                start = np.random.randint(0, max(1, seq_len - block_size))
                end = min(start + block_size, seq_len)
                
                # Apply block
                corrupted[sample_idx, start:end, feature_idx] = np.nan
                mask[sample_idx, start:end, feature_idx] = 1.0
        
        else:  # 2D
            n_samples, seq_len = data.shape
            n_values = n_samples * seq_len
            n_blocks = int(n_values * missing_rate / block_size)
            
            for _ in range(n_blocks):
                sample_idx = np.random.randint(n_samples)
                start = np.random.randint(0, max(1, seq_len - block_size))
                end = min(start + block_size, seq_len)
                
                corrupted[sample_idx, start:end] = np.nan
                mask[sample_idx, start:end] = 1.0
        
        return corrupted, mask
    
    def apply_feature_dropout(
        self, 
        data: np.ndarray, 
        missing_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Drop entire features randomly.
        
        Args:
            data: (n_samples, seq_len, n_features)
            missing_rate: Fraction of features to drop per sample
            
        Returns:
            corrupted_data: Data with missing features
            mask: Binary mask
        """
        n_samples, seq_len, n_features = data.shape
        corrupted = data.copy()
        mask = np.zeros_like(data, dtype=np.float32)
        
        for i in range(n_samples):
            # Randomly select features to drop
            n_drop = int(n_features * missing_rate)
            drop_features = np.random.choice(n_features, size=n_drop, replace=False)
            
            # Drop selected features
            corrupted[i, :, drop_features] = np.nan
            mask[i, :, drop_features] = 1.0
        
        return corrupted, mask


class StressTester:
    """Test model robustness under varying missingness."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            model: Trained PAMF-T model
            device: Device to run on
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.simulator = MissingnessSimulator()
    
    @torch.no_grad()
    def test_severity_levels(
        self,
        test_loader: DataLoader,
        severity_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        missingness_type: str = 'mcar',
        block_size: int = 12
    ) -> Dict[float, Dict[str, float]]:
        """
        Test model at different missingness severity levels.
        
        Args:
            test_loader: Test dataloader
            severity_levels: List of missing rates to test
            missingness_type: 'mcar', 'block', or 'feature'
            block_size: Block size for block outage
            
        Returns:
            results: Dict mapping severity -> metrics
        """
        results = {}
        
        print(f"\nStress-testing with {missingness_type} missingness:")
        
        for severity in severity_levels:
            print(f"\n  Testing severity: {severity:.0%}")
            
            metrics = self._evaluate_with_corruption(
                test_loader, 
                severity, 
                missingness_type,
                block_size
            )
            
            results[severity] = metrics
            
            print(f"    RMSE: {metrics['rmse']:.2f}")
            print(f"    MAE:  {metrics['mae']:.2f}")
        
        return results
    
    def _evaluate_with_corruption(
        self,
        test_loader: DataLoader,
        missing_rate: float,
        missingness_type: str,
        block_size: int
    ) -> Dict[str, float]:
        """Evaluate model with corrupted inputs."""
        all_preds = []
        all_targets = []
        all_masks = []
        
        for batch in test_loader:
            # Get original data
            X = batch['X'].numpy()
            M = batch['M'].numpy()
            delta = batch['delta'].numpy()
            y = batch['y'].numpy()
            y_mask = batch['y_mask'].numpy()
            
            # Apply corruption to inputs
            if missingness_type == 'mcar':
                X_corrupted, corruption_mask = self.simulator.apply_mcar(X, missing_rate)
            elif missingness_type == 'block':
                X_corrupted, corruption_mask = self.simulator.apply_block_outage(
                    X, missing_rate, block_size
                )
            elif missingness_type == 'feature':
                X_corrupted, corruption_mask = self.simulator.apply_feature_dropout(
                    X, missing_rate
                )
            else:
                raise ValueError(f"Unknown missingness type: {missingness_type}")
            
            # Update mask
            M_corrupted = (~np.isnan(X_corrupted)).astype(np.float32)
            
            # Recompute time gaps
            delta_corrupted = self._recompute_delta(X_corrupted)
            
            # Zero-fill and normalize (using original stats from dataloader)
            X_filled = np.nan_to_num(X_corrupted, nan=0.0)
            
            # Convert to tensors
            X_tensor = torch.FloatTensor(X_filled).to(self.device)
            M_tensor = torch.FloatTensor(M_corrupted).to(self.device)
            delta_tensor = torch.FloatTensor(np.log1p(delta_corrupted)).to(self.device)
            
            # Forward pass
            predictions = self.model(X_tensor, M_tensor, delta_tensor)
            
            # Save predictions
            all_preds.append(predictions['q50'].cpu().numpy())
            all_targets.append(y)
            all_masks.append(y_mask)
        
        # Concatenate
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)
        masks = np.concatenate(all_masks)
        
        # Compute metrics on observed targets only
        valid = masks == 1
        
        rmse = np.sqrt(np.mean((preds[valid] - targets[valid]) ** 2))
        mae = np.mean(np.abs(preds[valid] - targets[valid]))
        
        # Convert to Python float for JSON serialization
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'n_samples': int(valid.sum())
        }
    
    def _recompute_delta(self, X: np.ndarray) -> np.ndarray:
        """Recompute time-since-last-observed for corrupted data."""
        n_samples, seq_len, n_features = X.shape
        delta = np.zeros_like(X, dtype=np.float32)
        
        for i in range(n_samples):
            for f in range(n_features):
                time_since_last = 0
                for t in range(seq_len):
                    if np.isnan(X[i, t, f]):
                        time_since_last += 1
                    else:
                        time_since_last = 0
                    delta[i, t, f] = time_since_last
        
        return delta
    
    def compare_missingness_types(
        self,
        test_loader: DataLoader,
        severity_levels: List[float] = [0.1, 0.2, 0.4, 0.6]
    ) -> Dict[str, Dict[float, Dict[str, float]]]:
        """
        Compare model performance across different missingness patterns.
        
        Returns:
            results: Nested dict {missingness_type -> {severity -> metrics}}
        """
        results = {}
        
        for miss_type in ['mcar', 'block', 'feature']:
            print(f"\n{'='*60}")
            print(f"Testing {miss_type.upper()} missingness")
            print('='*60)
            
            results[miss_type] = self.test_severity_levels(
                test_loader,
                severity_levels,
                missingness_type=miss_type
            )
        
        return results


def create_stress_tester(model: torch.nn.Module, device: str = None) -> StressTester:
    """
    Factory function to create stress tester.
    
    Args:
        model: Trained model
        device: Device to run on
        
    Returns:
        tester: StressTester instance
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return StressTester(model=model, device=device)


if __name__ == '__main__':
    from pamft_model import create_model
    from pamft_data_preprocessing import create_dataloaders
    
    # Load data
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        csv_path='air_quality_model_ready.csv',
        batch_size=64
    )
    
    # Create and load model
    model = create_model(n_features=metadata['n_features'])
    # model.load_state_dict(torch.load('checkpoints/pamft/best_model.pt')['model_state_dict'])
    
    # Create stress tester
    tester = create_stress_tester(model)
    
    # Run stress tests
    results = tester.compare_missingness_types(
        test_loader,
        severity_levels=[0.1, 0.2, 0.4, 0.6]
    )
    
    print("\n" + "="*60)
    print("STRESS TEST SUMMARY")
    print("="*60)
    
    for miss_type, severity_results in results.items():
        print(f"\n{miss_type.upper()}:")
        for severity, metrics in severity_results.items():
            print(f"  {severity:.0%}: RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}")
