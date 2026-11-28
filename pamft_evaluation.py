"""
PAMF-T Evaluation and Visualization Module
===========================================
Comprehensive evaluation metrics and publication-quality visualizations:
- MAE, RMSE, pinball loss
- Exceedance probability estimation
- Reliability calibration curves
- Missingness heatmaps
- Quantile fan charts
- Stress-test degradation curves
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader
from scipy import stats
from pathlib import Path


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class PAMFTEvaluator:
    """Comprehensive evaluation for PAMF-T model."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        quantiles: List[float] = [0.1, 0.5, 0.9]
    ):
        """
        Args:
            model: Trained PAMF-T model
            device: Device to run on
            quantiles: Quantiles predicted by model
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.quantiles = quantiles
    
    @torch.no_grad()
    def predict(self, data_loader: DataLoader) -> Dict[str, np.ndarray]:
        """
        Generate predictions on dataset.
        
        Returns:
            results: Dict with predictions, targets, masks
        """
        all_q10, all_q50, all_q90 = [], [], []
        all_targets = []
        all_masks = []
        all_X, all_M = [], []
        
        for batch in data_loader:
            X = batch['X'].to(self.device)
            M = batch['M'].to(self.device)
            delta = batch['delta'].to(self.device)
            y = batch['y']
            y_mask = batch['y_mask']
            
            # Predict
            predictions = self.model(X, M, delta)
            
            # Save
            all_q10.append(predictions['q10'].cpu().numpy())
            all_q50.append(predictions['q50'].cpu().numpy())
            all_q90.append(predictions['q90'].cpu().numpy())
            all_targets.append(y.numpy())
            all_masks.append(y_mask.numpy())
            all_X.append(X.cpu().numpy())
            all_M.append(M.cpu().numpy())
        
        return {
            'q10': np.concatenate(all_q10),
            'q50': np.concatenate(all_q50),
            'q90': np.concatenate(all_q90),
            'targets': np.concatenate(all_targets),
            'masks': np.concatenate(all_masks),
            'X': np.concatenate(all_X),
            'M': np.concatenate(all_M)
        }
    
    def compute_metrics(self, predictions: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Compute comprehensive metrics.
        
        Returns:
            metrics: Dict of metric values
        """
        targets = predictions['targets']
        masks = predictions['masks']
        q50 = predictions['q50']
        q10 = predictions['q10']
        q90 = predictions['q90']
        
        # Valid (observed) targets only
        valid = masks == 1
        
        # Point forecast metrics (median)
        rmse = np.sqrt(np.mean((q50[valid] - targets[valid]) ** 2))
        mae = np.mean(np.abs(q50[valid] - targets[valid]))
        mape = np.mean(np.abs((targets[valid] - q50[valid]) / (targets[valid] + 1e-8))) * 100
        
        # Pinball losses
        pinball_10 = self._pinball_loss(targets[valid], q10[valid], 0.1)
        pinball_50 = self._pinball_loss(targets[valid], q50[valid], 0.5)
        pinball_90 = self._pinball_loss(targets[valid], q90[valid], 0.9)
        
        # Interval metrics
        coverage = np.mean((targets[valid] >= q10[valid]) & (targets[valid] <= q90[valid]))
        interval_width = np.mean(q90[valid] - q10[valid])
        
        # Exceedance metrics (PM2.5 > 100)
        threshold = 100.0
        exceedance_actual = (targets[valid] > threshold).mean()
        exceedance_predicted = (q50[valid] > threshold).mean()
        
        return {
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'pinball_q10': pinball_10,
            'pinball_q50': pinball_50,
            'pinball_q90': pinball_90,
            'coverage_80': coverage,
            'interval_width': interval_width,
            'exceedance_actual': exceedance_actual,
            'exceedance_predicted': exceedance_predicted,
            'n_samples': valid.sum()
        }
    
    @staticmethod
    def _pinball_loss(y_true, y_pred, quantile):
        """Compute pinball loss for given quantile."""
        residual = y_true - y_pred
        return np.mean(np.where(residual >= 0, quantile * residual, (quantile - 1) * residual))
    
    def plot_forecast_vs_actual(
        self,
        predictions: Dict[str, np.ndarray],
        n_samples: int = 200,
        save_path: str = None
    ):
        """Plot time-series comparison with quantile fan."""
        targets = predictions['targets']
        masks = predictions['masks']
        q10 = predictions['q10']
        q50 = predictions['q50']
        q90 = predictions['q90']
        
        # Select first n_samples time points
        targets = targets[:n_samples].flatten()
        masks = masks[:n_samples].flatten()
        q10 = q10[:n_samples].flatten()
        q50 = q50[:n_samples].flatten()
        q90 = q90[:n_samples].flatten()
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        x = np.arange(len(targets))
        
        # Plot actual (only observed)
        valid = masks == 1
        ax.scatter(x[valid], targets[valid], c='black', s=10, alpha=0.6, label='Actual (Observed)', zorder=3)
        
        # Plot predictions
        ax.plot(x, q50, c='blue', linewidth=2, label='Predicted (q50)', zorder=2)
        
        # Fill uncertainty
        ax.fill_between(x, q10, q90, alpha=0.3, color='blue', label='80% Prediction Interval', zorder=1)
        
        # Styling
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('PM2.5 (µg/m³)', fontsize=12)
        ax.set_title('PAMF-T: PM2.5 Forecast vs Actual with Quantile Uncertainty', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_calibration_curve(
        self,
        predictions: Dict[str, np.ndarray],
        save_path: str = None
    ):
        """Plot reliability calibration curve."""
        targets = predictions['targets']
        masks = predictions['masks']
        q10 = predictions['q10']
        q90 = predictions['q90']
        
        valid = masks == 1
        
        # Flatten
        targets_flat = targets[valid].flatten()
        q10_flat = q10[valid].flatten()
        q90_flat = q90[valid].flatten()
        
        # Compute empirical coverage at different confidence levels
        confidence_levels = np.linspace(0.1, 0.9, 20)
        empirical_coverages = []
        
        for conf in confidence_levels:
            # Compute quantiles for this confidence level
            lower_q = 0.5 - conf / 2
            upper_q = 0.5 + conf / 2
            
            # Interpolate
            lower = q10_flat + (q90_flat - q10_flat) * (lower_q - 0.1) / 0.8
            upper = q10_flat + (q90_flat - q10_flat) * (upper_q - 0.1) / 0.8
            
            # Check coverage
            coverage = np.mean((targets_flat >= lower) & (targets_flat <= upper))
            empirical_coverages.append(coverage)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot calibration
        ax.plot(confidence_levels, empirical_coverages, 'o-', linewidth=2, markersize=8, label='PAMF-T')
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')
        
        # Styling
        ax.set_xlabel('Predicted Confidence Level', fontsize=12)
        ax.set_ylabel('Empirical Coverage', fontsize=12)
        ax.set_title('Reliability Calibration Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_missingness_heatmap(
        self,
        predictions: Dict[str, np.ndarray],
        n_samples: int = 100,
        save_path: str = None
    ):
        """Plot input missingness heatmap."""
        M = predictions['M'][:n_samples]  # (n_samples, seq_len, n_features)
        
        # Average over samples
        M_avg = M.mean(axis=0)  # (seq_len, n_features)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Heatmap
        im = ax.imshow(M_avg.T, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, interpolation='nearest')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Observation Rate', fontsize=11)
        
        # Labels
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Feature Index', fontsize=12)
        ax.set_title('Input Data Missingness Heatmap (Green=Observed, Red=Missing)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_stress_test_results(
        self,
        stress_results: Dict[str, Dict[float, Dict[str, float]]],
        save_path: str = None
    ):
        """Plot model degradation under missingness stress."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        for miss_type, results in stress_results.items():
            severities = sorted(results.keys())
            rmses = [results[s]['rmse'] for s in severities]
            maes = [results[s]['mae'] for s in severities]
            
            # Plot RMSE
            ax1.plot(severities, rmses, 'o-', linewidth=2, markersize=8, label=miss_type.upper())
            
            # Plot MAE
            ax2.plot(severities, maes, 'o-', linewidth=2, markersize=8, label=miss_type.upper())
        
        # Styling
        ax1.set_xlabel('Missing Data Rate (%)', fontsize=12)
        ax1.set_ylabel('RMSE', fontsize=12)
        ax1.set_title('RMSE vs Missingness Severity', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks([s for s in severities])
        ax1.set_xticklabels([f'{int(s*100)}%' for s in severities])
        
        ax2.set_xlabel('Missing Data Rate (%)', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.set_title('MAE vs Missingness Severity', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks([s for s in severities])
        ax2.set_xticklabels([f'{int(s*100)}%' for s in severities])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_exceedance_analysis(
        self,
        predictions: Dict[str, np.ndarray],
        threshold: float = 100.0,
        save_path: str = None
    ):
        """Analyze exceedance probability for critical PM2.5 levels."""
        targets = predictions['targets']
        masks = predictions['masks']
        q50 = predictions['q50']
        q90 = predictions['q90']
        
        valid = masks == 1
        
        # Flatten
        targets_flat = targets[valid].flatten()
        q50_flat = q50[valid].flatten()
        q90_flat = q90[valid].flatten()
        
        # Bins
        bins = np.linspace(0, 300, 30)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        # Actual exceedance rate per bin
        actual_rates = []
        predicted_rates = []
        
        for i in range(len(bins) - 1):
            mask_bin = (q50_flat >= bins[i]) & (q50_flat < bins[i+1])
            if mask_bin.sum() > 0:
                actual_rate = (targets_flat[mask_bin] > threshold).mean()
                # Estimate probability from q90
                predicted_rate = (q90_flat[mask_bin] > threshold).mean()
            else:
                actual_rate = 0
                predicted_rate = 0
            
            actual_rates.append(actual_rate)
            predicted_rates.append(predicted_rate)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(bin_centers, actual_rates, 'o-', linewidth=2, markersize=8, label='Actual Exceedance Rate')
        ax.plot(bin_centers, predicted_rates, 's-', linewidth=2, markersize=8, label='Predicted Exceedance Rate (q90)')
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label=f'50% Threshold')
        ax.axvline(x=threshold, color='gray', linestyle='--', linewidth=2, alpha=0.5, label=f'PM2.5={threshold}')
        
        ax.set_xlabel('Predicted PM2.5 (q50) Bin (µg/m³)', fontsize=12)
        ax.set_ylabel('Exceedance Probability', fontsize=12)
        ax.set_title(f'Exceedance Probability Analysis (PM2.5 > {threshold} µg/m³)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_summary_report(
        self,
        predictions: Dict[str, np.ndarray],
        metrics: Dict[str, float],
        output_dir: str = 'results'
    ):
        """Generate comprehensive evaluation report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*70)
        print("PAMF-T EVALUATION REPORT")
        print("="*70)
        
        print("\n📊 Point Forecast Metrics:")
        print(f"  RMSE:  {metrics['rmse']:.2f} µg/m³")
        print(f"  MAE:   {metrics['mae']:.2f} µg/m³")
        print(f"  MAPE:  {metrics['mape']:.2f}%")
        
        print("\n📈 Probabilistic Metrics:")
        print(f"  Pinball Loss (q10): {metrics['pinball_q10']:.4f}")
        print(f"  Pinball Loss (q50): {metrics['pinball_q50']:.4f}")
        print(f"  Pinball Loss (q90): {metrics['pinball_q90']:.4f}")
        
        print("\n🎯 Uncertainty Quantification:")
        print(f"  80% Interval Coverage: {metrics['coverage_80']:.2%}")
        print(f"  Mean Interval Width:   {metrics['interval_width']:.2f} µg/m³")
        
        print("\n⚠️  Exceedance Analysis (PM2.5 > 100):")
        print(f"  Actual Exceedance Rate:     {metrics['exceedance_actual']:.2%}")
        print(f"  Predicted Exceedance Rate:  {metrics['exceedance_predicted']:.2%}")
        
        print("\n📝 Dataset Statistics:")
        print(f"  Valid Samples: {metrics['n_samples']:,}")
        
        # Save metrics
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(output_dir / 'evaluation_metrics.csv', index=False)
        print(f"\n✓ Metrics saved to: {output_dir / 'evaluation_metrics.csv'}")
        
        # Generate visualizations
        print("\n🎨 Generating visualizations...")
        
        self.plot_forecast_vs_actual(predictions, save_path=output_dir / 'forecast_vs_actual.png')
        self.plot_calibration_curve(predictions, save_path=output_dir / 'calibration_curve.png')
        self.plot_missingness_heatmap(predictions, save_path=output_dir / 'missingness_heatmap.png')
        self.plot_exceedance_analysis(predictions, save_path=output_dir / 'exceedance_analysis.png')
        
        print("\n✓ All visualizations saved!")
        print("="*70)


if __name__ == '__main__':
    from pamft_model import create_model
    from pamft_data_preprocessing import create_dataloaders
    
    # Load data
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        csv_path='air_quality_model_ready.csv',
        batch_size=64
    )
    
    # Create model
    model = create_model(n_features=metadata['n_features'])
    
    # Create evaluator
    evaluator = PAMFTEvaluator(model)
    
    # Generate predictions
    print("Generating predictions...")
    predictions = evaluator.predict(test_loader)
    
    # Compute metrics
    metrics = evaluator.compute_metrics(predictions)
    
    # Create report
    evaluator.create_summary_report(predictions, metrics)
