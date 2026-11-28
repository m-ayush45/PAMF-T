"""
PAMF-T Utilities
================
Helper functions for data analysis, visualization, and model inspection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from pathlib import Path
from typing import Dict, List, Tuple
import json


def analyze_data_quality(csv_path: str, output_path: str = None):
    """
    Analyze data quality and missingness patterns.
    
    Args:
        csv_path: Path to CSV file
        output_path: Path to save report (optional)
    """
    print("="*70)
    print("DATA QUALITY ANALYSIS")
    print("="*70)
    
    # Load data
    df = pd.read_csv(csv_path)
    
    print(f"\n📊 Dataset Shape: {df.shape}")
    print(f"   Total samples: {len(df):,}")
    print(f"   Features: {len(df.columns)}")
    
    # Missing data analysis
    print("\n📉 Missing Data Analysis:")
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    
    print("\nMissing percentages by feature:")
    for col, pct in missing_pct.items():
        if pct > 0:
            bar = "█" * int(pct / 2)
            print(f"   {col:15s}: {pct:5.1f}% {bar}")
    
    # Overall statistics
    total_values = df.shape[0] * df.shape[1]
    missing_values = df.isnull().sum().sum()
    print(f"\n📊 Overall Statistics:")
    print(f"   Total values: {total_values:,}")
    print(f"   Missing: {missing_values:,} ({missing_values/total_values*100:.2f}%)")
    print(f"   Observed: {total_values-missing_values:,} ({(1-missing_values/total_values)*100:.2f}%)")
    
    # Numeric features summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"\n📈 Numeric Features Summary:")
    print(df[numeric_cols].describe().round(2))
    
    # Temporal analysis if datetime exists
    if 'Datetime' in df.columns or 'datetime' in df.columns:
        date_col = 'Datetime' if 'Datetime' in df.columns else 'datetime'
        df[date_col] = pd.to_datetime(df[date_col])
        
        print(f"\n📅 Temporal Coverage:")
        print(f"   Start: {df[date_col].min()}")
        print(f"   End: {df[date_col].max()}")
        print(f"   Duration: {(df[date_col].max() - df[date_col].min()).days} days")
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Missing data heatmap
    missing_sample = df.isnull().iloc[:1000].T  # First 1000 samples
    sns.heatmap(missing_sample, cbar=False, cmap='RdYlGn_r', ax=axes[0, 0])
    axes[0, 0].set_title('Missing Data Pattern (First 1000 Samples)', fontweight='bold')
    axes[0, 0].set_xlabel('Sample Index')
    axes[0, 0].set_ylabel('Feature')
    
    # 2. Missing percentage bar chart
    missing_pct_plot = missing_pct[missing_pct > 0]
    if len(missing_pct_plot) > 0:
        missing_pct_plot.plot(kind='barh', ax=axes[0, 1], color='coral')
        axes[0, 1].set_title('Missing Data by Feature', fontweight='bold')
        axes[0, 1].set_xlabel('Missing %')
    
    # 3. Target distribution
    if 'PM2.5' in df.columns:
        df['PM2.5'].dropna().hist(bins=50, ax=axes[1, 0], color='skyblue', edgecolor='black')
        axes[1, 0].set_title('PM2.5 Distribution', fontweight='bold')
        axes[1, 0].set_xlabel('PM2.5 (µg/m³)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(100, color='red', linestyle='--', linewidth=2, label='Critical Threshold')
        axes[1, 0].legend()
    
    # 4. Correlation heatmap
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=axes[1, 1], 
                vmin=-1, vmax=1, square=True)
    axes[1, 1].set_title('Feature Correlation Matrix', fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()
    
    print("\n" + "="*70)


def inspect_model(checkpoint_path: str):
    """
    Inspect trained model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
    """
    print("="*70)
    print("MODEL CHECKPOINT INSPECTION")
    print("="*70)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    print(f"\n📦 Checkpoint: {checkpoint_path}")
    print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    # Model architecture
    state_dict = checkpoint['model_state_dict']
    print(f"\n🏗️  Model Architecture:")
    
    total_params = 0
    layer_params = {}
    
    for name, param in state_dict.items():
        n_params = param.numel()
        total_params += n_params
        
        layer_name = name.split('.')[0]
        if layer_name not in layer_params:
            layer_params[layer_name] = 0
        layer_params[layer_name] += n_params
    
    print(f"   Total parameters: {total_params:,}")
    print(f"\n   Parameters by layer:")
    for layer, n_params in sorted(layer_params.items()):
        pct = n_params / total_params * 100
        print(f"      {layer:30s}: {n_params:10,} ({pct:5.1f}%)")
    
    # Training metrics
    if 'metrics' in checkpoint:
        print(f"\n📊 Training Metrics:")
        for k, v in checkpoint['metrics'].items():
            if isinstance(v, (int, float)):
                print(f"   {k}: {v:.4f}")
    
    # Training history
    if 'history' in checkpoint:
        history = checkpoint['history']
        print(f"\n📈 Training History:")
        print(f"   Epochs completed: {len(history.get('train_loss', []))}")
        if 'val_loss' in history and len(history['val_loss']) > 0:
            print(f"   Best val loss: {min(history['val_loss']):.4f}")
            print(f"   Final val loss: {history['val_loss'][-1]:.4f}")
        if 'val_rmse' in history and len(history['val_rmse']) > 0:
            print(f"   Best val RMSE: {min(history['val_rmse']):.2f}")
            print(f"   Final val RMSE: {history['val_rmse'][-1]:.2f}")
    
    print("\n" + "="*70)


def plot_training_history(history_path: str, save_path: str = None):
    """
    Plot training history curves.
    
    Args:
        history_path: Path to history.json file
        save_path: Path to save plot (optional)
    """
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # RMSE curve
    axes[0, 1].plot(epochs, history['val_rmse'], 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].set_title('Validation RMSE', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(epochs, history['learning_rate'], 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Epoch time
    axes[1, 1].plot(epochs, history['epoch_time'], 'c-', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].set_title('Training Time per Epoch', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training history plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_experiments(experiment_dirs: List[str], output_path: str = None):
    """
    Compare multiple experiments.
    
    Args:
        experiment_dirs: List of experiment directory paths
        output_path: Path to save comparison plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(experiment_dirs)))
    
    for i, exp_dir in enumerate(experiment_dirs):
        exp_path = Path(exp_dir)
        exp_name = exp_path.name
        
        # Load history
        history_path = exp_path / 'history.json'
        if not history_path.exists():
            print(f"⚠️  History not found: {history_path}")
            continue
        
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Plot
        axes[0, 0].plot(epochs, history['train_loss'], color=colors[i], 
                       label=f'{exp_name} (train)', alpha=0.7)
        axes[0, 0].plot(epochs, history['val_loss'], color=colors[i], 
                       label=f'{exp_name} (val)', linewidth=2)
        
        axes[0, 1].plot(epochs, history['val_rmse'], color=colors[i], 
                       label=exp_name, linewidth=2)
        
        axes[1, 0].plot(epochs, history['learning_rate'], color=colors[i], 
                       label=exp_name, linewidth=2)
        
        axes[1, 1].plot(epochs, history['epoch_time'], color=colors[i], 
                       label=exp_name, linewidth=2)
    
    # Styling
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Comparison', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].set_title('RMSE Comparison', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Comparison', fontweight='bold')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].set_title('Training Time Comparison', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Comparison plot saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='PAMF-T Utilities')
    parser.add_argument('--analyze_data', action='store_true', help='Analyze data quality')
    parser.add_argument('--inspect_model', type=str, help='Inspect model checkpoint')
    parser.add_argument('--plot_history', type=str, help='Plot training history')
    parser.add_argument('--data_path', type=str, default='air_quality_model_ready.csv')
    
    args = parser.parse_args()
    
    if args.analyze_data:
        analyze_data_quality(args.data_path, output_path='data_quality_report.png')
    
    if args.inspect_model:
        inspect_model(args.inspect_model)
    
    if args.plot_history:
        plot_training_history(args.plot_history, save_path='training_history.png')
