"""
PAMF-T Quick Start Script
==========================
Automated setup and testing for PAMF-T implementation.

This script will:
1. Check environment and dependencies
2. Analyze data quality (optional)
3. Run a quick training test (5 epochs)
4. Display results

Usage:
    python quick_start.py
    python quick_start.py --skip-data-analysis
    python quick_start.py --full-training  # 50 epochs
"""

import sys
import subprocess
import argparse
from pathlib import Path
import json


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")


def check_environment():
    """Check Python version and dependencies."""
    print_header("ENVIRONMENT CHECK")
    
    # Python version
    print(f"✓ Python version: {sys.version.split()[0]}")
    
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required!")
        return False
    
    # Check dependencies
    required = ['torch', 'numpy', 'pandas', 'matplotlib', 'seaborn', 'tqdm', 'scipy']
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"✓ {package} installed")
        except ImportError:
            print(f"❌ {package} not found")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    # Check PyTorch
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        device = "GPU (CUDA)" if cuda_available else "CPU"
        print(f"\n✓ PyTorch {torch.__version__}")
        print(f"✓ Device: {device}")
        
        if not cuda_available:
            print("  ⚠️  GPU not available. Training will be slower on CPU.")
    except Exception as e:
        print(f"❌ PyTorch error: {e}")
        return False
    
    return True


def check_data():
    """Check if data file exists."""
    print_header("DATA CHECK")
    
    data_path = Path("air_quality_model_ready.csv")
    
    if data_path.exists():
        size_mb = data_path.stat().st_size / (1024 * 1024)
        print(f"✓ Data file found: {data_path}")
        print(f"  Size: {size_mb:.1f} MB")
        return True
    else:
        print(f"❌ Data file not found: {data_path}")
        print("  Please ensure air_quality_model_ready.csv is in the current directory")
        return False


def analyze_data():
    """Run data quality analysis."""
    print_header("DATA QUALITY ANALYSIS")
    
    print("Running data analysis...")
    try:
        cmd = [sys.executable, "pamft_utils.py", "--analyze_data", 
               "--data_path", "air_quality_model_ready.csv"]
        subprocess.run(cmd, check=True)
        print("\n✓ Data analysis complete!")
        print("  Report saved: data_quality_report.png")
    except subprocess.CalledProcessError as e:
        print(f"❌ Data analysis failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True


def run_quick_training():
    """Run quick training test (5 epochs)."""
    print_header("QUICK TRAINING TEST (5 EPOCHS)")
    
    print("Starting quick training test...")
    print("This will take ~2-5 minutes on GPU, ~15-30 minutes on CPU\n")
    
    try:
        cmd = [
            sys.executable, "pamft_main.py",
            "--mode", "full",
            "--n_epochs", "5",
            "--batch_size", "32",
            "--experiment_name", "quick_test"
        ]
        
        subprocess.run(cmd, check=True)
        
        print("\n✓ Quick training test complete!")
        return True
    
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_full_training():
    """Run full training (50 epochs)."""
    print_header("FULL TRAINING (50 EPOCHS)")
    
    print("Starting full training...")
    print("This will take ~25-50 minutes on GPU, ~4-8 hours on CPU\n")
    
    try:
        cmd = [
            sys.executable, "pamft_main.py",
            "--mode", "full",
            "--n_epochs", "50",
            "--batch_size", "64",
            "--experiment_name", "pamft"
        ]
        
        subprocess.run(cmd, check=True)
        
        print("\n✓ Full training complete!")
        return True
    
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def display_results(experiment_name):
    """Display training results."""
    print_header("RESULTS SUMMARY")
    
    # Check if results exist
    results_dir = Path("results") / experiment_name
    checkpoint_dir = Path("checkpoints") / experiment_name
    
    if not results_dir.exists():
        print("⚠️  Results directory not found")
        return
    
    # Load metrics
    metrics_file = results_dir / "evaluation_metrics.csv"
    if metrics_file.exists():
        import pandas as pd
        metrics = pd.read_csv(metrics_file).iloc[0]
        
        print("📊 Performance Metrics:")
        print(f"   RMSE:  {metrics.get('rmse', 'N/A'):.2f} µg/m³")
        print(f"   MAE:   {metrics.get('mae', 'N/A'):.2f} µg/m³")
        print(f"   MAPE:  {metrics.get('mape', 'N/A'):.2f}%")
        print(f"\n📈 Probabilistic Metrics:")
        print(f"   80% Coverage: {metrics.get('coverage_80', 'N/A'):.2%}")
        print(f"   Interval Width: {metrics.get('interval_width', 'N/A'):.2f} µg/m³")
    
    # Load history
    history_file = checkpoint_dir / "history.json"
    if history_file.exists():
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        print(f"\n📚 Training History:")
        print(f"   Epochs completed: {len(history.get('train_loss', []))}")
        if 'val_loss' in history:
            print(f"   Best val loss: {min(history['val_loss']):.4f}")
        if 'val_rmse' in history:
            print(f"   Best val RMSE: {min(history['val_rmse']):.2f}")
    
    # List generated files
    print(f"\n📁 Generated Files:")
    
    if checkpoint_dir.exists():
        print(f"\n   Checkpoints ({checkpoint_dir}):")
        for file in checkpoint_dir.iterdir():
            print(f"      • {file.name}")
    
    if results_dir.exists():
        print(f"\n   Results ({results_dir}):")
        for file in results_dir.iterdir():
            print(f"      • {file.name}")


def main():
    parser = argparse.ArgumentParser(
        description='PAMF-T Quick Start Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quick_start.py                    # Quick test (5 epochs)
  python quick_start.py --full-training    # Full training (50 epochs)
  python quick_start.py --skip-data-analysis
        """
    )
    
    parser.add_argument('--skip-data-analysis', action='store_true',
                       help='Skip data quality analysis')
    parser.add_argument('--full-training', action='store_true',
                       help='Run full training (50 epochs) instead of quick test')
    
    args = parser.parse_args()
    
    print_header("PAMF-T QUICK START")
    print("Provenance-Aware Masked Forecasting Transformer")
    print("for Robust PM2.5 Time-Series Forecasting\n")
    
    # Step 1: Check environment
    if not check_environment():
        print("\n❌ Environment check failed!")
        print("Please fix the issues above and try again.")
        return 1
    
    # Step 2: Check data
    if not check_data():
        print("\n❌ Data check failed!")
        return 1
    
    # Step 3: Analyze data (optional)
    if not args.skip_data_analysis:
        analyze_data()
        
        # Wait for user
        print("\n" + "─"*70)
        input("Press Enter to continue with training...")
    
    # Step 4: Train model
    if args.full_training:
        success = run_full_training()
        experiment_name = "pamft"
    else:
        success = run_quick_training()
        experiment_name = "quick_test"
    
    if not success:
        print("\n❌ Training failed!")
        return 1
    
    # Step 5: Display results
    display_results(experiment_name)
    
    # Final message
    print_header("QUICK START COMPLETE!")
    
    if args.full_training:
        print("✅ Full training pipeline completed successfully!")
    else:
        print("✅ Quick test completed successfully!")
        print("\nTo run full training (50 epochs), use:")
        print("   python quick_start.py --full-training")
    
    print("\nNext steps:")
    print("   1. Review results in results/ directory")
    print("   2. Examine visualizations (PNG files)")
    print("   3. Check training history: checkpoints/*/history.json")
    print("   4. Read IMPLEMENTATION_GUIDE.md for details")
    
    print("\n" + "─"*70)
    print("Thank you for using PAMF-T! 🎉")
    print("─"*70 + "\n")
    
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Exiting...")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
