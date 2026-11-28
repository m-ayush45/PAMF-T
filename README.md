# PAMF-T: Provenance-Aware Masked Forecasting Transformer

**Robust PM2.5 Time-Series Forecasting Under Missing and Irregular Sensor Data**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Overview

PAMF-T is a deep learning model for robust PM2.5 forecasting that explicitly handles missing and irregular sensor data using a Transformer architecture with provenance-aware masking. The model learns from incomplete observations while preserving missingness information through specialized embeddings.

**Key Features:**
- 🎯 **Missingness-Aware Architecture**: Triple embeddings (value, mask, time-gap) preserve missing data provenance
- 📊 **Multi-Quantile Forecasting**: Predicts q10, q50, q90 for uncertainty quantification
- 🔬 **Stress-Testing Framework**: MCAR, block outage, and feature dropout simulations
- 📈 **Comprehensive Evaluation**: MAE, RMSE, pinball loss, calibration curves, exceedance analysis
- 🚀 **Production-Ready**: Modular, reproducible, research-grade PyTorch implementation

---

## 🏗️ Architecture

```
Input (T=48h, 13 features with NaNs)
    ↓
┌─────────────────────────────────┐
│  Triple Embedding Layer         │
│  • Value Embedding (X)          │
│  • Missingness Mask (M)         │
│  • Time-Gap Embedding (Δ)       │
└─────────────────────────────────┘
    ↓
  Combined Embedding + Positional Encoding
    ↓
┌─────────────────────────────────┐
│  Transformer Encoder            │
│  • 4 layers × 4 heads           │
│  • d_model = 128                │
│  • GELU activation              │
└─────────────────────────────────┘
    ↓
  Global Mean Pooling
    ↓
┌─────────────────────────────────┐
│  Multi-Quantile Heads           │
│  • q10, q50, q90                │
│  • H = 24 hours forecast        │
└─────────────────────────────────┘
    ↓
Provenance-Aware Masked Quantile Loss
```

---

## 📦 Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (optional, for GPU acceleration)
  - **With GPU**: Automatic Mixed Precision (AMP) enabled → 1.5-2x faster training
  - **Without GPU**: Standard FP32 training on CPU

### Setup

```bash
# Clone or download the repository
cd "d:\Research papers"

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__} - CUDA available: {torch.cuda.is_available()}')"
```

---

## 🚀 Quick Start

### 1. Train Model (Full Pipeline)

```bash
python pamft_main.py --mode full --n_epochs 50 --batch_size 64
```

This runs: **Train → Evaluate → Stress Test**

### 2. Train Only

```bash
python pamft_main.py --mode train --n_epochs 50 --experiment_name my_experiment
```

### 3. Evaluate Trained Model

```bash
python pamft_main.py --mode evaluate --checkpoint checkpoints/pamft/best_model.pt
```

### 4. Stress Test Robustness

```bash
python pamft_main.py --mode stress_test --checkpoint checkpoints/pamft/best_model.pt
```

---

## 📊 Dataset Format

Expected CSV structure:

```csv
Datetime,PM2.5,PM10,NO,NO2,NOx,NH3,CO,SO2,O3,Benzene,Toluene,Xylene,AQI
2020-01-01 00:00:00,45.2,89.3,12.1,34.5,...
2020-01-01 01:00:00,NaN,91.2,13.4,NaN,...  # NaN values allowed
...
```

**Requirements:**
- Hourly frequency
- Target: `PM2.5` column
- Features: All numeric columns (missing values handled automatically)

---

## 🔧 Configuration

### Model Hyperparameters

```bash
python pamft_main.py \
    --d_model 128 \           # Embedding dimension
    --n_heads 4 \             # Attention heads
    --n_layers 4 \            # Transformer layers
    --dropout 0.1 \           # Dropout rate
    --input_window 48 \       # Lookback hours
    --forecast_horizon 24     # Forecast hours
```

### Training Parameters

```bash
python pamft_main.py \
    --batch_size 64 \
    --n_epochs 50 \
    --learning_rate 1e-4 \
    --weight_decay 1e-5 \
    --early_stopping_patience 10
```

### Stress Testing Levels

```bash
python pamft_main.py --mode stress_test \
    --stress_levels 0.1 0.2 0.3 0.4 0.5 0.6
```

### GPU Acceleration & Mixed Precision

**Automatic Mixed Precision (AMP)** is automatically enabled on CUDA GPUs:

```python
# No configuration needed - AMP auto-activates on GPU!
python pamft_main.py --mode full  # Uses AMP if CUDA available

# Test AMP functionality
python test_amp.py
```

**Benefits:**
- ⚡ **1.5-2x faster training** on modern GPUs (Volta/Turing/Ampere)
- 💾 **30-50% lower memory usage** - train larger batches
- 🎯 **No accuracy loss** - validated on multiple architectures
- 🔄 **Auto-fallback to FP32 on CPU** - seamless compatibility

---

## 📈 Outputs

### Checkpoints (saved to `checkpoints/<experiment_name>/`)

```
checkpoints/
└── pamft/
    ├── best_model.pt          # Best validation loss
    ├── final_model.pt         # Last epoch
    ├── history.json           # Training history
    └── metadata.json          # Dataset metadata
```

### Results (saved to `results/<experiment_name>/`)

```
results/
└── pamft/
    ├── evaluation_metrics.csv              # All metrics
    ├── forecast_vs_actual.png              # Time-series plot
    ├── calibration_curve.png               # Reliability diagram
    ├── missingness_heatmap.png             # Input data quality
    ├── exceedance_analysis.png             # Threshold probabilities
    ├── stress_test_degradation.png         # Robustness curves
    └── stress_test_results.json            # Numerical results
```

---

## 📊 Evaluation Metrics

### Point Forecasts
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

### Probabilistic Forecasts
- **Pinball Loss**: Quantile regression loss (q10, q50, q90)
- **80% Interval Coverage**: Empirical coverage rate
- **Interval Width**: Mean prediction interval width

### Uncertainty Calibration
- **Calibration Curve**: Predicted vs empirical coverage
- **Exceedance Probability**: P(PM2.5 > 100 µg/m³)

---

## 🧪 Missingness Patterns

### 1. MCAR (Missing Completely At Random)
Random independent missingness across all features and time steps.

### 2. Block Outage
Consecutive sensor failures (default: 12-hour blocks).

### 3. Feature Dropout
Entire features missing for certain samples.

**Severity Levels Tested:** 10%, 20%, 30%, 40%, 50%, 60%

---

## 📁 Module Structure

```
pamft_data_preprocessing.py  # Sliding window, masks, time-gap embeddings
pamft_model.py               # Transformer architecture
pamft_training.py            # Training loop with early stopping
pamft_stress_testing.py      # Missingness simulation and robustness testing
pamft_evaluation.py          # Metrics and visualizations
pamft_main.py                # Main execution script
requirements.txt             # Dependencies
README.md                    # This file
```

---

## 🎯 Key Innovations

1. **Triple Embedding Architecture**
   - Explicitly encodes value, missingness status, and time-gap information
   - Preserves provenance of missing data throughout forward pass

2. **Provenance-Aware Loss**
   - Computes loss only on observed target values
   - Prevents training on imputed or unreliable data

3. **Multi-Quantile Heads**
   - Simultaneous prediction of q10, q50, q90
   - Enables uncertainty quantification and risk assessment

4. **Comprehensive Stress-Testing**
   - Three missingness patterns at six severity levels
   - Quantifies model degradation under data quality issues

---

## 📖 Citation

```bibtex
@misc{pamft2026,
  title={PAMF-T: Provenance-Aware Masked Forecasting Transformer for Robust PM2.5 Prediction},
  author={Rishabh Kumar and Ayush Gautam},
  year={2026},
  institution={SRM Institute of Science and Technology}
}
```

---

## 👥 Authors

**Rishabh Kumar** (RA2311003010041)  
**Ayush Gautam** (RA2311003010029)

**Supervisor:** Dr. P. Nancy, Associate Professor  
**Institution:** SRM Institute of Science and Technology

---

## 📝 License

MIT License - see LICENSE file for details

---

## 🤝 Contributing

Contributions welcome! Please feel free to submit a Pull Request.

---

## 📞 Contact

For questions or issues, please open an issue on the repository or contact the authors.

---

## 🙏 Acknowledgments

- Air quality dataset from national monitoring network
- PyTorch team for excellent deep learning framework
- Research community for Transformer architectures and missing data handling techniques

---

**Built with ❤️ for robust environmental monitoring**
