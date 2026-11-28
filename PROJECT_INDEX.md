# 📚 PAMF-T Complete Project Index

**Provenance-Aware Masked Forecasting Transformer for Robust PM2.5 Prediction**

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run quick start (automated setup + 5 epoch test)
python quick_start.py

# 3. Run full pipeline (50 epochs)
python pamft_main.py --mode full
```

---

## 📁 Project Files (13 files)

### 🔧 Core Implementation (8 Python files)

| # | File | Lines | Purpose |
|---|------|-------|---------|
| 1 | **pamft_data_preprocessing.py** | ~400 | Sliding window generation, missingness masks (M), time-gap embeddings (Δ) |
| 2 | **pamft_model.py** | ~300 | PAMF-T Transformer: triple embeddings + encoder + quantile heads |
| 3 | **pamft_training.py** | ~400 | Training loop: AdamW, early stopping, checkpointing |
| 4 | **pamft_stress_testing.py** | ~350 | Missingness simulation: MCAR, block, feature dropout |
| 5 | **pamft_evaluation.py** | ~500 | Metrics + visualizations: RMSE, calibration, fan charts |
| 6 | **pamft_main.py** | ~400 | **Main execution script** - orchestrates full pipeline |
| 7 | **pamft_config.py** | ~200 | Configuration management, experiment variants |
| 8 | **pamft_utils.py** | ~400 | Utilities: data analysis, model inspection, plotting |

**Total Code**: ~3,000 lines

### 📖 Documentation (4 Markdown files)

| # | File | Lines | Content |
|---|------|-------|---------|
| 9 | **README.md** | ~400 | Overview, quick start, architecture, usage |
| 10 | **IMPLEMENTATION_GUIDE.md** | ~800 | Detailed technical docs, layer-by-layer breakdown |
| 11 | **PROJECT_SUMMARY.md** | ~300 | High-level summary, deliverables, team info |
| 12 | **PROJECT_INDEX.md** | ~200 | This file - complete project navigation |

### 🛠️ Setup & Utilities (2 files)

| # | File | Purpose |
|---|------|---------|
| 13 | **requirements.txt** | Python dependencies (PyTorch, NumPy, etc.) |
| 14 | **quick_start.py** | Automated setup and testing script |

---

## 📊 Data Files

| File | Size | Description |
|------|------|-------------|
| **air_quality_model_ready.csv** | 50+ MB | Hourly PM2.5 + 12 pollutants with missing values |

**Columns**: Datetime, PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI

---

## 🗂️ Directory Structure

```
d:\Research papers\
│
├── 📄 Implementation Files
│   ├── pamft_data_preprocessing.py    ← Data pipeline
│   ├── pamft_model.py                 ← Model architecture
│   ├── pamft_training.py              ← Training loop
│   ├── pamft_evaluation.py            ← Evaluation & viz
│   ├── pamft_stress_testing.py        ← Robustness tests
│   ├── pamft_main.py                  ← ⭐ MAIN SCRIPT
│   ├── pamft_config.py                ← Configuration
│   ├── pamft_utils.py                 ← Utilities
│   └── quick_start.py                 ← Automated setup
│
├── 📚 Documentation
│   ├── README.md                      ← Start here
│   ├── IMPLEMENTATION_GUIDE.md        ← Technical details
│   ├── PROJECT_SUMMARY.md             ← Overview
│   ├── PROJECT_INDEX.md               ← This file
│   └── requirements.txt               ← Dependencies
│
├── 📊 Data
│   └── air_quality_model_ready.csv    ← Input dataset
│
├── 💾 Generated After Running
│   ├── checkpoints/                   ← Trained models
│   │   └── <experiment_name>/
│   │       ├── best_model.pt
│   │       ├── final_model.pt
│   │       ├── history.json
│   │       └── metadata.json
│   │
│   └── results/                       ← Evaluation outputs
│       └── <experiment_name>/
│           ├── evaluation_metrics.csv
│           ├── forecast_vs_actual.png
│           ├── calibration_curve.png
│           ├── missingness_heatmap.png
│           ├── exceedance_analysis.png
│           ├── stress_test_degradation.png
│           └── stress_test_results.json
│
└── 📈 Analysis Outputs (Optional)
    ├── data_quality_report.png
    └── training_history.png
```

---

## 🎯 Usage Scenarios

### Scenario 1: First-Time User

```bash
# Step 1: Install
pip install -r requirements.txt

# Step 2: Quick test
python quick_start.py

# Step 3: Review results
# Check: results/quick_test/
```

### Scenario 2: Research Experiment

```bash
# Full training with custom config
python pamft_main.py \
    --mode full \
    --n_epochs 50 \
    --d_model 256 \
    --n_layers 6 \
    --experiment_name large_model
```

### Scenario 3: Evaluation Only

```bash
# Evaluate pre-trained model
python pamft_main.py \
    --mode evaluate \
    --checkpoint checkpoints/pamft/best_model.pt
```

### Scenario 4: Stress Testing

```bash
# Test robustness
python pamft_main.py \
    --mode stress_test \
    --checkpoint checkpoints/pamft/best_model.pt \
    --stress_levels 0.1 0.2 0.4 0.6
```

### Scenario 5: Data Analysis

```bash
# Analyze data quality
python pamft_utils.py --analyze_data

# Inspect trained model
python pamft_utils.py --inspect_model checkpoints/pamft/best_model.pt

# Plot training curves
python pamft_utils.py --plot_history checkpoints/pamft/history.json
```

---

## 📖 Documentation Roadmap

### For Quick Start
1. **README.md** - Overview and basic usage
2. **quick_start.py** - Automated testing

### For Implementation Details
3. **IMPLEMENTATION_GUIDE.md** - Complete technical documentation
4. Inline code documentation (docstrings in every file)

### For Project Overview
5. **PROJECT_SUMMARY.md** - High-level summary
6. **PROJECT_INDEX.md** - This navigation guide

---

## 🧩 Module Dependencies

```
pamft_main.py
├── pamft_data_preprocessing.py
│   └── (PyTorch DataLoader)
├── pamft_model.py
│   └── (PyTorch nn.Module)
├── pamft_training.py
│   ├── pamft_model.py
│   └── pamft_data_preprocessing.py
├── pamft_evaluation.py
│   ├── pamft_model.py
│   └── (Matplotlib/Seaborn)
└── pamft_stress_testing.py
    ├── pamft_model.py
    └── pamft_data_preprocessing.py
```

**Utility Modules** (can run independently):
- `pamft_config.py` - Configuration only
- `pamft_utils.py` - Analysis scripts

---

## 🎓 Learning Path

### Beginner
1. Read **README.md** (10 min)
2. Run `python quick_start.py` (5 min setup + 2-30 min training)
3. Explore generated visualizations in `results/`

### Intermediate
4. Read **IMPLEMENTATION_GUIDE.md** sections 1-5 (30 min)
5. Modify hyperparameters in `pamft_config.py`
6. Run custom experiment: `python pamft_main.py --experiment_name my_test`

### Advanced
7. Read full **IMPLEMENTATION_GUIDE.md** (1 hour)
8. Study source code with inline documentation
9. Modify architecture in `pamft_model.py`
10. Implement custom loss functions or embeddings

---

## 🔍 Key Concepts by File

### pamft_data_preprocessing.py
- **Sliding windows**: T=48h input, H=24h forecast
- **Missingness masks**: M=1 if observed, 0 if missing
- **Time-gap embeddings**: Δ = hours since last observation
- **Zero-filling**: NaN → 0 for forward pass (but M and Δ preserved!)

### pamft_model.py
- **Triple embeddings**: Value + Mask + Delta
- **Positional encoding**: Sinusoidal time encoding
- **Transformer encoder**: 4 layers × 4 heads × d_model=128
- **Multi-quantile heads**: q10, q50, q90 forecasts

### pamft_training.py
- **AdamW optimizer**: lr=1e-4, weight_decay=1e-5
- **ReduceLROnPlateau**: Adaptive learning rate
- **Early stopping**: Patience=10 epochs on val RMSE
- **Gradient clipping**: max_norm=1.0

### pamft_stress_testing.py
- **MCAR**: Random independent missingness
- **Block**: 12-hour consecutive outages
- **Feature**: Entire features missing
- **Severity**: 10%, 20%, 30%, 40%, 50%, 60%

### pamft_evaluation.py
- **Point metrics**: RMSE, MAE, MAPE
- **Probabilistic**: Pinball loss, coverage, interval width
- **Calibration**: Reliability diagram
- **Exceedance**: P(PM2.5 > 100 µg/m³)

---

## 📊 Expected Runtime

| Task | GPU | CPU |
|------|-----|-----|
| Quick test (5 epochs) | 2-5 min | 15-30 min |
| Full training (50 epochs) | 25-50 min | 4-8 hours |
| Evaluation | 1-2 min | 3-5 min |
| Stress test | 5-10 min | 20-40 min |
| Data analysis | 30 sec | 1-2 min |

**Hardware assumptions**: Modern GPU (RTX/V100), 16GB RAM, SSD

---

## ✅ Verification Checklist

After installation:
- [ ] Run `python quick_start.py` successfully
- [ ] Generated `checkpoints/quick_test/best_model.pt`
- [ ] Generated 6 PNG visualizations in `results/quick_test/`
- [ ] Metrics CSV created with RMSE < 50 µg/m³
- [ ] No errors or warnings (except GPU availability)

---

## 🆘 Troubleshooting Quick Reference

| Issue | Solution | File to Check |
|-------|----------|---------------|
| Import errors | `pip install -r requirements.txt` | requirements.txt |
| Data not found | Place CSV in project root | README.md |
| Out of memory | Reduce `--batch_size 32` | pamft_main.py |
| Slow training | Check GPU: `torch.cuda.is_available()` | quick_start.py |
| Poor performance | Increase `--n_epochs 100` | IMPLEMENTATION_GUIDE.md |

---

## 🎯 Research Deliverables

### Code
✅ 8 Python modules (~3,000 lines)  
✅ Fully documented with docstrings  
✅ Type hints throughout  
✅ Modular and extensible

### Documentation
✅ Quick start guide (README.md)  
✅ Technical documentation (IMPLEMENTATION_GUIDE.md)  
✅ Project summary and navigation  
✅ Inline comments

### Experiments
✅ Training pipeline with early stopping  
✅ Stress-testing framework (3×6 conditions)  
✅ Comprehensive evaluation (8+ metrics)  
✅ Publication-quality visualizations

### Outputs
✅ Trained model checkpoints  
✅ Evaluation metrics (CSV)  
✅ Visualizations (6 PNG files)  
✅ Stress test results (JSON)

---

## 📞 Contact & Support

**Students**:
- Rishabh Kumar (RA2311003010041)
- Ayush Gautam (RA2311003010029)

**Supervisor**:
- Dr. P. Nancy, Associate Professor

**Institution**:
- SRM Institute of Science and Technology

**Project Date**: January 2026

---

## 📝 Version History

- **v1.0** (Jan 29, 2026) - Initial complete implementation
  - All 8 core modules
  - Full documentation
  - Quick start script
  - Stress-testing framework

---

## 🏆 Project Statistics

| Metric | Value |
|--------|-------|
| Total Files | 14 |
| Lines of Code | ~3,000 |
| Documentation Lines | ~1,500 |
| Functions | ~50 |
| Classes | 10 |
| Modules | 8 |
| Test Coverage | Manual validation |
| PyTorch Version | 2.0+ |
| Python Version | 3.8+ |

---

## 🎉 Conclusion

This project provides a **complete, production-ready implementation** of a provenance-aware Transformer for robust time-series forecasting under missing data.

**Key Strengths**:
- 🎯 Research-grade code quality
- 📚 Comprehensive documentation
- 🧪 Extensive validation (stress-testing)
- 🚀 Easy to use (single command)
- 🔧 Highly configurable
- 📊 Publication-ready outputs

**Ready to use for**:
- Academic research
- Production deployment
- Further experimentation
- Educational purposes

---

**Navigate**: [README](README.md) | [Implementation Guide](IMPLEMENTATION_GUIDE.md) | [Summary](PROJECT_SUMMARY.md)

---

_Last Updated: January 29, 2026_  
_PAMF-T Implementation Team_
