# 📊 PM2.5 Air Quality Dataset - Complete Analysis Package

## Project: PAMF-T - Provenance-Aware Transformer for Robust PM2.5 Forecasting

**Students:** RISHABH KUMAR (RA2311003010041) & AYUSH GAUTAM (RA2311003010029)  
**Guide:** Dr. P. Nancy, Associate Professor  
**Date:** January 21, 2026

---

## 📁 Complete File Structure

### 📄 Documentation Files
| File | Description | Size |
|------|-------------|------|
| **QUICK_SUMMARY.md** | ⭐ Quick reference guide with key findings | Quick Read |
| **PM25_Dataset_Analysis_Report.md** | 📚 Comprehensive 13-section detailed report | Full Report |
| **ANALYSIS_INDEX.md** | This index file | Navigation |

### 🐍 Python Analysis Scripts
| File | Purpose | Lines |
|------|---------|-------|
| **pm25_data_analysis.py** | Initial data quality check & basic visualizations | 250+ |
| **pm25_advanced_visualizations.py** | PAMF-T focused analysis (missingness, temporal, cross-city) | 450+ |
| **create_executive_summary.py** | Executive dashboard generator | 200+ |

### 📊 Visualizations (10 PNG files)

#### 🎯 **START HERE - Executive Summary**
1. **PAMF_T_Executive_Summary.png** ⭐⭐⭐
   - **SINGLE PAGE DASHBOARD** with all key insights
   - Dataset overview, quality status, temporal patterns, city analysis
   - **Perfect for presentations and quick reference**

#### 📈 Core Analysis Visualizations
2. **pm25_data_quality_overview.png**
   - Missing values distribution
   - PM2.5 histogram
   - Correlation heatmap
   - Data completeness chart

3. **pm25_time_series.png**
   - PM2.5 values over time (sampled)
   - Temporal continuity visualization

4. **pm25_distributions.png**
   - Histograms for all numeric features (9 subplots)
   - Mean and median indicators

5. **pm25_box_plots.png**
   - Outlier detection using box plots
   - 9 key pollutants visualized

#### 🔴 Missingness Analysis (Critical for PAMF-T)
6. **pm25_missingness_analysis.png** ⭐
   - Missingness over time (block detection)
   - Sensor outage rates by city
   - Co-occurrence heatmap (which sensors fail together)
   - Missing data block length distribution

#### ⏰ Temporal Pattern Analysis
7. **pm25_temporal_patterns.png** ⭐
   - Diurnal pattern (hourly trends)
   - Seasonal pattern (monthly trends)
   - Weekly pattern (weekday vs weekend)
   - Multi-year trend (2015-2020)
   - Hour vs Month heatmap
   - AQI bucket distribution

#### 🌍 Cross-City Analysis
8. **pm25_cross_city_analysis.png** ⭐
   - PM2.5 distribution by city (box plots)
   - Most polluted cities ranking
   - Extreme pollution event frequency
   - Data coverage by city

#### 📊 Exceedance & Early Warning
9. **pm25_exceedance_analysis.png** ⭐
   - Cumulative distribution function
   - Exceedance probabilities for thresholds (50, 75, 100, 150, 200, 250 µg/m³)
   - Quantile values for uncertainty estimation

#### 🔗 Feature Relationships
10. **pm25_feature_relationships.png** ⭐
    - Full correlation matrix (13 pollutants)
    - PM2.5 vs PM10 scatter plot
    - PM2.5 vs NO2 scatter plot
    - PM2.5 vs O3 scatter plot
    - Feature correlation bar chart

---

## 🎯 How to Use This Package

### For Quick Understanding (5 minutes)
1. Open **PAMF_T_Executive_Summary.png** - Single dashboard with everything
2. Read **QUICK_SUMMARY.md** - Key findings and recommendations

### For Detailed Analysis (30 minutes)
1. Read **PM25_Dataset_Analysis_Report.md** - Full 13-section report
2. Review individual visualization files based on your focus area:
   - Missingness patterns → `pm25_missingness_analysis.png`
   - Temporal trends → `pm25_temporal_patterns.png`
   - Cross-city comparison → `pm25_cross_city_analysis.png`
   - Early warning system → `pm25_exceedance_analysis.png`

### For Research Paper / Presentation
1. **PAMF_T_Executive_Summary.png** - Main slide for overview
2. **pm25_missingness_analysis.png** - Show provenance-aware motivation
3. **pm25_temporal_patterns.png** - Show seasonal/diurnal patterns
4. **pm25_exceedance_analysis.png** - Show early warning capability
5. **pm25_cross_city_analysis.png** - Show generalization challenge

### For Model Development
1. Read recommendations section in **PM25_Dataset_Analysis_Report.md**
2. Use Python scripts as templates for:
   - Feature engineering (`pm25_advanced_visualizations.py`)
   - Data preprocessing (`pm25_data_analysis.py`)
3. Key insights for PAMF-T:
   - Missingness indicators required
   - Time-since-last-observation embeddings
   - Temporal embeddings (hour, month, city)
   - Quantile regression for uncertainty

---

## 📊 Dataset Summary

| Metric | Value |
|--------|-------|
| **Total Records** | 707,875 |
| **Time Period** | 2015-01-01 to 2020-07-01 (5.5 years) |
| **Cities** | 26 Indian urban areas |
| **Features** | 16 variables |
| **PM2.5 Coverage** | 100% (no missing targets) |
| **Extreme Events** | 137,724 (19.46% with PM2.5 > 100) |

### Top Polluted Cities
1. Jorapokhar: 162.52 µg/m³
2. Lucknow: 132.97 µg/m³
3. Patna: 131.99 µg/m³
4. Gurugram: 117.79 µg/m³
5. Delhi: 117.09 µg/m³

### Data Quality Issues
- ⚠️ Xylene: 44.17% missing (can exclude - not critical)
- ⚠️ Toluene: 13.57% missing
- ⚠️ Benzene: 9.24% missing
- ⚠️ PM10: 6.81% missing
- ✅ Other features: <4% missing

**Verdict:** ✅ **DATASET IS CLEAN & READY FOR PAMF-T MODEL**

---

## 🎯 Key Findings for PAMF-T Research

### 1. Missingness Patterns (Perfect for Provenance-Aware Training!)
- **Block Outages:** Consecutive missing periods up to 2000+ hours
- **Co-occurrence:** Organic compounds fail together (correlation 0.65-0.85)
- **City Variability:** 5% to 50% missingness across cities

### 2. Temporal Patterns (Essential for Embeddings)
- **Diurnal:** Morning peak (8-10 AM), evening peak (7-9 PM)
- **Seasonal:** Winter pollution 3x higher than summer
- **Weekly:** 5-8% lower on weekends

### 3. Extreme Events (Critical for Early Warning)
- **Frequency:** 19.46% of observations exceed 100 µg/m³
- **Severity:** Average 204 µg/m³ during extreme events
- **Distribution:** Highly concentrated in Delhi, Lucknow, Patna

### 4. Feature Correlations (For Multi-Sensor Input)
- PM10 (+0.89), NO2 (+0.67), CO (+0.58) strongly correlated with PM2.5
- O3 (-0.18) inverse relationship
- Can use correlated sensors when PM2.5 sensor fails

---

## 💡 PAMF-T Model Recommendations

### Architecture
- **Input:** 24-48 hour sequences
- **Features:** PM10, NO2, NOx, CO, SO2, O3, NH3 + missingness indicators + TSLO
- **Embeddings:** Hour, month, day-of-week, city
- **Output:** Multi-horizon quantile forecasts (Q10, Q50, Q90)

### Training Strategy
- ✅ Use provenance-aware masked loss
- ✅ Train only on observed PM2.5 values
- ✅ Split by time: Train 2015-2018, Val 2019, Test 2020
- ❌ Do NOT impute PM2.5 targets

### Evaluation
- **Stress-Test:** MCAR (10%, 25%, 50%), MAR, Block (6h, 12h, 24h, 48h)
- **Calibration:** Expected Calibration Error (ECE), Brier score
- **Exceedance:** P(PM2.5 > 100 | context) for early warning
- **Cross-City:** Train on high-coverage cities, test on low-coverage

---

## 🌍 UN SDG Alignment

- **SDG 3:** Good Health & Well-Being - Early warnings for high pollution
- **SDG 11:** Sustainable Cities - Urban air quality management
- **SDG 13:** Climate Action - Long-term pollution trend analysis

---

## 🚀 Next Steps

1. ✅ **Data Analysis** - COMPLETE (this package)
2. 🔄 **Data Preprocessing** - Create train/val/test splits with missingness indicators
3. 🔄 **Baseline Models** - Implement LSTM, GRU, Vanilla Transformer
4. 🔄 **PAMF-T Implementation** - Build provenance-aware Transformer
5. 🔄 **Stress-Testing** - Apply controlled missingness scenarios
6. 🔄 **Calibration** - Tune exceedance probability thresholds
7. 🔄 **Deployment** - Package for real-time forecasting API

---

## 📧 Contact

**RISHABH KUMAR** - RA2311003010041  
**AYUSH GAUTAM** - RA2311003010029  
**Guide:** Dr. P. Nancy (Associate Professor)

---

## 📜 Citation

If you use this analysis in your research, please cite:

```
Kumar, R., Gautam, A., & Nancy, P. (2026). 
Provenance-Aware Transformer for Robust PM2.5 Forecasting 
Under Missing and Irregular Sensor Data. 
Research Project, SRM Institute of Science and Technology.
```

---

**Generated:** January 21, 2026  
**Version:** 1.0  
**Status:** ✅ Analysis Complete - Ready for Model Development

---

✨ **All analysis complete! Your dataset is clean and ready for PAMF-T model development!** ✨
