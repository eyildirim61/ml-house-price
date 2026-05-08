# 🏠 House Price Prediction

A complete ML regression pipeline predicting California house prices using scikit-learn.

## 📊 What's Inside

| Step | Description |
|------|-------------|
| EDA | Distribution plots, correlation heatmap, scatter analysis |
| Feature Engineering | 6 derived features + log transforms |
| Models | Linear, Ridge, Lasso, Random Forest, Gradient Boosting |
| Evaluation | R², MAE, RMSE with back-transform to original scale |
| Visualization | Predicted vs Actual, residuals, feature importance |

## 🏆 Results

| Model | R² | MAE |
|-------|----|-----|
| Gradient Boosting | ~0.84 | ~$27k |
| Random Forest | ~0.82 | ~$29k |
| Ridge | ~0.61 | ~$45k |
| Linear Regression | ~0.61 | ~$45k |

## 🚀 Quick Start

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## 📁 Structure

```
ml-house-price/
├── house_price_prediction.ipynb   # Main notebook
├── requirements.txt
├── plots/                         # Auto-generated charts
│   ├── price_distribution.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   ├── predicted_vs_actual.png
│   └── feature_importance.png
└── models/                        # Saved models
    ├── best_model.pkl
    └── scaler.pkl
```

## 🛠️ Tech Stack

`Python` `scikit-learn` `pandas` `numpy` `matplotlib` `seaborn` `jupyter`

## 💡 Key Findings

- **MedInc** (median income) is the strongest predictor of house price
- Log-transforming the target reduces skew and improves all models
- Ensemble methods outperform linear models by ~20% R²
- Feature engineering (e.g. `IncomePerRoom`) adds measurable signal
