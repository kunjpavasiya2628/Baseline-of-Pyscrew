Macro F1 in %, 5-fold CV on the 80 % training part (mean ± std over the 5 dev folds), seed 42.
Bold = best in the column. – = not run. The locked test set is not used.

| Model | Family | Raw S_1st | Raw S_all | Phase S_1st | Phase S_all |
|---|---|---|---|---|---|
| AutoGluon Tabular | AutoML (tabular) | 43.17 ± 6.74 | 36.75 ± 2.00 | 60.22 ± 7.17 | 41.19 ± 0.84 |
| MiniRocket | Time-series classifier | **68.78 ± 6.24** | **52.19 ± 1.11** | 53.29 ± 4.64 | 33.53 ± 1.40 |
| Random Forest | Classical ML | 45.21 ± 8.05 | 33.68 ± 1.47 | 60.45 ± 6.77 | 37.00 ± 0.44 |
| XGBoost | Classical ML | 43.19 ± 7.24 | 35.03 ± 0.69 | 61.76 ± 5.84 | 38.66 ± 1.46 |
| MLP | Classical ML | 42.64 ± 5.72 | 33.89 ± 1.69 | 62.64 ± 7.67 | 37.37 ± 1.33 |
| SVM | Classical ML | 36.82 ± 6.39 | 33.06 ± 0.95 | 57.40 ± 7.63 | 32.67 ± 1.14 |
| Improved LSTM | Recurrent network | 52.25 ± 4.40 | – | 52.00 ± 9.05 | 36.07 ± 1.50 |
| LSTM-FCN | Recurrent network | 60.46 ± 2.29 | – | 58.81 ± 5.11 | 36.01 ± 0.28 |
| Informer | Transformer | 44.89 ± 7.39 | 35.41 ± 1.01 | 58.87 ± 7.70 | 36.55 ± 0.74 |
| Autoformer | Transformer | 20.32 ± 3.37 | 27.44 ± 0.98 | 59.51 ± 5.90 | 35.59 ± 1.30 |
| MOMENT + own head | Foundation model | 34.86 ± 6.93 | 33.98 ± 0.73 | – | – |
| MOMENT + SVM | Foundation model | 54.32 ± 4.62 | 41.66 ± 1.48 | – | – |
| Chronos-3 + SVM | Foundation model | 55.01 ± 5.13 | 42.52 ± 1.30 | – | – |
| TimesFM 2.5 + SVM | Foundation model | 39.83 ± 5.04 | 41.38 ± 0.99 | – | – |
| TabPFN-3.5 | Foundation model | 58.89 ± 8.06 | – | **68.43 ± 3.05** | **47.67 ± 1.03** |
| *Reference 1 (MLP, West et al. 2024)* | | *51.43* | *38.81* | – | – |
