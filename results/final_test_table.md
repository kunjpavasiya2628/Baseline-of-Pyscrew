ONE final run per chosen model: trained on the full 80 % training part, scored once on the locked
20 % test set (S_1st: 100 runs, S_all: 2,500 runs). Test columns: macro F1 / macro recall / accuracy in %.
CV columns: macro F1 from Table 1 for comparison.

| Model | Features | Test S_1st (F1 / recall / acc) | Test S_all (F1 / recall / acc) | CV S_1st | CV S_all |
|---|---|---|---|---|---|
| AutoGluon Tabular | phase | 63.66 / 64.38 / 62.00 | 39.97 / 39.88 / 42.48 | 60.22 ± 7.17 | 41.19 ± 0.84 |
| MiniRocket | raw | 77.94 / 78.75 / 77.00 | 52.04 / 51.77 / 53.68 | 68.78 ± 6.24 | 52.19 ± 1.11 |
| LSTM-FCN | raw | 60.07 / 62.50 / 61.00 | – | 60.46 ± 2.29 | – |
| Chronos-3 + SVM | raw | 57.94 / 58.12 / 56.00 | 45.29 / 44.75 / 46.84 | 55.01 ± 5.13 | 42.52 ± 1.30 |
| TabPFN-3.5 | phase | 67.75 / 68.12 / 67.00 | 40.66 / 42.20 / 43.16 | 68.43 ± 3.05 | 47.67 ± 1.03 |
