# PyScrew s02 baselines (surface friction, 8 classes)

Baselines for classifying the 8 surface conditions of PyScrew scenario s02 from the torque curve.
Progress, results and to-do list: see **PROGRESS.md**.

## Results

Macro F1 in %. CV = mean ± std over 5 folds on the 80 % training part. Test = one final run on the locked 20 % test set.

| Model | Input | CV, first use | CV, all runs | Test, first use | Test, all runs |
|---|---|---|---|---|---|
| MiniRocket | raw torque | **68.8 ± 6.2** | **52.2 ± 1.1** | **77.9** | **52.0** |
| TabPFN-3.5 | phase features | 68.4 ± 3.1 | 47.7 ± 1.0 | 67.8 | 40.7 |
| LSTM-FCN | raw torque | 60.5 ± 2.3 | – | 60.1 | – |
| AutoGluon Tabular | phase features | 60.2 ± 7.2 | 41.2 ± 0.8 | 63.7 | 40.0 |
| Chronos-3 + SVM | raw torque | 55.0 ± 5.1 | 42.5 ± 1.3 | 57.9 | 45.3 |

Published MLP reference (West et al. 2024): 51.4 for first use, 38.8 for all runs. The splits are not necessarily the same.

These are the five models chosen for the final test. All 15 models: [results/final_cv_table.md](results/final_cv_table.md)

## Folder structure

```
pyscrew-baseline/
├── README.md, PROGRESS.md
├── requirements.txt          packages for .venv     (Python 3.15, pyscrew)
├── requirements-ml.txt       packages for .venv-ml  (Python 3.12, models)
├── requirements-moment.txt   packages for .venv-moment (Python 3.11, MOMENT only)
├── src/
│   ├── data/                 step 1-3: download, analysis, model tables      (.venv)
│   │   ├── load_data.py          download s02 with pyscrew, first look
│   │   ├── eda_s02.py            data analysis -> plots/
│   │   ├── build_dataset.py      -> datasets/s02_torque800.csv (800 torque values)
│   │   └── phase_features.py     -> datasets/s02_phase36.csv   (36 phase features)
│   ├── common.py             shared settings (seed 42, 5 folds), data loading, metrics, CV loop
│   ├── make_splits.py        locked 20 % test split + 5 CV folds -> splits/   (.venv-ml)
│   └── models/               one script per model family                       (.venv-ml)
│       ├── autogluon_tabular.py      AutoGluon Tabular
│       ├── tsm_baselines.py          MiniRocket, 1-NN DTW (aeon)
│       ├── replicate_phase_paper.py  RF, XGBoost, MLP, SVM
│       ├── lstm_models.py            Improved LSTM, LSTM-FCN
│       ├── transformer_models.py     Informer, Autoformer
│       ├── moment_model.py           MOMENT foundation model   (.venv-moment)
│       ├── tabpfn_model.py           TabPFN foundation model (TabPFN-3.5)
│       └── forecasting_fm_model.py   Chronos-3, TimesFM 2.5 (embeddings + SVM)
├── data/                     pyscrew download (cache, not in git)
├── datasets/                 model tables (raw + phase)
├── splits/                   split_<subset>.csv, cv5_<subset>.csv
├── results/                  results/<model>/<raw|phase>/<subset>/<cv|test>/
├── plots/                    data analysis plots
├── papers/                   reference papers (links)
└── external/Time-Series-Library/   original Informer/Autoformer code (unchanged)
```

All paths are relative to the project folder, so the scripts work from anywhere.
The commands below are run from the project folder.

## 1. Environments

```sh
# data environment (pyscrew needs Python >= 3.11; we use 3.15)
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
# model environment (Python 3.12)
python3.12 -m venv .venv-ml && .venv-ml/bin/python -m pip install -r requirements-ml.txt
# MOMENT environment (Python 3.11, momentfm pins old numpy/transformers)
.venv/bin/uv venv .venv-moment --python 3.11 && .venv/bin/uv pip install --python .venv-moment/bin/python -r requirements-moment.txt
```

Informer/Autoformer use the original Time-Series-Library code (not stored in this repo):

```sh
git clone https://github.com/thuml/Time-Series-Library.git external/Time-Series-Library
git -C external/Time-Series-Library checkout 4e938a1
```

## 2. Data

```sh
.venv/bin/python src/data/load_data.py         # download s02 into data/
.venv/bin/python src/data/eda_s02.py           # plots/ + plots/summary.txt
.venv/bin/python src/data/build_dataset.py     # datasets/s02_torque800.csv
.venv/bin/python src/data/phase_features.py    # datasets/s02_phase36.csv
.venv-ml/bin/python src/make_splits.py         # splits/ (locked test set + 5 folds)
```

## 3. Models

Evaluation: the 20 % test set is locked. Every model is scored with 5-fold cross-validation
on the 80 % training part (mean ± std over the 5 dev folds). Every model script takes
`--subset S_1st|S_all` and `--features raw|phase`. `--eval test` only once, at the very end.

```sh
.venv-ml/bin/python -u src/models/tsm_baselines.py --model minirocket --subset S_1st --features raw
.venv-ml/bin/python -u src/models/autogluon_tabular.py --subset S_1st --features phase     # 600 s per fold
.venv-ml/bin/python -u src/models/replicate_phase_paper.py --subset S_1st --features phase # RF, XGBoost, MLP, SVM
caffeinate -i .venv-ml/bin/python -u src/models/lstm_models.py --model lstm_fcn --subset S_1st --features raw
caffeinate -i .venv-ml/bin/python -u src/models/transformer_models.py --model informer --subset S_1st --features phase
```

- `lstm_models.py --model lstm|lstm_fcn` runs on the CPU (the Mac GPU gives wrong LSTM results).
- `transformer_models.py --model informer|autoformer` runs on the Mac GPU.
- Add `--quick` to the neural models for a 2-epoch time estimate (nothing is saved).
- `caffeinate -i` keeps the Mac awake during long runs.
- MOMENT (`.venv-moment`): `.venv-moment/bin/python -u src/models/moment_model.py --method head|svm --subset S_1st|S_all`
  (`head` = MOMENT's own classification head on the frozen encoder, `svm` = embeddings + SVM; raw curves only).
- TabPFN: `.venv-ml/bin/python -u src/models/tabpfn_model.py --features raw|phase --subset S_1st|S_all [--quick]`
  (first run opens a browser once: free Prior Labs login + non-commercial license for the weights).
- Chronos / TimesFM: `.venv-ml/bin/python -u src/models/forecasting_fm_model.py --model chronos|timesfm --subset S_1st|S_all [--quick]`

Results: `results/<model>/<raw|phase>/<subset>/cv/summary.json`, `per_round_metrics.csv`, `confusion_matrix.csv`.
