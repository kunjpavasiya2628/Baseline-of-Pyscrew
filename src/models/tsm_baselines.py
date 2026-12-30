"""
3.2 Baseline time-series classifiers (TSM) for PyScrew s02, 8 classes.

Models (from the aeon library):
  - minirocket : MiniRocket = thousands of random convolution filters slide over
                 the curve -> simple features -> linear (ridge) classifier
  - dtw        : 1-NN DTW = predict the class of the most similar training curve,
                 where "similar" is measured with Dynamic Time Warping

Evaluation (see common.py):
  --eval cv   (default) 5-fold cross-validation on the TRAIN part, report mean ± std
  --eval test           final run on the locked test set (only once, at the very end)

Run (Python 3.12 environment, after make_splits.py):
    .venv-ml/bin/python -u src/models/tsm_baselines.py --model minirocket --subset S_1st
    .venv-ml/bin/python -u src/models/tsm_baselines.py --model minirocket --subset S_all
Add --features phase to use the 36 phase-based features instead of the 800 raw values
(then the 36 numbers are treated as one short "series", as the paper did with ROCKET).

Note: no scaler is used. The curves go in as raw torque values (like the paper).
"""
import argparse

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, SEED, run_evaluation

# DTW window (Sakoe-Chiba band) as a fraction of the curve length.
# S_1st is small -> full DTW (1.0 = no limit). S_all is 25x bigger -> 10 % band.
DTW_WINDOW = {"S_1st": 1.0, "S_all": 0.1}

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["minirocket", "dtw"])
parser.add_argument("--subset", required=True, choices=["S_1st", "S_all"])
parser.add_argument("--eval", default="cv", choices=["cv", "test"])
parser.add_argument("--features", default="raw", choices=["raw", "phase"])
args = parser.parse_args()
model_name = {"minirocket": "MiniRocket", "dtw": "1NN_DTW"}[args.model]


def to_aeon(frame):
    """aeon wants curves as (n_curves, n_channels, length), e.g. (n, 1, 800)."""
    values = frame.drop(columns=[LABEL], errors="ignore").to_numpy(np.float64)
    return values[:, np.newaxis, :]


def make_model():
    """A fresh, untrained model (a new one is made for every fold)."""
    if args.model == "minirocket":
        from aeon.classification.convolution_based import MiniRocketClassifier
        return MiniRocketClassifier(random_state=SEED, n_jobs=-1)
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    return KNeighborsTimeSeriesClassifier(
        n_neighbors=1, distance="dtw",
        distance_params={"window": DTW_WINDOW[args.subset]}, n_jobs=-1)


def fit_predict(fit_df, eval_X, round_name):
    """Train on fit_df, return predictions for eval_X."""
    clf = make_model()
    clf.fit(to_aeon(fit_df), fit_df[LABEL].to_numpy())
    return clf.predict(to_aeon(eval_X))


if args.model == "minirocket":
    settings = {"library": "aeon", "n_kernels": 10000,
                "classifier": "RidgeClassifierCV (aeon default)", "random_state": SEED}
else:
    settings = {"library": "aeon", "n_neighbors": 1, "distance": "dtw",
                "sakoe_chiba_window": DTW_WINDOW[args.subset]}
settings["scaling"] = "none"

run_evaluation(model_name, args.subset, args.eval, fit_predict, settings, features=args.features)
