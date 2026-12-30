"""
Replication check of Henkies, West & Deuse (2026): do our 36 phase-based features reach
about the same macro F1 as in the paper (s02, first use only = our S_1st)?

Paper setup (Section 4): StandardScaler, scikit-learn DEFAULT hyperparameters,
stratified 5-fold CV, macro F1. Paper result for s02 with their custom features
(Fig. 2, read from the bar chart): about 0.62-0.63 for RF, XGBoost, MLP and SVM,
compared to about 0.45-0.50 with raw data.

Our setup is the same, except that our 5 folds are made inside the 80 % TRAIN part
(the 20 % test set stays locked, see common.py). So we use 400 runs instead of 500.

Models (all with default settings, random_state = 42):
  rf      RandomForestClassifier
  xgboost XGBClassifier (skipped if XGBoost cannot be loaded on this Mac)
  mlp     MLPClassifier
  svm     SVC (RBF kernel)
Every model is a Pipeline: StandardScaler -> classifier. The scaler is fitted on the
training folds only, inside each CV round (never on the dev fold).

Run (Python 3.12 environment, after phase_features.py):
    .venv-ml/bin/python -u src/models/replicate_phase_paper.py --features phase --subset S_1st
    .venv-ml/bin/python -u src/models/replicate_phase_paper.py --features raw   --subset S_1st
Optional: --models rf mlp   (default: all four)
"""
import argparse
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, SEED, run_evaluation

# MLP with default settings often stops at max_iter=200 and warns; we keep the default
# (as in the paper) and only hide the repeated warning text.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="phase", choices=["phase", "raw"])
parser.add_argument("--subset", required=True, choices=["S_1st", "S_all"])
parser.add_argument("--eval", default="cv", choices=["cv", "test"])
parser.add_argument("--models", nargs="+", default=["rf", "xgboost", "mlp", "svm"],
                    choices=["rf", "xgboost", "mlp", "svm"])
args = parser.parse_args()


def xgboost_available():
    """XGBoost needs the OpenMP library (libomp), which is not installed on this Mac.
    PyTorch ships its own copy of libomp; loading that copy first lets XGBoost start
    (no extra installation needed)."""
    try:
        import ctypes
        import os

        import torch
        ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "libomp.dylib"),
                    mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass                            # not on macOS / no copy found: try XGBoost anyway
    try:
        import xgboost  # noqa: F401
        return True
    except Exception as error:          # e.g. missing libomp on macOS
        print(f"\n!! XGBoost skipped: it cannot be loaded ({type(error).__name__}). "
              "On macOS it needs the OpenMP library: brew install libomp")
        return False


def make_model(name):
    """A fresh pipeline: StandardScaler -> classifier with default settings."""
    if name == "rf":
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    elif name == "mlp":
        clf = MLPClassifier(random_state=SEED)
    elif name == "svm":
        clf = SVC(random_state=SEED)                    # RBF kernel is the default
    else:
        from xgboost import XGBClassifier
        clf = XGBClassifier(random_state=SEED, n_jobs=-1)
    return make_pipeline(StandardScaler(), clf)


MODEL_NAMES = {"rf": "RF", "xgboost": "XGBoost", "mlp": "MLP", "svm": "SVM"}

for name in args.models:
    if name == "xgboost" and not xgboost_available():
        continue

    def fit_predict(fit_df, eval_X, round_name, name=name):
        X = fit_df.drop(columns=[LABEL])
        # XGBoost needs the classes as numbers 0..7; we translate back afterwards
        encoder = LabelEncoder().fit(fit_df[LABEL])
        y = encoder.transform(fit_df[LABEL])
        model = make_model(name).fit(X, y)
        return encoder.inverse_transform(model.predict(eval_X))

    settings = {"pipeline": "StandardScaler -> " + MODEL_NAMES[name],
                "hyperparameters": "library defaults (as in the paper)", "random_state": SEED}
    run_evaluation(MODEL_NAMES[name], args.subset, args.eval, fit_predict, settings,
                   features=args.features)
