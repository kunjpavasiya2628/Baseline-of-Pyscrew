"""
3.1 AutoGluon_Tabular baseline for PyScrew s02 (surface friction), 8 classes.

TabularPredictor, label="class_value", eval_metric="f1_macro", presets="medium_quality".
Input = the 800 torque columns only (workpiece_usage is NOT a feature).
Note: we use TabularPredictor, NOT TimeSeriesPredictor
(TimeSeriesPredictor forecasts future values; it does not classify).

Evaluation (see common.py):
  --eval cv   (default) 5-fold cross-validation on the TRAIN part, report mean ± std
  --eval test           final run on the locked test set (only once, at the very end)
AutoGluon additionally holds out part of its training rows internally to pick and
weight its models; that part also comes from the training folds, never from dev/test.

Run (Python 3.12 environment, after make_splits.py):
    .venv-ml/bin/python -u src/models/autogluon_tabular.py --subset S_1st
    .venv-ml/bin/python -u src/models/autogluon_tabular.py --subset S_all
Optional: --time-limit 1800   (seconds per fold, default 600)
          --features phase   (36 phase-based features instead of the 800 raw values)
"""
import argparse
import shutil
from pathlib import Path

from autogluon.tabular import TabularPredictor

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, result_dir, run_evaluation

parser = argparse.ArgumentParser()
parser.add_argument("--subset", required=True, choices=["S_1st", "S_all"])
parser.add_argument("--eval", default="cv", choices=["cv", "test"])
parser.add_argument("--time-limit", type=int, default=600,
                    help="seconds of training per fold (CV runs this 5 times)")
parser.add_argument("--features", default="raw", choices=["raw", "phase"])
args = parser.parse_args()

MODEL_NAME = "AutoGluon_Tabular"
out_dir = result_dir(MODEL_NAME, args.subset, args.eval, args.features)


def fit_predict(fit_df, eval_X, round_name):
    """Train AutoGluon on fit_df, return predictions for eval_X."""
    model_dir = (_Path(__file__).resolve().parents[2] / "models_saved" / MODEL_NAME.lower() / args.features / args.subset
                 / args.eval / round_name)
    if model_dir.exists():
        shutil.rmtree(model_dir)                      # start fresh

    predictor = TabularPredictor(
        label=LABEL,
        eval_metric="f1_macro",
        path=str(model_dir),
        verbosity=1,                                  # less printing
    ).fit(
        fit_df,
        presets="medium_quality",
        time_limit=args.time_limit,
    )

    # Leaderboard = score of every model on AutoGluon's own internal validation part
    leaderboard = predictor.leaderboard(silent=True)
    leaderboard.to_csv(out_dir / f"leaderboard_{round_name}.csv", index=False)
    print(f"  [{round_name}] best model: {predictor.model_best}", flush=True)

    y_pred = predictor.predict(eval_X).to_numpy()

    # In CV mode the fold models are not needed afterwards: delete them to save disk space
    if args.eval == "cv":
        shutil.rmtree(model_dir)
    return y_pred


settings = {"presets": "medium_quality", "eval_metric": "f1_macro",
            "time_limit_s_per_round": args.time_limit}

run_evaluation(MODEL_NAME, args.subset, args.eval, fit_predict, settings, features=args.features)
