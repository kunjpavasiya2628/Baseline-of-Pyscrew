"""
Shared helpers used by every model script (autogluon_tabular.py, tsm_baselines.py, ...).

Evaluation protocol (as requested by the professor):
  - The 20 % TEST set (splits/split_<subset>.csv) is locked away. It is not used
    for training, tuning or model selection.
  - The 80 % TRAIN part is split again into 5 stratified folds (splits/cv5_<subset>.csv).
    Each fold is used once as the DEV set while the model trains on the other 4 folds.
  - We report mean ± std of the scores over the 5 dev folds, and tune on them.
  - Only at the very end, for the final chosen models, can we run once with
    --eval test (train on all 80 %, score on the 20 % test set).

Both split files are made by make_splits.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ------------------------------------------------------------------
# Settings shared by all scripts
# ------------------------------------------------------------------
SEED = 42
N_FOLDS = 5
TORQUE_COLUMNS = [f"to{i:03d}" for i in range(1, 801)]   # to001 ... to800
LABEL = "class_value"
# project folder (common.py is in src/), so scripts work from any folder
ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "splits"

# Two possible model inputs. Both tables have the same rows in the same order,
# so the same split files work for both.
#   raw   : the 800 torque values (build_dataset.py)
#   phase : the 36 phase-based features of Henkies, West & Deuse 2026 (phase_features.py)
FEATURE_FILES = {
    "raw": ROOT / "datasets/s02_torque800.csv",
    "phase": ROOT / "datasets/s02_phase36.csv",
}
NOT_FEATURES = ["workpiece_usage", LABEL]   # never used as model input


def load_subset(subset, features="raw"):
    """Load the table and keep only the rows of the subset.
    S_1st = first use of each workpiece (workpiece_usage == 0), S_all = all rows.
    The row index (= row number in the CSV) is kept; the split files refer to it.
    Returns the table and the list of feature columns."""
    df = pd.read_csv(FEATURE_FILES[features])
    if subset == "S_1st":
        df = df[df["workpiece_usage"] == 0]
    feature_columns = [c for c in df.columns if c not in NOT_FEATURES]
    return df, feature_columns


def load_splits(subset):
    """Read the saved split files.
    Returns train_idx, test_idx (row numbers) and fold_of_row (row number -> fold 0..4,
    only for TRAIN rows)."""
    split = pd.read_csv(SPLIT_DIR / f"split_{subset}.csv")
    train_idx = split.loc[split["set"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["set"] == "test", "row_index"].to_numpy()
    folds = pd.read_csv(SPLIT_DIR / f"cv{N_FOLDS}_{subset}.csv")
    fold_of_row = folds.set_index("row_index")["fold"]
    # Safety check: the folds must contain exactly the train rows (never a test row)
    assert set(fold_of_row.index) == set(train_idx), "CV folds do not match the train set!"
    return train_idx, test_idx, fold_of_row


def compute_metrics(y_true, y_pred):
    """All scores we report. 'macro' = every class counts equally."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def result_dir(model_name, subset, mode, features="raw"):
    """results/<model>/<raw or phase>/<subset>/<cv or test>/"""
    path = ROOT / "results" / model_name.lower() / features / subset / mode
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_evaluation(model_name, subset, mode, fit_predict, settings, features="raw"):
    """Train + score a model with the chosen protocol.

    mode = "cv"   -> 5 rounds: train on 4 train folds, score on the 5th (dev) fold
    mode = "test" -> 1 round : train on all train rows, score on the locked test set

    features = "raw" (800 torque values) or "phase" (36 phase-based features)

    fit_predict(fit_df, eval_X, round_name) is written by each model script:
      fit_df : rows to train on (feature columns + label)
      eval_X : rows to predict (feature columns only, the labels stay hidden)
      returns: the predicted labels for eval_X
    """
    df, feature_columns = load_subset(subset, features)
    train_idx, test_idx, fold_of_row = load_splits(subset)
    classes = sorted(df[LABEL].unique())
    out_dir = result_dir(model_name, subset, mode, features)

    # Which rows are used for training / scoring in each round
    if mode == "cv":
        rounds = []
        for k in range(N_FOLDS):
            dev_rows = fold_of_row.index[fold_of_row == k].to_numpy()
            fit_rows = fold_of_row.index[fold_of_row != k].to_numpy()
            rounds.append((f"fold{k}", fit_rows, dev_rows))
        print(f"\n{model_name} | {features} features ({len(feature_columns)}) | {subset} | {N_FOLDS}-fold CV on the TRAIN part "
              f"({len(train_idx)} runs). The test set is NOT used.")
    else:
        rounds = [("test", train_idx, test_idx)]
        print(f"\n{model_name} | {features} features ({len(feature_columns)}) | {subset} | FINAL run on the locked TEST set "
              f"({len(test_idx)} runs). Use this only once, for the final models!")

    rows = []
    cm_total = np.zeros((len(classes), len(classes)), dtype=int)
    for round_name, fit_rows, eval_rows in rounds:
        fit_df = df.loc[fit_rows, feature_columns + [LABEL]]
        eval_X = df.loc[eval_rows, feature_columns]
        y_true = df.loc[eval_rows, LABEL].to_numpy()   # only used for scoring

        start = time.time()
        y_pred = np.asarray(fit_predict(fit_df, eval_X, round_name))
        seconds = time.time() - start

        scores = compute_metrics(y_true, y_pred)
        cm_total += confusion_matrix(y_true, y_pred, labels=classes)
        rows.append({"round": round_name, "n_train": len(fit_rows), "n_eval": len(eval_rows),
                     **scores, "time_s": round(seconds, 1)})
        print(f"  {round_name}: F1 {100 * scores['f1_macro']:6.2f} %  | recall "
              f"{100 * scores['recall_macro']:6.2f} %  | acc {100 * scores['accuracy']:6.2f} %"
              f"  | {seconds:7.1f} s", flush=True)

    # ---- Summary: mean and standard deviation over the rounds ----
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "per_round_metrics.csv", index=False)
    metric_names = list(compute_metrics(y_true, y_pred).keys())
    summary = {name: {"mean": float(table[name].mean()),
                      "std": float(table[name].std(ddof=0))} for name in metric_names}

    print(f"\n===== {model_name} | {features} | {subset} | {mode} =====")
    for name in metric_names:
        if mode == "cv":
            print(f"{name:>18}: {100 * summary[name]['mean']:6.2f} ± {100 * summary[name]['std']:5.2f} %")
        else:
            print(f"{name:>18}: {100 * summary[name]['mean']:6.2f} %")

    # Confusion matrix summed over all rounds: rows = true class, columns = predicted class
    pd.DataFrame(cm_total, index=classes, columns=classes).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "summary.json").write_text(json.dumps({
        "model": model_name, "features": features, "n_features": len(feature_columns),
        "subset": subset, "mode": mode,
        "n_rounds": len(rounds), "metrics": summary,
        "total_time_s": round(float(table["time_s"].sum()), 1),
        "settings": settings,
    }, indent=2))
    print(f"\nSaved: {out_dir}/summary.json, per_round_metrics.csv, confusion_matrix.csv")
