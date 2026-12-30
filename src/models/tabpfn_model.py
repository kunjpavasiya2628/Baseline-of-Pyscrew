"""
3.5 Foundation model: TabPFN (Prior Labs), for PyScrew s02, 8 classes.

TabPFN is a foundation model for TABLES. It is a Transformer that was pre-trained on
millions of artificial (synthetic) classification tables. It learned "how to classify
any table" in general. For a new table it does NOT train: in ONE forward pass it reads
all training rows together with the new rows and predicts the new rows directly
("in-context learning", like giving examples in a prompt to a language model).
So "fit" only stores the training rows (and does light preprocessing); the work happens
in "predict".

We use the newest model, TabPFN-3.5 (default of the tabpfn package): up to 1,000,000 rows
and 20,000 features, so both our inputs fit:
  --features raw    800 torque values  (TabPFN treats them as 800 table columns)
  --features phase  36 phase features   (the kind of table TabPFN was made for)

Default settings, as for the other paper models (random_state 42). No scaler is needed:
TabPFN does its own preprocessing, fitted only on the training rows it gets.
The note on TabPFN-TS: tabpfn-time-series only does forecasting, so for classification
the TabPFN classifier itself is the right model of this family.

First run: a browser window opens once. Log in at Prior Labs (free account) and accept the
non-commercial model license; the weights are then downloaded and cached. The data stays
on this Mac.

Run (Python 3.12 environment .venv-ml, from the project folder):
    .venv-ml/bin/python -u src/models/tabpfn_model.py --features phase --subset S_1st --quick
    .venv-ml/bin/python -u src/models/tabpfn_model.py --features phase --subset S_1st
--quick: checks Mac GPU vs CPU, times one small fit+predict, prints an estimate, saves nothing.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, N_FOLDS, SEED, load_splits, load_subset, run_evaluation

parser = argparse.ArgumentParser()
parser.add_argument("--features", choices=["raw", "phase"], required=True)
parser.add_argument("--subset", choices=["S_1st", "S_all"], required=True)
parser.add_argument("--eval", choices=["cv", "test"], default="cv")
parser.add_argument("--quick", action="store_true", help="device check + time estimate only")
args = parser.parse_args()


def make_model(device="auto"):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(random_state=SEED, device=device)


def fit_predict(fit_df, eval_X, round_name):
    encoder = LabelEncoder().fit(fit_df[LABEL])
    model = make_model()
    model.fit(fit_df.drop(columns=[LABEL]).to_numpy(np.float32), encoder.transform(fit_df[LABEL]))
    return encoder.inverse_transform(model.predict(eval_X.to_numpy(np.float32)))


def quick_estimate():
    """Device check on a small sample + time estimate for the full CV."""
    df, columns = load_subset(args.subset, args.features)
    train_idx, _, fold_of_row = load_splits(args.subset)
    rows = fold_of_row.index.to_numpy()
    rng = np.random.default_rng(SEED)
    n_fit = min(1000, int(len(rows) * 0.8))
    n_pred = min(200, len(rows) - n_fit)
    sample = rng.choice(rows, n_fit + n_pred, replace=False)
    X = df.loc[sample, columns].to_numpy(np.float32)
    y = LabelEncoder().fit_transform(df.loc[sample, LABEL])
    X_fit, y_fit, X_eval = X[:n_fit], y[:n_fit], X[n_fit:]

    print(f"Quick check: {n_fit} training rows, {n_pred} rows to predict, {len(columns)} features")
    start = time.time()
    gpu = make_model("auto").fit(X_fit, y_fit)
    p_gpu = gpu.predict_proba(X_eval)
    seconds = time.time() - start
    if torch.backends.mps.is_available():
        p_cpu = make_model("cpu").fit(X_fit, y_fit).predict_proba(X_eval)
        print(f"  device check: max probability difference CPU vs Mac GPU = {np.abs(p_cpu - p_gpu).max():.2e}"
              f"  | same predictions: {np.mean(p_cpu.argmax(1) == p_gpu.argmax(1)) * 100:.1f} %")

    # one CV round trains on 4/5 of the train part and predicts 1/5; the cost grows
    # roughly with (training rows) x (rows) -> scale the measured time
    n_train_round = int(len(rows) * 0.8)
    n_eval_round = len(rows) - n_train_round
    factor = (n_train_round * (n_train_round + n_eval_round)) / (n_fit * (n_fit + n_pred))
    estimate = N_FOLDS * seconds * max(factor, 1.0) / 60
    print(f"  small fit+predict: {seconds:.1f} s -> full 5-fold CV of {args.subset} ({args.features}) "
          f"roughly {estimate:.0f} min (rough estimate, may be lower on the GPU)")


if args.quick:
    quick_estimate()
    sys.exit(0)

settings = {"pretrained_model": "TabPFN-3.5 (tabpfn default)", "package": "tabpfn",
            "hyperparameters": "defaults", "preprocessing": "TabPFN built-in (fitted on training rows)",
            "random_state": SEED}
run_evaluation("TabPFN", args.subset, args.eval, fit_predict, settings, features=args.features)
