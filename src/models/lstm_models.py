"""
3.3 LSTM models (PyTorch) for PyScrew s02, 8 classes.

Two models:
  --model lstm      "Improved LSTM": 2 LSTM layers (128 units) read the sequence step by
                    step. Their output is AVERAGED over all steps, then a linear layer
                    predicts the class.
  --model lstm_fcn  LSTM-FCN (Karim et al. 2018, "LSTM Fully Convolutional Networks for
                    Time Series Classification"): two branches side by side,
                    (1) three convolution layers that find shapes in the sequence (FCN),
                    (2) a small LSTM with the paper's "dimension shuffle" + dropout 0.8.
                    Both outputs are joined, then a linear layer predicts the class.

Two inputs:
  --features raw    the torque curve, shortened from 800 to 200 steps by averaging every
                    4 values (LSTMs forget too much over 800 steps)
  --features phase  the 36 phase-based features as a sequence of 4 steps (one step per
                    screwing phase) with 12 values per step, see phase_sequence()

Evaluation: the same 5-fold CV as for all other models (see common.py).
Inside every round, 15 % of the TRAINING folds is used as validation data for early
stopping. The dev fold is only used for scoring, never for early stopping.
Scalers are fitted on the remaining 85 % of the training folds only.

The CPU is used on purpose: PyTorch's LSTM gives wrong results on the Mac GPU (MPS).

Run (Python 3.12 environment):
    .venv-ml/bin/python -u src/models/lstm_models.py --model lstm --features raw --subset S_all --quick
    .venv-ml/bin/python -u src/models/lstm_models.py --model lstm --features raw --subset S_1st
--quick trains only 2 epochs, prints a time estimate and saves nothing.
"""
import argparse
import copy
import random
import time
import warnings

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, N_FOLDS, SEED, load_splits, load_subset, run_evaluation

warnings.filterwarnings("ignore", message="Using padding='same'")   # harmless PyTorch note

# ------------------------------------------------------------------
# Settings (fixed before the first run, not tuned)
# ------------------------------------------------------------------
DEVICE = torch.device("cpu")            # NOT mps, see above
DOWNSAMPLE = 4                          # raw curve: 800 -> 200 steps
VAL_SIZE = 0.15                         # part of the training folds for early stopping
MAX_EPOCHS = 100
PATIENCE = 20                           # stop after 20 epochs without improvement
LEARNING_RATE = 1e-3
GRAD_CLIP = 1.0                         # limits very large updates (stable training)
BATCH_SIZE = {"S_1st": 16, "S_all": 64}   # small data set -> small batches


# ------------------------------------------------------------------
# Inputs: table rows -> sequences with shape (runs, steps, values per step)
# ------------------------------------------------------------------
def raw_sequence(X_fit, *others):
    """800 torque values -> 200 steps x 1 value, z-scored with mean/std of X_fit."""
    def shorten(X):
        values = X.to_numpy(np.float32)
        return values.reshape(len(values), -1, DOWNSAMPLE).mean(axis=2)

    fit = shorten(X_fit)
    mean, std = fit.mean(), fit.std() + 1e-8
    return [((shorten(X) - mean) / std)[:, :, None].astype(np.float32)
            for X in (X_fit, *others)]


SHARED = ["mean_torque", "stddev_torque", "mean_gradient", "stddev_gradient",
          "count", "last_torque", "max_torque", "auc"]
EXTRA = ["dom_frequency", "amplitude", "head_contact_x", "head_contact_y"]


def phase_sequence(X_fit, *others):
    """36 features -> 4 steps (phases 0-3) x 12 values.
    8 values exist in every phase. The 4 extra values exist only in phase 1 or 2; in the
    other phases they are 0 (= the average after scaling, so they carry no information)."""
    scaler = StandardScaler().fit(X_fit)
    result = []
    for X in (X_fit, *others):
        scaled = scaler.transform(X)
        position = {name: i for i, name in enumerate(X.columns)}
        seq = np.zeros((len(X), 4, len(SHARED) + len(EXTRA)), dtype=np.float32)
        for phase in range(4):
            for j, feature in enumerate(SHARED + EXTRA):
                column = f"{phase}_{feature}"
                if column in position:
                    seq[:, phase, j] = scaled[:, position[column]]
        result.append(seq)
    return result


# ------------------------------------------------------------------
# Models (input: batch, steps, values)
# ------------------------------------------------------------------
class ImprovedLSTM(nn.Module):
    def __init__(self, n_steps, n_values, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(n_values, 128, num_layers=2, dropout=0.2, batch_first=True)
        self.output = nn.Linear(128, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)                 # (batch, steps, 128)
        return self.output(out.mean(dim=1))   # average over all steps -> classes


class LSTMFCN(nn.Module):
    def __init__(self, n_steps, n_values, n_classes):
        super().__init__()

        def conv_block(n_in, n_out, kernel):
            return nn.Sequential(nn.Conv1d(n_in, n_out, kernel, padding="same"),
                                 nn.BatchNorm1d(n_out), nn.ReLU())

        # Branch 1: fully convolutional network (filters and kernels from the paper)
        self.fcn = nn.Sequential(conv_block(n_values, 128, 8),
                                 conv_block(128, 256, 5),
                                 conv_block(256, 128, 3))
        # Branch 2: LSTM with "dimension shuffle": steps and values are swapped, so the
        # LSTM gets the whole sequence of one value at once
        self.lstm = nn.LSTM(n_steps, 128, batch_first=True)
        self.dropout = nn.Dropout(0.8)
        self.output = nn.Linear(128 + 128, n_classes)

    def forward(self, x):
        shuffled = x.transpose(1, 2)                       # (batch, values, steps)
        shapes = self.fcn(shuffled).mean(dim=2)            # average over time
        _, (last_hidden, _) = self.lstm(shuffled)
        memory = self.dropout(last_hidden[-1])
        return self.output(torch.cat([shapes, memory], dim=1))


MODELS = {"lstm": ("LSTM", ImprovedLSTM), "lstm_fcn": ("LSTM_FCN", LSTMFCN)}


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


@torch.no_grad()
def predict(model, X):
    """Predicted class number for every sequence."""
    model.eval()
    return np.concatenate([model(part.to(DEVICE)).argmax(dim=1).cpu().numpy()
                           for part in torch.from_numpy(X).split(256)])


def train(args, fit_df, eval_X, round_name, max_epochs):
    """Train one model. Returns predicted labels for eval_X and the seconds per epoch."""
    set_seed()
    encoder = LabelEncoder().fit(fit_df[LABEL])            # class names -> 0..7
    y = encoder.transform(fit_df[LABEL])
    X = fit_df.drop(columns=[LABEL])

    # 1) validation part for early stopping, taken from the training folds
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=VAL_SIZE, stratify=y, random_state=SEED)

    # 2) scale + build sequences (scaler fitted on X_tr only)
    make_sequence = raw_sequence if args.features == "raw" else phase_sequence
    X_tr, X_val, X_eval = make_sequence(X_tr, X_val, eval_X)

    # 3) model, loss (rare classes count more), optimiser
    model = MODELS[args.model][1](X_tr.shape[1], X_tr.shape[2], len(encoder.classes_)).to(DEVICE)
    weights = compute_class_weight("balanced", classes=np.arange(len(encoder.classes_)), y=y_tr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X_tensor, y_tensor = torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()

    # 4) training loop with early stopping on the validation macro F1
    best_f1, best_epoch, best_weights = -1.0, 0, None
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(X_tensor)).split(BATCH_SIZE[args.subset]):
            optimizer.zero_grad()
            loss = loss_fn(model(X_tensor[batch].to(DEVICE)), y_tensor[batch].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        val_f1 = f1_score(y_val, predict(model, X_val), average="macro", zero_division=0)
        if val_f1 > best_f1:                               # better -> remember the weights
            best_f1, best_epoch = val_f1, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch % 10 == 0:
            print(f"    [{round_name}] epoch {epoch:3d} | validation F1 {100 * val_f1:5.1f} % "
                  f"| best {100 * best_f1:5.1f} % (epoch {best_epoch}) "
                  f"| {time.time() - start:6.0f} s", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    seconds_per_epoch = (time.time() - start) / epoch
    print(f"    [{round_name}] stopped after {epoch} epochs, best epoch {best_epoch}", flush=True)

    # 5) go back to the best weights and predict
    model.load_state_dict(best_weights)
    return encoder.inverse_transform(predict(model, X_eval)), seconds_per_epoch


def quick_estimate(args):
    """Train 2 epochs on the first round and estimate the time of the full run."""
    df, columns = load_subset(args.subset, args.features)
    _, _, fold_of_row = load_splits(args.subset)
    fit_df = df.loc[fold_of_row.index[fold_of_row != 0], columns + [LABEL]]
    dev_X = df.loc[fold_of_row.index[fold_of_row == 0], columns]
    _, seconds = train(args, fit_df, dev_X, "quick", max_epochs=2)
    low, high = (N_FOLDS * n * seconds / 60 for n in (PATIENCE + 10, MAX_EPOCHS))
    print(f"\nQuick check OK: {MODELS[args.model][0]} | {args.features} | {args.subset}")
    print(f"{seconds:.1f} s per epoch -> full 5-fold run: about {low:.0f} to {high:.0f} minutes "
          f"(depends on early stopping). Nothing was saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--features", default="raw", choices=["raw", "phase"])
    parser.add_argument("--subset", required=True, choices=["S_1st", "S_all"])
    parser.add_argument("--eval", default="cv", choices=["cv", "test"])
    parser.add_argument("--quick", action="store_true", help="2 epochs + time estimate only")
    args = parser.parse_args()

    if args.quick:
        quick_estimate(args)
        return

    def fit_predict(fit_df, eval_X, round_name):
        return train(args, fit_df, eval_X, round_name, MAX_EPOCHS)[0]

    settings = {
        "input": ("torque averaged 800 -> 200 steps, z-score" if args.features == "raw"
                  else "4 steps (phases) x 12 values, StandardScaler"),
        "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE[args.subset], "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "early_stopping": f"macro F1 on {VAL_SIZE:.0%} of the training folds",
        "loss": "cross entropy with balanced class weights", "grad_clip": GRAD_CLIP,
        "device": str(DEVICE), "random_state": SEED,
    }
    run_evaluation(MODELS[args.model][0], args.subset, args.eval, fit_predict, settings,
                   features=args.features)


if __name__ == "__main__":
    main()
