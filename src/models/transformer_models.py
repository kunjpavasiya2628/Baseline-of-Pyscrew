"""
3.4 Transformer models: Informer and Autoformer, for PyScrew s02, 8 classes.

Both were designed for FORECASTING. The original code comes from the
Time-Series-Library (thuml, external/Time-Series-Library, unchanged). To classify we:
  1) take the ENCODER of the original model (input embedding + encoder layers),
  2) Informer: average the encoder output over all steps;
     Autoformer: flatten all steps into one vector (the library's own classification
     head). Averaging does NOT work for Autoformer: its last layer ("my_Layernorm")
     subtracts the average over time, so the average is always exactly 0,
  3) add a linear layer -> scores for the 8 classes.

  --model informer    Informer (Zhou et al. 2021): "ProbSparse" attention, every step
                      only looks at the most important other steps
  --model autoformer  Autoformer (Wu et al. 2021): splits the sequence into trend and
                      seasonal parts and uses "auto-correlation" instead of attention

Inputs and training are the same as for the LSTMs (lstm_models.py), so the results can
be compared directly:
  --features raw    torque curve averaged 800 -> 200 steps, z-scored
  --features phase  36 phase features as 4 steps (one per phase) x 12 values
  same 5-fold CV, 15 % of the training folds for early stopping, Adam, class weights.

Device: the Mac GPU (MPS) is used. Unlike the LSTM, both models were checked to give
the same predictions on MPS and on the CPU.

Run (Python 3.12 environment):
    .venv-ml/bin/python -u src/models/transformer_models.py --model informer --features raw --subset S_all --quick
    .venv-ml/bin/python -u src/models/transformer_models.py --model informer --features raw --subset S_1st
--quick trains only 2 epochs, prints a time estimate and saves nothing.
"""
import argparse
import copy
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, N_FOLDS, SEED, load_splits, load_subset, run_evaluation
from lstm_models import phase_sequence, raw_sequence   # same inputs as the LSTMs

# Autoformer's FFT prints this harmless PyTorch note for every batch; hide it
import warnings
warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

TSLIB_DIR = Path(__file__).resolve().parents[2] / "external" / "Time-Series-Library"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Training settings: identical to lstm_models.py
VAL_SIZE = 0.15
MAX_EPOCHS = 100
PATIENCE = 20
LEARNING_RATE = 1e-3
GRAD_CLIP = 1.0
BATCH_SIZE = {"S_1st": 16, "S_all": 64}

# Model size (the same for both models, kept small because S_1st has only 400 runs)
MODEL_SIZE = {
    "d_model": 64,       # length of the vector that represents one step inside the model
    "n_heads": 4,        # attention heads
    "e_layers": 2,       # encoder layers
    "d_ff": 128,         # inner size of the feed-forward part of each layer
    "dropout": 0.1,
    "factor": 3,         # Informer: sampled keys; Autoformer: kept time-delay peaks
    "moving_avg": 25,    # Autoformer: window of the trend / season split
    "activation": "gelu",
}
MODELS = {"informer": ("Informer", "Informer"), "autoformer": ("Autoformer", "Autoformer")}


def load_library_model(name):
    """Import models/<name>.py from Time-Series-Library."""
    if str(TSLIB_DIR) not in sys.path:
        sys.path.insert(0, str(TSLIB_DIR))
    # The library's attention file also imports Reformer ("reformer_pytorch"), which
    # Informer and Autoformer never use. An empty placeholder avoids installing it.
    if "reformer_pytorch" not in sys.modules:
        placeholder = types.ModuleType("reformer_pytorch")
        placeholder.LSHSelfAttention = None
        sys.modules["reformer_pytorch"] = placeholder
    return __import__(f"models.{name}", fromlist=["Model"]).Model


class EncoderClassifier(nn.Module):
    """Encoder of the library model + (average or flatten) + linear layer."""

    def __init__(self, library_name, n_steps, n_values, n_classes):
        super().__init__()
        settings = types.SimpleNamespace(
            task_name="classification", num_class=n_classes,
            seq_len=n_steps, enc_in=n_values,
            label_len=0, pred_len=0, dec_in=n_values, c_out=n_values, d_layers=1,
            embed="timeF", freq="h",       # calendar features: not used (we pass None)
            distil=False, output_attention=False, **MODEL_SIZE)
        full_model = load_library_model(library_name)(settings)
        self.embedding = full_model.enc_embedding    # keep only the encoder part
        self.encoder = full_model.encoder
        self.dropout = nn.Dropout(MODEL_SIZE["dropout"])
        self.flatten = library_name == "Autoformer"   # see the note at the top
        n_inputs = MODEL_SIZE["d_model"] * (n_steps if self.flatten else 1)
        self.output = nn.Linear(n_inputs, n_classes)

    def forward(self, x):                             # x: (batch, steps, values)
        z = self.embedding(x, None)                   # (batch, steps, d_model)
        z, _ = self.encoder(z, attn_mask=None)
        z = self.dropout(nn.functional.gelu(z))
        if self.flatten:
            return self.output(z.flatten(start_dim=1))   # all steps in one vector
        return self.output(z.mean(dim=1))             # average over steps -> classes


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return np.concatenate([model(part.to(DEVICE)).argmax(dim=1).cpu().numpy()
                           for part in torch.from_numpy(X).split(256)])


def train(args, fit_df, eval_X, round_name, max_epochs):
    """Train one model. Returns predicted labels for eval_X and the seconds per epoch."""
    set_seed()
    encoder = LabelEncoder().fit(fit_df[LABEL])
    y = encoder.transform(fit_df[LABEL])
    X = fit_df.drop(columns=[LABEL])

    # validation part for early stopping, taken from the training folds
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=VAL_SIZE, stratify=y, random_state=SEED)
    make_sequence = raw_sequence if args.features == "raw" else phase_sequence
    X_tr, X_val, X_eval = make_sequence(X_tr, X_val, eval_X)    # scaler fitted on X_tr

    model = EncoderClassifier(MODELS[args.model][1], X_tr.shape[1], X_tr.shape[2],
                              len(encoder.classes_)).to(DEVICE)
    weights = compute_class_weight("balanced", classes=np.arange(len(encoder.classes_)), y=y_tr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X_tensor, y_tensor = torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()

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
        if val_f1 > best_f1:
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
    print(f"\nQuick check OK: {MODELS[args.model][0]} | {args.features} | {args.subset} | {DEVICE}")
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
        "implementation": f"Time-Series-Library models/{MODELS[args.model][1]}.py encoder "
                          + ("+ flatten (library classification head)" if args.model == "autoformer"
                             else "+ average over steps") + " + linear layer",
        **MODEL_SIZE,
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
