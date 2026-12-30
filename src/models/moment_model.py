"""
3.5 Foundation model: MOMENT (Goswami et al., ICML 2024), for PyScrew s02, 8 classes.

MOMENT is a Transformer (T5 encoder) that was PRE-TRAINED on a very large collection of
time series ("Time-series Pile") by hiding parts of a series and reconstructing them.
We use the pre-trained model "AutonLab/MOMENT-1-large" (385 M parameters) and do NOT
change its weights (the encoder stays frozen).

How MOMENT looks at one screw run:
  1) the curve must have length 512 -> our 800 torque values are resampled to 512 points
     (linear interpolation, so the WHOLE curve is kept, nothing is cut);
  2) MOMENT normalises every curve on its own (RevIN: subtract the curve's mean, divide by
     its std). NOTE: this removes the overall torque level of the curve;
  3) the curve is cut into 64 patches of 8 points, every patch becomes a vector, and
     24 Transformer layers turn them into 64 vectors of size 1024;
  4) averaging the 64 vectors gives ONE vector of 1024 numbers per run (the "embedding").

Two ways to classify (choose with --method):
  --method head   "direct classification" (what the professor asked for): MOMENT's own
                  classification head (dropout + linear layer 1024 -> 8 classes) is trained
                  on top of the frozen encoder ("linear probing"). Training as for the LSTMs:
                  Adam, class weights, early stopping on 15 % of the training folds.
  --method svm    the protocol of the MOMENT paper: embeddings -> StandardScaler -> SVM (RBF);
                  C is chosen by a small grid search inside the training folds only.

Speed trick: because the encoder is frozen and uses no labels, the embedding of a run is
always the same. So every run goes through MOMENT only ONCE; the embeddings are cached in
datasets/moment_embeddings_<subset>.npy and every CV round reuses them. (This is exactly
the same as running the frozen encoder again in every epoch, only much faster.)
No leakage: the embedding uses only that one run's curve (no labels, nothing fitted on other runs).

Phase features are not used here: MOMENT is a model for curves, and 36 summary numbers
have no time order.

Run (Python 3.11 environment .venv-moment, from the project folder):
    .venv-moment/bin/python -u src/models/moment_model.py --method head --subset S_1st
    .venv-moment/bin/python -u src/models/moment_model.py --method svm  --subset S_1st
--quick embeds only 64 runs, prints a time estimate for the subset and saves nothing.
"""
import argparse
import copy
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, ROOT, SEED, load_subset, run_evaluation

warnings.filterwarnings("ignore", category=FutureWarning)       # old transformers version

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
MODEL_ID = "AutonLab/MOMENT-1-large"
SEQ_LEN = 512                           # MOMENT input length
EMBED_BATCH = 32                        # runs per forward pass through MOMENT
# head training: same settings as the LSTMs / Transformers (lstm_models.py)
VAL_SIZE = 0.15
MAX_EPOCHS = 100
PATIENCE = 20
LEARNING_RATE = 1e-3
BATCH_SIZE = {"S_1st": 16, "S_all": 64}
SVM_C_GRID = [0.1, 1, 10, 100, 1000]

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["head", "svm"], required=True)
parser.add_argument("--subset", choices=["S_1st", "S_all"], required=True)
parser.add_argument("--eval", choices=["cv", "test"], default="cv")
parser.add_argument("--quick", action="store_true", help="time estimate only, saves nothing")
args = parser.parse_args()


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# ------------------------------------------------------------------
# 1) Curves -> MOMENT embeddings (computed once, then cached)
# ------------------------------------------------------------------
def resample(X):
    """800 values -> 512 values per run (linear interpolation over the whole curve)."""
    old = np.linspace(0, 1, X.shape[1])
    new = np.linspace(0, 1, SEQ_LEN)
    return np.stack([np.interp(new, old, row) for row in X]).astype(np.float32)


def load_moment():
    """The pre-trained MOMENT model in "embedding" mode (weights are not changed)."""
    from momentfm import MOMENTPipeline
    model = MOMENTPipeline.from_pretrained(MODEL_ID, model_kwargs={"task_name": "embedding"})
    model.init()
    return model.eval()


@torch.no_grad()
def embed(model, X, device):
    """X: (n, 512) -> embeddings (n, 1024). Mean over the 64 patches."""
    model = model.to(device)
    out = []
    for start in range(0, len(X), EMBED_BATCH):
        x = torch.tensor(X[start:start + EMBED_BATCH]).unsqueeze(1).to(device)   # (b, 1, 512)
        out.append(model.embed(x_enc=x, reduction="mean").embeddings.float().cpu().numpy())
        if start == 0 or (start // EMBED_BATCH) % 20 == 0:
            print(f"    embedded {min(start + EMBED_BATCH, len(X)):6d} / {len(X)} runs", flush=True)
    return np.concatenate(out)


def choose_device(model, X):
    """Use the Mac GPU only if it gives the same embeddings as the CPU (the LSTM did not!)."""
    if not torch.backends.mps.is_available():
        return "cpu"
    sample = X[:8]
    cpu = embed(model, sample, "cpu")
    mps = embed(model, sample, "mps")
    diff = float(np.abs(cpu - mps).max())
    print(f"  device check: max difference CPU vs Mac GPU = {diff:.2e}", flush=True)
    return "mps" if diff < 1e-3 else "cpu"


def get_embeddings(subset):
    """Embeddings for every run of the subset, as a dict {row index -> vector}."""
    df, columns = load_subset(subset, "raw")
    cache = ROOT / "datasets" / f"moment_embeddings_{subset}.npz"
    if cache.exists() and not args.quick:
        data = np.load(cache)
        if np.array_equal(data["index"], df.index.to_numpy()):
            print(f"Using cached MOMENT embeddings: {cache}")
            return dict(zip(data["index"], data["embeddings"]))

    X = resample(df[columns].to_numpy(dtype=np.float32))
    print(f"Loading {MODEL_ID} (downloaded once from Hugging Face, ~1.5 GB) ...", flush=True)
    model = load_moment()
    device = choose_device(model, X)
    print(f"  using device: {device}", flush=True)

    if args.quick:
        start = time.time()
        embed(model, X[:64], device)
        per_run = (time.time() - start) / 64
        print(f"\nQUICK: {per_run * 1000:.0f} ms per run -> embedding all {len(X)} runs of {subset} "
              f"takes about {per_run * len(X) / 60:.1f} min (only once, then cached). "
              f"Training the head / SVM afterwards takes a few minutes.")
        sys.exit(0)

    start = time.time()
    E = embed(model, X, device)
    print(f"  embeddings {E.shape} in {(time.time() - start) / 60:.1f} min -> saved to {cache}")
    np.savez(cache, index=df.index.to_numpy(), embeddings=E)
    return dict(zip(df.index.to_numpy(), E))


# ------------------------------------------------------------------
# 2a) Direct classification: MOMENT's own classification head
# ------------------------------------------------------------------
def predict(head, E):
    head.eval()
    with torch.no_grad():
        # the head averages over patches (dim 1); our embedding is already that average
        return head(torch.tensor(E).unsqueeze(1)).argmax(1).numpy()


def train_head(E, y_text):
    set_seed()
    encoder = LabelEncoder().fit(y_text)
    y = encoder.transform(y_text)
    E_tr, E_val, y_tr, y_val = train_test_split(
        E, y, test_size=VAL_SIZE, stratify=y, random_state=SEED)

    head = copy.deepcopy(HEAD_TEMPLATE)          # fresh, untrained MOMENT head every round
    weights = compute_class_weight("balanced", classes=np.arange(len(encoder.classes_)), y=y_tr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    E_tensor = torch.tensor(E_tr).unsqueeze(1)
    y_tensor = torch.tensor(y_tr)

    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        head.train()
        for batch in torch.randperm(len(E_tensor)).split(BATCH_SIZE[args.subset]):
            optimizer.zero_grad()
            loss = loss_fn(head(E_tensor[batch]), y_tensor[batch])
            loss.backward()
            optimizer.step()
        val_f1 = f1_score(y_val, predict(head, E_val), average="macro")
        if val_f1 > best_f1:
            best_f1, best_epoch, best_state = val_f1, epoch, copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    head.load_state_dict(best_state)
    print(f"    head: best epoch {best_epoch} (val F1 {100 * best_f1:.1f} %)", flush=True)
    return head, encoder


# ------------------------------------------------------------------
# 2b) MOMENT paper protocol: embeddings -> SVM
# ------------------------------------------------------------------
def train_svm(E, y_text):
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED))
    search = GridSearchCV(svm, {"svc__C": SVM_C_GRID}, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    search.fit(E, y_text)                         # only the training folds are used here
    print(f"    SVM: best C = {search.best_params_['svc__C']}", flush=True)
    return search.best_estimator_


# ------------------------------------------------------------------
# 3) 5-fold CV with the shared loop (common.py)
# ------------------------------------------------------------------
embeddings = get_embeddings(args.subset)

if args.method == "head":
    # MOMENT's own classification head class (the same one MOMENTPipeline builds for
    # task_name="classification"), created once with seed 42 and copied in every round
    from momentfm.models.moment import ClassificationHead
    set_seed()
    HEAD_TEMPLATE = ClassificationHead(n_channels=1, d_model=next(iter(embeddings.values())).shape[0],
                                       n_classes=8, head_dropout=0.1, reduction="mean")


def fit_predict(fit_df, eval_X, round_name):
    E_fit = np.stack([embeddings[i] for i in fit_df.index])
    E_eval = np.stack([embeddings[i] for i in eval_X.index])
    y_text = fit_df[LABEL].to_numpy()
    if args.method == "head":
        head, encoder = train_head(E_fit, y_text)
        return encoder.inverse_transform(predict(head, E_eval))
    return train_svm(E_fit, y_text).predict(E_eval)


settings = {"pretrained_model": MODEL_ID, "encoder": "frozen", "input": "800 -> 512 (linear interpolation)",
            "normalisation": "RevIN per curve (MOMENT built-in)", "embedding": "mean over 64 patches (1024)",
            "method": args.method, "random_state": SEED}
if args.method == "head":
    settings.update({"head": "MOMENT ClassificationHead (dropout 0.1 + linear 1024 -> 8)",
                     "optimizer": "Adam", "learning_rate": LEARNING_RATE,
                     "batch_size": BATCH_SIZE[args.subset], "max_epochs": MAX_EPOCHS,
                     "patience": PATIENCE, "early_stopping": f"macro F1 on {VAL_SIZE:.0%} of the training folds",
                     "loss": "cross entropy with balanced class weights"})
else:
    settings.update({"classifier": "StandardScaler + SVC(rbf)",
                     "C_grid": SVM_C_GRID, "C_selection": "3-fold grid search inside the training folds"})

model_name = "MOMENT_head" if args.method == "head" else "MOMENT_svm"
run_evaluation(model_name, args.subset, args.eval, fit_predict, settings, features="raw")
