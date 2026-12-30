"""
3.5 Foundation models for FORECASTING used for classification: Chronos and TimesFM.

Both models were pre-trained on huge collections of time series to PREDICT THE FUTURE of a
series. They have no classification mode. So we use them the same way as MOMENT + SVM
(moment_model.py --method svm, the protocol of the MOMENT paper):
  1) the pre-trained model reads one torque curve (all 800 values, weights NOT changed)
     and gives one vector per patch of the curve;
  2) averaging over the patches gives ONE vector per run (the "embedding");
  3) StandardScaler + SVM (RBF) classify the embeddings; C is chosen by a small grid search
     inside the training folds only.

  --model chronos   Chronos-3 (Amazon, "amazon/chronos-3-base"): Transformer encoder;
                    the curve is cut into patches, each patch becomes a token
  --model timesfm   TimesFM 2.5 (Google, "google/timesfm-2.5-200m-pytorch", 200 M parameters):
                    decoder-only Transformer (like GPT), patches of 32 values,
                    20 layers, vectors of 1280 numbers

Both normalise every curve themselves (like MOMENT), which removes the torque level.
The embedding of a run depends only on that run's curve (no labels, nothing fitted on other
runs), so all embeddings are computed ONCE and cached in
datasets/<model>_embeddings_<subset>.npz; every CV round reuses them.
Raw curves only (36 phase features have no time order).

Run (Python 3.12 environment .venv-ml, from the project folder):
    .venv-ml/bin/python -u src/models/forecasting_fm_model.py --model chronos --subset S_1st --quick
    .venv-ml/bin/python -u src/models/forecasting_fm_model.py --model chronos --subset S_1st
--quick: downloads the model, checks Mac GPU vs CPU, prints a time estimate, saves nothing.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # common.py is in src/
from common import LABEL, ROOT, SEED, load_subset, run_evaluation

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_IDS = {"chronos": "amazon/chronos-3-base", "timesfm": "google/timesfm-2.5-200m-pytorch"}
EMBED_BATCH = 32
SVM_C_GRID = [0.1, 1, 10, 100, 1000]

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["chronos", "timesfm"], required=True)
parser.add_argument("--subset", choices=["S_1st", "S_all"], required=True)
parser.add_argument("--eval", choices=["cv", "test"], default="cv")
parser.add_argument("--quick", action="store_true", help="device check + time estimate only")
args = parser.parse_args()
MODEL_ID = MODEL_IDS[args.model]


# ------------------------------------------------------------------
# 1) Load the pre-trained model and turn curves into embeddings
# ------------------------------------------------------------------
def load_model():
    if args.model == "chronos":
        from chronos import BaseChronosPipeline
        return BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu")
    import timesfm
    wrapper = timesfm.TimesFM_2p5_200M_torch.from_pretrained(MODEL_ID, torch_compile=False)
    return wrapper.model.eval()


def move(model, device):
    if args.model == "chronos":
        model.model.to(device)
    else:
        model.to(device)
        model.device = torch.device(device)
    return model


@torch.no_grad()
def embed_batch_chronos(pipeline, x):
    """x: (b, 800) -> (b, d). Mean over the context patches (the last 2 tokens are [REG] + future)."""
    embeddings, _ = pipeline.embed(x[:, None, :], batch_size=len(x))
    return np.stack([e[0, :-2].float().mean(0).numpy() for e in embeddings])


@torch.no_grad()
def embed_batch_timesfm(module, x):
    """x: (b, 800) -> (b, 1280). Same steps as TimesFM's own forecasting code ("prefill"):
    patches of 32 values, normalised with the running mean/std, then the 20 Transformer
    layers; we keep the output vectors of the patches and average them."""
    from timesfm.torch.util import revin, update_running_stats
    device = next(module.parameters()).device
    inputs = torch.tensor(x, dtype=torch.float32, device=device)
    b, p = inputs.shape[0], module.p
    patches = inputs.reshape(b, -1, p)                         # (b, 25, 32)
    masks = torch.zeros_like(patches, dtype=torch.bool)        # False = real value
    n = mu = sigma = torch.zeros(b, device=device)
    mus, sigmas = [], []
    for i in range(patches.shape[1]):
        (n, mu, sigma), _ = update_running_stats(n, mu, sigma, patches[:, i], masks[:, i])
        mus.append(mu)
        sigmas.append(sigma)
    normed = revin(patches, torch.stack(mus, 1), torch.stack(sigmas, 1), reverse=False)
    (_, output_embeddings, _, _), _ = module(normed, masks)    # (b, 25, 1280)
    return output_embeddings.float().mean(1).cpu().numpy()


def embed(model, X, device):
    model = move(model, device)
    step = embed_batch_chronos if args.model == "chronos" else embed_batch_timesfm
    out = []
    for start in range(0, len(X), EMBED_BATCH):
        out.append(step(model, X[start:start + EMBED_BATCH]))
        if (start // EMBED_BATCH) % 40 == 0 and len(X) > 64:
            print(f"    embedded {min(start + EMBED_BATCH, len(X)):6d} / {len(X)} runs", flush=True)
    return np.concatenate(out)


def choose_device(model, X):
    """Use the Mac GPU only if it gives the same embeddings as the CPU."""
    if not torch.backends.mps.is_available():
        return "cpu"
    cpu = embed(model, X[:8], "cpu")
    try:
        mps = embed(model, X[:8], "mps")
    except Exception as error:                                  # operation not supported on MPS
        print(f"  Mac GPU not usable ({type(error).__name__}) -> CPU", flush=True)
        return "cpu"
    diff = float(np.abs(cpu - mps).max() / (np.abs(cpu).max() + 1e-12))
    print(f"  device check: max relative difference CPU vs Mac GPU = {diff:.2e}", flush=True)
    return "mps" if diff < 1e-3 else "cpu"


def get_embeddings(subset):
    df, columns = load_subset(subset, "raw")
    cache = ROOT / "datasets" / f"{args.model}_embeddings_{subset}.npz"
    if cache.exists() and not args.quick:
        data = np.load(cache)
        if np.array_equal(data["index"], df.index.to_numpy()):
            print(f"Using cached {args.model} embeddings: {cache}")
            return dict(zip(data["index"], data["embeddings"]))

    X = df[columns].to_numpy(dtype=np.float32)
    print(f"Loading {MODEL_ID} (downloaded once from Hugging Face) ...", flush=True)
    model = load_model()
    device = choose_device(model, X)
    print(f"  using device: {device}", flush=True)

    if args.quick:
        start = time.time()
        E = embed(model, X[:64], device)
        per_run = (time.time() - start) / 64
        print(f"\nQUICK: embedding size {E.shape[1]}, {per_run * 1000:.0f} ms per run -> all {len(X)} runs of "
              f"{subset} take about {per_run * len(X) / 60:.1f} min (once, then cached). The SVM afterwards: "
              f"S_1st seconds, S_all about 10 min.")
        sys.exit(0)

    start = time.time()
    E = embed(model, X, device)
    print(f"  embeddings {E.shape} in {(time.time() - start) / 60:.1f} min -> saved to {cache}")
    np.savez(cache, index=df.index.to_numpy(), embeddings=E)
    return dict(zip(df.index.to_numpy(), E))


# ------------------------------------------------------------------
# 2) Embeddings -> SVM, 5-fold CV with the shared loop (common.py)
# ------------------------------------------------------------------
embeddings = get_embeddings(args.subset)


def fit_predict(fit_df, eval_X, round_name):
    E_fit = np.stack([embeddings[i] for i in fit_df.index])
    E_eval = np.stack([embeddings[i] for i in eval_X.index])
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED))
    search = GridSearchCV(svm, {"svc__C": SVM_C_GRID}, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    search.fit(E_fit, fit_df[LABEL].to_numpy())             # only the training folds
    print(f"    SVM: best C = {search.best_params_['svc__C']}", flush=True)
    return search.best_estimator_.predict(E_eval)


settings = {"pretrained_model": MODEL_ID, "weights": "frozen (not changed)", "input": "800 raw torque values",
            "normalisation": "built into the model (per curve)", "embedding": "mean over the patch vectors",
            "classifier": "StandardScaler + SVC(rbf)", "C_grid": SVM_C_GRID,
            "C_selection": "3-fold grid search inside the training folds", "random_state": SEED}
model_name = {"chronos": "Chronos3_svm", "timesfm": "TimesFM_svm"}[args.model]
run_evaluation(model_name, args.subset, args.eval, fit_predict, settings, features="raw")
