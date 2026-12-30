"""
Make the data splits used by every model. Run this once, before any model script.

For each subset (S_1st and S_all):
  1. TRAIN / TEST split: 80 / 20, stratified by class, seed 42
     -> splits/split_<subset>.csv   (columns: row_index, set)
     The test part is locked away and only used once at the very end.
  2. 5 stratified folds of the TRAIN part, seed 42 (= 5-fold cross-validation)
     -> splits/cv5_<subset>.csv     (columns: row_index, fold)
     Each fold is used once as the DEV set; we report and tune on these.

If a split file already exists (made earlier by autogluon_tabular.py), the script
checks that the new split is exactly the same, so old and new results stay comparable.

Run:
    .venv-ml/bin/python src/make_splits.py
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import LABEL, N_FOLDS, SEED, SPLIT_DIR, load_subset

SPLIT_DIR.mkdir(exist_ok=True)

for subset in ["S_1st", "S_all"]:
    df, _ = load_subset(subset)            # split is made on the raw table
    print(f"\n========== {subset}: {len(df)} runs ==========")

    # ------------------------------------------------------------------
    # STEP 1: train / test split (same code and seed as before)
    # ------------------------------------------------------------------
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.20, stratify=df[LABEL], random_state=SEED
    )
    split = pd.DataFrame({
        "row_index": list(train_idx) + list(test_idx),
        "set": ["train"] * len(train_idx) + ["test"] * len(test_idx),
    }).sort_values("row_index").reset_index(drop=True)

    split_file = SPLIT_DIR / f"split_{subset}.csv"
    if split_file.exists():
        old = pd.read_csv(split_file)
        if not old.equals(split):
            raise ValueError(f"{split_file} exists but differs from the new split! Stop.")
        print(f"{split_file}: already exists and is identical (OK)")
    else:
        split.to_csv(split_file, index=False)
        print(f"{split_file}: saved")
    print(f"train {len(train_idx)} | test {len(test_idx)}")

    # ------------------------------------------------------------------
    # STEP 2: 5 stratified folds inside the TRAIN part only
    # ------------------------------------------------------------------
    train_df = df.loc[train_idx]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_of_row = pd.Series(-1, index=train_df.index)
    # skf.split gives, for each fold, the positions of its dev rows
    for k, (_, dev_positions) in enumerate(skf.split(train_df, train_df[LABEL])):
        fold_of_row.iloc[dev_positions] = k

    folds = pd.DataFrame({"row_index": fold_of_row.index, "fold": fold_of_row.values})
    folds = folds.sort_values("row_index").reset_index(drop=True)
    folds.to_csv(SPLIT_DIR / f"cv{N_FOLDS}_{subset}.csv", index=False)

    # Checks: every train row is in exactly one fold, no test row is in any fold
    assert (folds["fold"] >= 0).all()
    assert set(folds["row_index"]).isdisjoint(set(test_idx))
    print(f"{SPLIT_DIR}/cv{N_FOLDS}_{subset}.csv: saved")
    print("Runs per class in each dev fold:")
    print(pd.crosstab(train_df[LABEL], fold_of_row.rename("fold")).to_string())
