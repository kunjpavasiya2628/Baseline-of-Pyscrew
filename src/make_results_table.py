"""
Collect every 5-fold CV result into ONE table (all models x raw/phase x S_1st/S_all).

Reads  results/<model>/<raw|phase>/<subset>/cv/summary.json  (written by common.run_evaluation)
Writes results/final_cv_table.csv            (one row per model, all numbers)
       results/final_cv_table.md             (the same table as Markdown, macro F1 mean ± std)
Also reads results/<model>/<features>/<subset>/test/summary.json (the ONE final run on the locked
test set, only for the chosen models) -> results/final_test_table.md, printed after the CV table.

Run (from the project folder):
    .venv-ml/bin/python src/make_results_table.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# model folder -> (name in the table, model family), in the order of the project steps
MODELS = {
    "autogluon_tabular": ("AutoGluon Tabular", "AutoML (tabular)"),
    "minirocket": ("MiniRocket", "Time-series classifier"),
    "rf": ("Random Forest", "Classical ML"),
    "xgboost": ("XGBoost", "Classical ML"),
    "mlp": ("MLP", "Classical ML"),
    "svm": ("SVM", "Classical ML"),
    "lstm": ("Improved LSTM", "Recurrent network"),
    "lstm_fcn": ("LSTM-FCN", "Recurrent network"),
    "informer": ("Informer", "Transformer"),
    "autoformer": ("Autoformer", "Transformer"),
    "moment_head": ("MOMENT + own head", "Foundation model"),
    "moment_svm": ("MOMENT + SVM", "Foundation model"),
    "chronos3_svm": ("Chronos-3 + SVM", "Foundation model"),
    "timesfm_svm": ("TimesFM 2.5 + SVM", "Foundation model"),
    "tabpfn": ("TabPFN-3.5", "Foundation model"),
}
COLUMNS = [(f, s) for f in ("raw", "phase") for s in ("S_1st", "S_all")]
REFERENCE_1 = {("raw", "S_1st"): 51.43, ("raw", "S_all"): 38.81}   # West et al. 2024, MLP

rows = []
for folder, (name, family) in MODELS.items():
    row = {"model": name, "family": family}
    for features, subset in COLUMNS:
        file = RESULTS / folder / features / subset / "cv" / "summary.json"
        if not file.exists():
            continue
        metrics = json.loads(file.read_text())["metrics"]
        for metric in ("f1_macro", "recall_macro", "accuracy"):
            row[f"{features}_{subset}_{metric}_mean"] = round(100 * metrics[metric]["mean"], 2)
            row[f"{features}_{subset}_{metric}_std"] = round(100 * metrics[metric]["std"], 2)
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "final_cv_table.csv", index=False)


def cell(row, features, subset):
    mean = row.get(f"{features}_{subset}_f1_macro_mean")
    if pd.isna(mean):
        return "–"
    best = max(table[f"{features}_{subset}_f1_macro_mean"].dropna()) == mean
    text = f"{mean:.2f} ± {row[f'{features}_{subset}_f1_macro_std']:.2f}"
    return f"**{text}**" if best else text


lines = ["| Model | Family | Raw S_1st | Raw S_all | Phase S_1st | Phase S_all |",
         "|---|---|---|---|---|---|"]
for _, row in table.iterrows():
    cells = [cell(row, f, s) for f, s in [("raw", "S_1st"), ("raw", "S_all"), ("phase", "S_1st"), ("phase", "S_all")]]
    lines.append(f"| {row['model']} | {row['family']} | " + " | ".join(cells) + " |")
lines.append(f"| *Reference 1 (MLP, West et al. 2024)* | | *{REFERENCE_1[('raw', 'S_1st')]}* | "
             f"*{REFERENCE_1[('raw', 'S_all')]}* | – | – |")
markdown = "\n".join(lines)
(RESULTS / "final_cv_table.md").write_text(
    "Macro F1 in %, 5-fold CV on the 80 % training part (mean ± std over the 5 dev folds), seed 42.\n"
    "Bold = best in the column. – = not run. The locked test set is not used.\n\n" + markdown + "\n")
print("FINAL TABLE 1: 5-fold cross-validation (macro F1 %, mean ± std)\n")
print(markdown)

# ------------------------------------------------------------------
# Final test set: one run per chosen model (train on all 80 %, score on the locked 20 %)
# ------------------------------------------------------------------
test_lines = ["| Model | Features | Test S_1st (F1 / recall / acc) | Test S_all (F1 / recall / acc) | CV S_1st | CV S_all |",
              "|---|---|---|---|---|---|"]
for folder, (name, family) in MODELS.items():
    for features in ("raw", "phase"):
        cells, found = [], False
        for subset in ("S_1st", "S_all"):
            file = RESULTS / folder / features / subset / "test" / "summary.json"
            if file.exists():
                m = json.loads(file.read_text())["metrics"]
                cells.append(" / ".join(f"{100 * m[k]['mean']:.2f}" for k in ("f1_macro", "recall_macro", "accuracy")))
                found = True
            else:
                cells.append("–")
        if not found:
            continue
        row = table[table["model"] == name].iloc[0]
        cv = [cell(row, features, s).replace("**", "") for s in ("S_1st", "S_all")]
        test_lines.append(f"| {name} | {features} | {cells[0]} | {cells[1]} | {cv[0]} | {cv[1]} |")
test_markdown = "\n".join(test_lines)
(RESULTS / "final_test_table.md").write_text(
    "ONE final run per chosen model: trained on the full 80 % training part, scored once on the locked\n"
    "20 % test set (S_1st: 100 runs, S_all: 2,500 runs). Test columns: macro F1 / macro recall / accuracy in %.\n"
    "CV columns: macro F1 from Table 1 for comparison.\n\n" + test_markdown + "\n")
print("\n\nFINAL TABLE 2: locked test set (one run per chosen model)\n")
print(test_markdown)
print(f"\nSaved: results/final_cv_table.csv, final_cv_table.md, final_test_table.md")
