"""Archived five-learner TCGA/CPTAC benchmark.

Internal evaluation: five-fold cross-validation, ten repeats (50 folds).
External evaluation: CPTAC, without refitting. Models: LASSO, elastic net,
CoxPH, RSF and GBM. CoxnetSurvivalAnalysis does not support a pure L2 penalty.

Inputs relative to the project directory:
  results/patient cohort/tcga_lncrna_filtered.tsv
  boot.csv
  results/23-lncRNA signature constructed/FINAL_23_LNCRNA_SIGNATURE.csv
  results/CPTAC independent validation/cptac_rna_log2.tsv
  results/CPTAC independent validation/CPTAC_final_validation_dataframe.csv

Command line:
  python benchmark_final.py "C:\\Users\\bhatt\\Downloads\\objective1"

Notebook:
  from benchmark_final import run
  run(r"C:\\Users\\bhatt\\Downloads\\objective1")

This is the archived implementation, not the corrected unique-patient benchmark.
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10



# PATHS

def build_paths(root: Path):
    return {
        "tcga_expr": root / "results" / "patient cohort" / "tcga_lncrna_filtered.tsv",
        "tcga_surv": root / "boot.csv",
        "locked_genes": root / "results" / "23-lncRNA signature constructed" / "FINAL_23_LNCRNA_SIGNATURE.csv",
        "cptac_expr": root / "results" / "CPTAC independent validation" / "cptac_rna_log2.tsv",
        "cptac_surv": root / "results" / "CPTAC independent validation" / "CPTAC_final_validation_dataframe.csv",
        "output": root / "BENCHMARK_FINAL_RESULTS",
    }



# DATA LOADING (one function each, no duplication)

def load_locked_genes(path):
    sig = pd.read_csv(path)
    gene_col = next((c for c in sig.columns if "ensg" in c.lower() or "gene" in c.lower()), sig.columns[0])
    genes = sig[gene_col].astype(str).str.replace(r"\..*$", "", regex=True).tolist()
    print(f"Locked genes = {len(genes)}")
    return genes


def load_tcga(expr_path, surv_path, gene_list):
    expr = pd.read_csv(expr_path, sep="\t", low_memory=False)
    expr.rename(columns={expr.columns[0]: "patient"}, inplace=True)
    expr["patient"] = expr["patient"].astype(str).str[:12]
    expr = expr.drop_duplicates("patient")

    shared = [g for g in gene_list if g in expr.columns]
    missing = sorted(set(gene_list) - set(shared))
    print(f"TCGA matched genes: {len(shared)}/{len(gene_list)}")
    if missing:
        print(f"  missing: {missing}")
    expr = expr[["patient"] + shared]

    surv = pd.read_csv(surv_path)
    if "OS_x" in surv.columns:
        surv["OS"] = surv["OS_x"]
    if "OS.time_x" in surv.columns:
        surv["OS.time"] = surv["OS.time_x"]
    surv = surv[["patient", "OS", "OS.time"]]

    data = expr.merge(surv, on="patient", how="inner").dropna()
    X = data[shared].reset_index(drop=True)
    y = Surv.from_arrays(event=data["OS"].astype(bool), time=data["OS.time"])
    print(f"TCGA: n={len(data)}, events={int(data['OS'].sum())}")
    return X, y, shared, data


def load_cptac(expr_path, surv_path, gene_list):
    expr = pd.read_csv(expr_path, sep="\t", low_memory=False)
    gene_col = expr.columns[0]
    expr[gene_col] = expr[gene_col].astype(str).str.replace(r"\..*$", "", regex=True)
    expr = expr.set_index(gene_col)

    shared = [g for g in gene_list if g in expr.index]
    missing = sorted(set(gene_list) - set(shared))
    print(f"CPTAC matched genes: {len(shared)}/{len(gene_list)}")
    if missing:
        print(f"  missing: {missing}")

    expr = expr.loc[shared].T
    expr["patient"] = expr.index.astype(str)
    expr = expr.reset_index(drop=True)

    outcome = pd.read_csv(surv_path)
    patient_col = next((c for c in outcome.columns if c.lower() in ("patient", "sample", "case")), outcome.columns[0])
    event_col = next((c for c in outcome.columns if "event" in c.lower() or c == "OS"), None)
    time_col = next((c for c in outcome.columns if "day" in c.lower() or "time" in c.lower()), None)
    outcome = outcome.rename(columns={patient_col: "patient", event_col: "OS", time_col: "OS.time"})
    outcome = outcome[["patient", "OS", "OS.time"]]

    data = expr.merge(outcome, on="patient", how="inner").dropna()
    X = data[shared].reset_index(drop=True)
    y = Surv.from_arrays(event=data["OS"].astype(bool), time=data["OS.time"])
    print(f"CPTAC: n={len(data)}, events={int(data['OS'].sum())}")
    return X, y, shared, data



# MODEL FIT/PREDICT WRAPPERS (uniform interface: fit(X,y) -> predict(X))

def make_models():
    return {
        "LASSO": ("coxnet", CoxnetSurvivalAnalysis(l1_ratio=1.0, alpha_min_ratio=0.01, max_iter=100000)),
        "ElasticNet": ("coxnet", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=100000)),
        "CoxPH": ("plain", CoxPHSurvivalAnalysis()),
        "RSF": ("plain", RandomSurvivalForest(n_estimators=500, min_samples_leaf=5,
                                               random_state=RANDOM_STATE, n_jobs=-1)),
        "GBM": ("plain", GradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.05,
                                                           random_state=RANDOM_STATE)),
    }


def fit_predict(kind, model, X_train, y_train, X_test):
    """
    Coxnet needs standardized features and uses the LAST point on its alpha
    path (weakest penalty still on the path it computed) for prediction --
    NOT coef_[:, 0] (that's the strongest penalty, often all-zero coefficients).
    Tree/ensemble/plain CoxPH don't need scaling.
    """
    if kind == "coxnet":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        n_selected = int((model.coef_[:, -1] != 0).sum())
        return pred, n_selected
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return pred, X_train.shape[1]



# Part A: TCGA internal benchmark (original 50-fold RepeatedKFold design)

def run_internal_benchmark(X, y, data, output_dir):
    print("\n" + "=" * 80)
    print("TCGA INTERNAL BENCHMARK (RepeatedKFold, 5x10=50 folds)")
    print("=" * 80)

    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    folds = list(cv.split(X))
    print(f"Total folds: {len(folds)}")

    models = make_models()
    fold_table = {}
    summary_rows = []

    for name, (kind, model) in models.items():
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        scores = []
        for i, (train_idx, test_idx) in enumerate(folds, 1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # fresh model instance per fold (avoid state leakage across folds)
            kind_, fresh_model = make_models()[name]
            try:
                pred, n_sel = fit_predict(kind_, fresh_model, X_train, y_train, X_test)
                c = concordance_index(
                    data.iloc[test_idx]["OS.time"], -pred, data.iloc[test_idx]["OS"]
                )
                scores.append(c)
                print(f"Fold {i:02d} C-index={c:.4f} Selected={n_sel}")
            except Exception as e:
                print(f"Fold {i:02d} FAILED ({type(e).__name__}: {e}) -- skipped, not counted in mean")

        if not scores:
            print(f"WARNING: {name} failed on every fold -- excluded from summary.")
            continue

        scores = np.asarray(scores)
        fold_table[name] = scores
        summary_rows.append({
            "Algorithm": name,
            "Mean_Cindex": scores.mean(),
            "SD": scores.std(ddof=1),
            "Median": np.median(scores),
            "Minimum": scores.min(),
            "Maximum": scores.max(),
            "SE": scores.std(ddof=1) / np.sqrt(len(scores)),
        })
        print(f"\nMean={scores.mean():.4f}  SD={scores.std(ddof=1):.4f}  Median={np.median(scores):.4f}")

    summary = pd.DataFrame(summary_rows).sort_values("Mean_Cindex", ascending=False)
    summary["Lower95CI"] = summary["Mean_Cindex"] - 1.96 * summary["SE"]
    summary["Upper95CI"] = summary["Mean_Cindex"] + 1.96 * summary["SE"]

    print("\n" + "=" * 80)
    print("TCGA INTERNAL BENCHMARK -- PUBLICATION TABLE")
    print("=" * 80)
    print(summary.to_string(index=False))

    fold_long_rows = []
    for name, scores in fold_table.items():
        for fold_i, s in enumerate(scores, 1):
            fold_long_rows.append({"Algorithm": name, "Fold": fold_i, "Cindex": s})
    pd.DataFrame(fold_long_rows).to_csv(output_dir / "TCGA_fold_level_cindex.csv", index=False)
    summary.to_csv(output_dir / "TCGA_internal_benchmark.csv", index=False)
    print(f"\nSaved: {output_dir / 'TCGA_internal_benchmark.csv'}")

    return summary



# PART B: EXTERNAL CPTAC BENCHMARK (fit once on ALL TCGA, score on ALL CPTAC)

def run_external_benchmark(X_train, y_train, data_train, X_test, y_test, data_test, output_dir):
    print("\n" + "=" * 80)
    print("EXTERNAL BENCHMARK: fit on full TCGA, score on full CPTAC")
    print("=" * 80)

    models = make_models()
    rows = []

    for name, (kind, model) in models.items():
        pred, n_sel = fit_predict(kind, model, X_train, y_train, X_test)
        c = concordance_index(data_test["OS.time"], -pred, data_test["OS"])
        rows.append({"Algorithm": name, "CPTAC_Cindex": c, "N_Selected": n_sel})
        print(f"{name}: CPTAC C-index = {c:.4f}")

    result = pd.DataFrame(rows).sort_values("CPTAC_Cindex", ascending=False)
    result.to_csv(output_dir / "CPTAC_external_benchmark.csv", index=False)
    print(f"\nSaved: {output_dir / 'CPTAC_external_benchmark.csv'}")
    return result



# MAIN

def run(root_path):
    root = Path(root_path)
    paths = build_paths(root)
    paths["output"].mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)
    genes = load_locked_genes(paths["locked_genes"])
    X_tcga, y_tcga, tcga_genes, data_tcga = load_tcga(paths["tcga_expr"], paths["tcga_surv"], genes)
    X_cptac, y_cptac, cptac_genes, data_cptac = load_cptac(paths["cptac_expr"], paths["cptac_surv"], genes)

    common_genes = sorted(set(tcga_genes) & set(cptac_genes))
    print(f"\nCommon genes across both cohorts: {len(common_genes)}/{len(genes)}")
    X_tcga = X_tcga[common_genes]
    X_cptac = X_cptac[common_genes]

    internal_summary = run_internal_benchmark(X_tcga, y_tcga, data_tcga, paths["output"])
    external_summary = run_external_benchmark(
        X_tcga, y_tcga, data_tcga, X_cptac, y_cptac, data_cptac, paths["output"]
    )

    print("\n" + "=" * 80)
    print("COMBINED TABLE (for the manuscript)")
    print("=" * 80)
    combined = internal_summary[["Algorithm", "Mean_Cindex"]].rename(columns={"Mean_Cindex": "TCGA_CV_Cindex"})
    combined = combined.merge(external_summary[["Algorithm", "CPTAC_Cindex"]], on="Algorithm")
    combined["Generalization_Gap"] = combined["TCGA_CV_Cindex"] - combined["CPTAC_Cindex"]
    combined = combined.sort_values("TCGA_CV_Cindex", ascending=False)
    print(combined.to_string(index=False))
    combined.to_csv(paths["output"] / "COMBINED_TCGA_CPTAC_table.csv", index=False)
    print(f"\nSaved: {paths['output'] / 'COMBINED_TCGA_CPTAC_table.csv'}")

    return combined


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    root = args[0] if args else "."
    run(root)
