"""Score the three manuscript PXD046627 runs on original cell fractions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/physical/pxd046627"
TRUTH = ROOT / "data/pxd046627/target_fractions.csv"
SEEDS = (2021, 2022, 2023)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=RESULT)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    output = args.out_dir or args.result_dir

    truth = pd.read_csv(TRUTH, index_col=0)
    varying_types = truth.columns[truth.nunique() > 1]
    per_seed = []
    per_sample = []
    for seed in SEEDS:
        run = args.result_dir / f"seed_{seed}"
        config = json.loads((run / "config.json").read_text())
        if config["seed"] != seed or config["normalize"] != "z_score":
            raise ValueError(f"Expected the manuscript z-score run for seed {seed}: {run}")
        predicted = pd.read_csv(run / "target_celltype_proportions.csv", index_col=0)
        if not predicted.index.is_unique or not predicted.columns.is_unique:
            raise ValueError(f"Duplicate prediction labels in {run}")
        if set(predicted.index) != set(truth.index) or set(predicted.columns) != set(truth.columns):
            raise ValueError(f"Prediction labels do not match truth in {run}")
        predicted = predicted.reindex_like(truth)
        if not np.isfinite(predicted.to_numpy()).all() or not np.allclose(predicted.sum(axis=1), 1):
            raise ValueError(f"Invalid predicted proportions in {run}")
        error = predicted - truth
        row = {"seed": seed, "MAE": float(np.abs(error.to_numpy()).mean()),
               "RMSE": float(np.sqrt(np.square(error.to_numpy()).mean()))}
        row.update({f"bias_{cell_type}": error[cell_type].mean() for cell_type in truth.columns})
        for cell_type in varying_types:
            estimate = predicted[cell_type]
            row[f"pearson_{cell_type}"] = (
                estimate.corr(truth[cell_type]) if estimate.nunique() > 1 else np.nan
            )
        if len(varying_types):
            observed = truth.to_numpy().ravel()
            estimate = predicted.to_numpy().ravel()
            covariance = np.mean((observed - observed.mean()) * (estimate - estimate.mean()))
            spread = np.sqrt(observed.var() * estimate.var())
            row["pearson_pooled"] = covariance / spread if spread > 0 else np.nan
            row["ccc_pooled"] = 2 * covariance / (
                observed.var() + estimate.var() + (observed.mean() - estimate.mean()) ** 2
            )
        per_seed.append(row)
        for sample, values in predicted.iterrows():
            per_sample.extend({
                "seed": seed, "sample": sample, "cell_type": cell_type,
                "truth": truth.at[sample, cell_type], "prediction": value,
                "signed_error": error.at[sample, cell_type],
            } for cell_type, value in values.items())

    scores = pd.DataFrame(per_seed).set_index("seed").sort_index()
    summary = scores.agg(["mean", "std"]).T
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "fraction_metrics_by_seed.csv")
    summary.to_csv(output / "fraction_metrics_summary.csv", index_label="metric")
    pd.DataFrame(per_sample).to_csv(output / "fraction_predictions.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
