"""Compare CURE feature sets and scaling methods without using labels for selection."""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "research" / "out"
sys.path.insert(0, str(ROOT))
from cure import CUREClusterer  # noqa: E402

FEATURE_COLUMNS = ["ZS TB/U", "ZS BB/U", "ZS BB/TB", "Usia_Bulan"]


def _purity(y_true: np.ndarray, y_cluster: np.ndarray) -> float:
    table = pd.crosstab(y_cluster, y_true)
    return float(table.max(axis=1).sum() / len(y_true))


def _mean_pairwise_ari(predictions: list[np.ndarray]) -> float | None:
    if len(predictions) < 2:
        return None
    scores = [
        adjusted_rand_score(predictions[i], predictions[j])
        for i, j in itertools.combinations(range(len(predictions)), 2)
    ]
    return float(np.mean(scores))


def run_benchmark(
    sample_size: int,
    seeds: list[int],
    n_clusters: int,
    n_representatives: int,
    shrink_factor: float
) -> pd.DataFrame:
    data_path = OUT / "data_bersih.xlsx"
    if not data_path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {data_path}")

    rows = []
    for sheet in ("2024", "2025"):
        df = pd.read_excel(data_path, sheet_name=sheet)
        numeric = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(numeric.to_numpy()).all(axis=1)
        numeric = numeric.loc[valid].reset_index(drop=True)
        labels_series = df.loc[valid, "Label_Acuan"].reset_index(drop=True)
        labelled = labels_series.notna().to_numpy()
        labels_true = labels_series.loc[labelled].astype(str).to_numpy()
        if len(numeric) <= n_clusters:
            raise ValueError(f"{sheet} has too few complete rows to form {n_clusters} clusters.")

        X_full = {
            "anthropometry_only": numeric[["ZS TB/U", "ZS BB/U", "ZS BB/TB"]].to_numpy(dtype=float),
            "anthropometry_plus_age": np.column_stack(
                (numeric[["ZS TB/U", "ZS BB/U", "ZS BB/TB"]].to_numpy(dtype=float),
                 numeric["Usia_Bulan"].to_numpy(dtype=float) / 60.0)
            ),
        }
        n_sample = min(sample_size, len(numeric))
        rng_by_seed = {
            seed: np.sort(np.random.default_rng(seed).choice(len(numeric), n_sample, replace=False))
            for seed in seeds
        }

        for feature_set, scaling_method, seed in itertools.product(
            X_full, ("standard", "robust"), seeds
        ):
            X = X_full[feature_set]
            sample_idx = rng_by_seed[seed]
            model = CUREClusterer(
                n_clusters=n_clusters,
                n_representatives=n_representatives,
                shrink_factor=shrink_factor,
                scaling_method=scaling_method
            )
            start = time.perf_counter()
            model.fit(X[sample_idx].tolist())
            predicted = np.asarray(model.predict(X.tolist()), dtype=int)
            elapsed = time.perf_counter() - start

            sample_labels = np.asarray(model.labels_, dtype=int)
            sample_scaled = np.asarray(model.X_scaled_, dtype=float)
            sample_cluster_count = len(np.unique(sample_labels))
            if 1 < sample_cluster_count < len(sample_labels):
                silhouette = float(silhouette_score(sample_scaled, sample_labels))
                davies_bouldin = float(davies_bouldin_score(sample_scaled, sample_labels))
                calinski_harabasz = float(calinski_harabasz_score(sample_scaled, sample_labels))
            else:
                silhouette = davies_bouldin = calinski_harabasz = float("nan")

            cluster_sizes = np.bincount(predicted, minlength=n_clusters)
            rows.append({
                "sheet": sheet,
                "feature_set": feature_set,
                "scaling_method": scaling_method,
                "seed": seed,
                "complete_rows": len(numeric),
                "external_label_rows": int(labelled.sum()),
                "sample_size": n_sample,
                "silhouette_sample": silhouette,
                "davies_bouldin_sample": davies_bouldin,
                "calinski_harabasz_sample": calinski_harabasz,
                "min_cluster_pct": 100.0 * cluster_sizes.min() / len(predicted),
                "max_cluster_pct": 100.0 * cluster_sizes.max() / len(predicted),
                "external_purity_descriptive_only": (
                    _purity(labels_true, predicted[labelled]) if labelled.any() else float("nan")
                ),
                "external_ari_descriptive_only": (
                    float(adjusted_rand_score(labels_true, predicted[labelled]))
                    if labelled.any() else float("nan")
                ),
                "seconds": round(elapsed, 2),
                "_predicted": predicted,
            })
            print(
                f"{sheet} {feature_set} {scaling_method} seed={seed} "
                f"silhouette={silhouette:.4f} "
                f"min_cluster={cluster_sizes.min() / len(predicted):.2%} "
                f"time={elapsed:.1f}s",
                flush=True
            )

    for (sheet, feature_set, scaling_method), group in _group_predictions(rows).items():
        stability = _mean_pairwise_ari([item["_predicted"] for item in group])
        for item in group:
            item["stability_ari_mean_across_seeds"] = stability
            del item["_predicted"]

    return pd.DataFrame(rows)


def _group_predictions(rows: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        key = (row["sheet"], row["feature_set"], row["scaling_method"])
        grouped.setdefault(key, []).append(row)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--representatives", type=int, default=5)
    parser.add_argument("--shrink-factor", type=float, default=0.5)
    args = parser.parse_args()
    if args.sample_size <= args.clusters or len(args.seeds) < 1:
        parser.error("--sample-size must exceed --clusters, and at least one seed is required")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")

    OUT.mkdir(parents=True, exist_ok=True)
    result = run_benchmark(
        args.sample_size,
        args.seeds,
        args.clusters,
        args.representatives,
        args.shrink_factor
    )
    output_path = OUT / "cure_preprocessing.csv"
    result.to_csv(output_path, index=False)
    print(
        f"Saved {len(result)} runs to {output_path}. "
        "Use internal scores, cluster balance, and seed stability for comparison; "
        "reference-label metrics are descriptive only.",
        flush=True
    )


if __name__ == "__main__":
    main()
