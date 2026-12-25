"""Fit the original-resolution PLSR models (Fig. 4a and Fig. S2).

Run after 03. Script 05 reuses the same locations and splits, with new spectra
and reference values on the native EMIT grid. Script 08 uses the same fitting
procedure on a separate set of mixed pixels. R2 is squared Pearson correlation.
"""
from importlib import import_module

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

data = import_module("03_extract_training_samples")
SEEDS = range(5)
N_MODELS = 20
MAX_COMPONENTS = 30


def split_indices(n, seed):
    cal, val = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
    return np.sort(cal), np.sort(val)


def compressed(z, indices):
    """Reuse the original 60 m fitting routine for large calibration sets.

    QR reduction preserves the joint covariance of the predictors and responses
    up to a common factor. The two signs give zero means for scaled PLSR.
    All centering and decomposition are confined to the selected training rows.
    """
    a = z[indices]
    mu = a.mean(axis=0)
    a -= mu
    if len(a) <= 2 * a.shape[1]:
        return a, mu
    r = linalg.qr(a, mode="r", overwrite_a=True, check_finite=False)[0][:a.shape[1]]
    return np.vstack((r, -r)), mu


def coefficient_path(z, p, trait, k):
    """Slopes in reflectance units for components 1 through k of a single-trait fit."""
    reg = PLSRegression(n_components=int(k), scale=True).fit(z[:, :p], z[:, p + trait])
    w, loadings = reg.x_weights_, reg.x_loadings_
    wp = loadings.T @ w
    rotation = linalg.solve_triangular(wp.T, w.T, lower=True, check_finite=False).T
    # Scale ratios cancel the common factor from the QR reduction.
    return np.cumsum(rotation * reg.y_loadings_.ravel(), axis=1) * (reg._y_std / reg._x_std)[:, None]


def fit_split(x, y, cal, seed):
    """Choose components by five-fold PRESS, then average 20 linear models."""
    p, nt = x.shape[1], y.shape[1]
    kmax = min(MAX_COMPONENTS, p)
    z = np.ascontiguousarray(np.column_stack((x, y)), dtype=np.float64)
    press = np.zeros((nt, kmax))
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in folds.split(cal):
        a, mu = compressed(z, cal[train])
        xx = x[cal[test]] - mu[:p]
        yy = y[cal[test]] - mu[p:]
        for k in range(nt):
            slopes = coefficient_path(a, p, k, kmax)
            press[k] += np.sum((xx @ slopes - yy[:, k, None]) ** 2, axis=0)
    components = press.argmin(axis=1) + 1
    beta = np.zeros((p + 1, nt))
    for i in range(N_MODELS):
        draw, _ = train_test_split(cal, test_size=0.30, random_state=i)
        a, mu = compressed(z, draw)
        for k, n in enumerate(components):
            b = coefficient_path(a, p, k, n)[:, -1]
            beta[:p, k] += b
            beta[p, k] += mu[p + k] - mu[:p] @ b
    return beta / N_MODELS, components, press


def metrics(ref, pred):
    rmse = np.sqrt(np.mean((pred - ref) ** 2))
    r = np.corrcoef(ref, pred)[0, 1]
    return dict(r=r, R2=r ** 2, RMSE=rmse, NRMSE_pct=100 * rmse / np.ptp(ref))


def fit_product(name, x, y, ids, out, resolution):
    if not (len(x) == len(y) == len(ids) and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"Check paired observations for {name}")
    rows = []
    weights = []
    print(f"Fitting {name} at {resolution} m", flush=True)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            cal, val = split_indices(len(ids), seed)
            beta, comp, press = fit_split(x, y, cal, seed)
            pred = x[val] @ beta[:-1] + beta[-1]
            weights.append(beta)
            np.savez(out / f"{name}_split{seed}.npz", train=ids[cal], val=ids[val],
                     ref=y[val], pred=pred, components=comp, press=press, beta=beta)
            for k, trait in enumerate(data.LABELS):
                rows.append(dict(source=name, trait=trait, resolution_m=resolution, split=seed,
                                 n_cal=len(cal), n_val=len(val), components=comp[k],
                                 **metrics(y[val, k], pred[:, k])))
    # One mean slope and intercept per trait reproduces the 5 x 20 map average.
    beta = np.mean(weights, axis=0)
    np.savez(out / f"{name}_weights.npz", slope=beta[:-1], intercept=beta[-1],
             traits=data.LABELS, resolution_m=resolution, source=name)
    return rows


def summarize(rows, out):
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "metrics_per_split.csv", index=False)
    mean = scores.groupby(["source", "trait", "resolution_m"], sort=False)[
        ["R2", "RMSE", "NRMSE_pct"]].mean().reset_index()
    # Only compare products at the same resolution. Take ratios of split means.
    for baseline in ("Planet", "EMIT"):
        reference = mean[mean.source == baseline].set_index(["trait", "resolution_m"]).RMSE
        paired = reference.reindex(pd.MultiIndex.from_frame(mean[["trait", "resolution_m"]]))
        label = "PlanetScope" if baseline == "Planet" else baseline
        mean[f"reduction_vs_{label}_pct"] = 100 * (1 - mean.RMSE / paired.to_numpy())
    mean.to_csv(out / "metrics_mean.csv", index=False)
    fused = mean[mean.source.isin(data.SOURCES[2:])]
    print("Median reduction vs PlanetScope (%)", fused.reduction_vs_PlanetScope_pct.median())


def main():
    out = data.OUT / "original"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with np.load(data.OUT / "samples.npz") as d:
        ids = d["ids"]
        for name in data.SOURCES:
            emit = name == "EMIT"
            rows.extend(fit_product(name, d[name], d["y60" if emit else "y5"],
                                    ids, out, 60 if emit else 5))
    summarize(rows, out)


if __name__ == "__main__":
    main()
