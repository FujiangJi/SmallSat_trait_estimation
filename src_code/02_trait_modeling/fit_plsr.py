#!/usr/bin/env python3
"""
PLSR trait retrieval from EMIT, PlanetScope, nine fused HR-HSI
products and optional external reflectance tables, on the clean sample table, with shared splits.

PLSR protocol
    sample        keep_main & veg60_ok points of 4_sample_table_clean/sample_table.csv
                  (identical points for every source and trait)
    bands         hyperspectral sources: 400-2400 nm at 10 nm, minus the 1320-1440 and
                  1770-2040 nm windows, leaving 160 bands.
                  PlanetScope: 8 bands
    split         80/20 on point_id, N_SPLITS seeds (0..N-1); the same split is used by every
                  source and trait to allow paired comparisons
    components    capped at MAX_COMP (30) and chosen by minimum 5-fold cross-validated PRESS
                  inside the calibration set
    repetitions   20 x 70/30 resampling of the calibration set, model with
                  the chosen k fitted on each 70% and applied to the fixed 20% validation set
    outputs       per source/trait/split: predictions (point_id, x, y, ref, 20 iterations,
                  mean, std), coefficients, VIP, CV-PRESS curve; components table; long and
                  summary metrics tables with strata (full, fusion footprint in/out, HLS
                  change tertiles, S2 change tertiles)
    variant       --stable-only : restrict training AND validation to points with HLS
                  mean|z| < STABLE_MAX (supplementary bound)

Metrics (validation set, per split; mean and SD over splits in the summary)
    R2 = squared Pearson r, RMSE, NRMSE_range = RMSE / (max - min of the reference over the full
    validation set of the split) [paper definition], NRMSE_sd = RMSE / SD(reference) [kept for
    reference], bias = mean(pred - ref), slope of pred on ref; for each stratum the same on the
    stratum's rows with the SAME denominators.

Usage
    python fit_plsr.py --n-splits 5 --workers 24
    python fit_plsr.py --n-splits 5 --stable-only
"""
import study_paths as study
import os
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.pop("PROJ_LIB", None)
import re
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split, KFold
from joblib import Parallel, delayed

# --------------------------------------------------------------------------- config
ROOT = str(study.RESULTS)
TABLE = f"{ROOT}/4_sample_table_clean/sample_table.csv"
OUT = f"{ROOT}/5_random_modeling_clean"

TRAITS = ["chl_area", "LWC_area", "LWC", "LMA", "lignin", "cellulose", "hemicellulose", "%C",
          "nitrogen", "phenolics_mg_g", "phosphorus", "potassium", "sulfur"]
FUSED = ["DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN", "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
SOURCES = ["EMIT", "EMIT_5m", "Planet"] + FUSED

WVL = np.arange(400, 2401, 10)
BAD_WINDOWS = [(1320, 1440), (1770, 2040)]
KEEP_WVL = np.array([w for w in WVL if not any(lo <= w <= hi for lo, hi in BAD_WINDOWS)])   # 160
PLANET_WVL = [443, 490, 531, 565, 610, 665, 705, 865]

MAX_COMP = 30
CV_FOLDS = 5
N_ITER = 20
TEST_SIZE = 0.2
STABLE_MAX = 0.5
# -----------------------------------------------------------------------------------


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def refl_columns(source, trait=None):
    if source == "Planet":
        return [f"Planet_{w}_nm" for w in PLANET_WVL]
    if source in ("EMIT", "EMIT_5m"):
        return [f"EMIT_{w}_nm" for w in KEEP_WVL]
    return [f"{source}_model_{w}_nm" for w in KEEP_WVL]


def ref_column(source, trait):
    return f"upscaled_{trait}" if source == "EMIT" else f"HR_{trait}"


# ----------------------------------------------------------------- nested PLS predictions
def nested_predictions(model, X, ks):
    """Predictions of the first k PLS components for every k in ks, from ONE fitted
    PLSRegression(n_components=max(ks)). NIPALS components are nested, so
    rotations_k = W[:, :k] (P[:, :k]' W[:, :k])^-1 and coef_k = rotations_k Q[:, :k]'."""
    Xc = (X - model._x_mean) / model._x_std
    W, P, Q = model.x_weights_, model.x_loadings_, model.y_loadings_
    out = {}
    for k in ks:
        rot = W[:, :k] @ np.linalg.pinv(P[:, :k].T @ W[:, :k])
        out[k] = (Xc @ rot @ Q[:, :k].T) * model._y_std + model._y_mean
    return out


def select_components(X, y, seed):
    """5-fold CV PRESS for k = 1..MAX_COMP using one max-k fit per fold."""
    kmax = min(MAX_COMP, X.shape[1], X.shape[0] - 1)
    ks = np.arange(1, kmax + 1)
    press = np.zeros(kmax)
    for tr, te in KFold(CV_FOLDS, shuffle=True, random_state=seed).split(X):
        m = PLSRegression(n_components=kmax, scale=True).fit(X[tr], y[tr])
        preds = nested_predictions(m, X[te], ks)
        for k in ks:
            press[k - 1] += np.sum((preds[k].ravel() - y[te]) ** 2)
    return int(ks[np.argmin(press)]), pd.DataFrame({"ncomp": ks, "cv_press": press})


def vip_scores(model):
    t, w, q = model.x_scores_, model.x_weights_, model.y_loadings_
    p, h = w.shape
    s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
    wn = w / np.linalg.norm(w, axis=0, keepdims=True)
    return np.sqrt(p * ((wn ** 2) @ s).ravel() / s.sum())


# ------------------------------------------------------------------------------ one job
def run_job(source, trait, split, X_cal, y_cal, X_val, y_val, ids_val, xy_val, wvl_names, out_dir):
    t0 = time.time()
    k, press = select_components(X_cal, y_cal, seed=split)
    preds = np.zeros((len(y_val), N_ITER)); coefs = np.zeros((N_ITER, X_cal.shape[1])); vips = np.zeros_like(coefs)
    for it in range(N_ITER):
        XX, _, yy, _ = train_test_split(X_cal, y_cal, test_size=0.3, random_state=it)
        m = PLSRegression(n_components=k, scale=True).fit(XX, yy)
        preds[:, it] = m.predict(X_val).ravel()
        coefs[it] = np.asarray(m.coef_).reshape(-1)[:X_cal.shape[1]]
        vips[it] = vip_scores(m)
    df = pd.DataFrame({"point_id": ids_val, "x": xy_val[:, 0], "y": xy_val[:, 1], trait: y_val})
    for it in range(N_ITER):
        df[f"iteration_{it + 1}"] = preds[:, it]
    df["mean"] = preds.mean(axis=1); df["std"] = preds.std(axis=1)
    sd = f"{out_dir}/{source}"; os.makedirs(sd, exist_ok=True)
    tag = f"{trait}_split{split}"
    df.to_csv(f"{sd}/{tag}_df.csv", index=False)
    pd.DataFrame(coefs, columns=wvl_names).to_csv(f"{sd}/{tag}_coefficients.csv", index=False)
    pd.DataFrame(vips, columns=wvl_names).to_csv(f"{sd}/{tag}_VIP.csv", index=False)
    press.to_csv(f"{sd}/{tag}_cvpress.csv", index=False)
    return {"source": source, "trait": trait, "split": split, "n_components": k, "n_cal": len(y_cal),
            "n_val": len(y_val), "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------ metrics
def metrics(ref, pred, sd_full, rng_full=np.nan):
    """sd_full / rng_full: SD and (max - min) of the reference over the FULL validation set of the
    split -- one denominator for every stratum and, because splits are shared, for every source.
    NRMSE_range = RMSE / (max - min) is the paper's definition; NRMSE_sd is kept for reference."""
    n = len(ref)
    if n < 30 or np.std(ref) == 0 or np.std(pred) == 0:
        return dict(n=n, ref_sd=np.nan, R2=np.nan, RMSE=np.nan, NRMSE_range=np.nan, NRMSE_sd=np.nan, bias=np.nan, slope=np.nan)
    r = np.corrcoef(ref, pred)[0, 1]; rmse = float(np.sqrt(np.mean((pred - ref) ** 2)))
    return dict(n=n, ref_sd=float(np.std(ref)), R2=float(r * r), RMSE=rmse, NRMSE_range=float(rmse / rng_full),
                NRMSE_sd=float(rmse / sd_full), bias=float(np.mean(pred - ref)), slope=float(np.polyfit(ref, pred, 1)[0]))


def build_strata(tab, sel_ids):
    """Stratum labels for the selected points (tertiles computed on the selected sample)."""
    t = tab.loc[sel_ids]
    strata = {"full": pd.Series(True, index=sel_ids),
              "fusion_inside": t.in_fusion_train_area == 1, "fusion_outside": t.in_fusion_train_area == 0}
    breaks = {}
    for key in ("hls", "s2"):
        sc = t[f"{key}_mean_abs_z"]; ok = sc.notna()
        b1, b2 = np.percentile(sc[ok], [100 / 3, 200 / 3]); breaks[key] = [float(b1), float(b2)]
        strata[f"{key}_stable"] = ok & (sc < b1); strata[f"{key}_moderate"] = ok & (sc >= b1) & (sc < b2)
        strata[f"{key}_changed"] = ok & (sc >= b2)
    return strata, breaks


def compute_metrics(out_dir, results, strata):
    rows = []
    for r in results:
        df = pd.read_csv(f"{out_dir}/{r['source']}/{r['trait']}_split{r['split']}_df.csv").set_index("point_id")
        ref, pred = df[r["trait"]].values, df["mean"].values
        sd_full = float(np.std(ref)); rng_full = float(np.max(ref) - np.min(ref))
        it_cols = [c for c in df.columns if c.startswith("iteration_")]
        for name, mask in strata.items():
            m = mask.reindex(df.index).fillna(False).values.astype(bool)
            rec = dict(source=r["source"], trait=r["trait"], split=r["split"], stratum=name, n_components=r["n_components"],
                       ref_range_full=rng_full, **metrics(ref[m], pred[m], sd_full, rng_full))
            if m.sum() >= 30:
                r2s = [metrics(ref[m], df[c].values[m], sd_full, rng_full)["R2"] for c in it_cols]
                rec["R2_iter_sd"] = float(np.nanstd(r2s))
            rows.append(rec)
    long = pd.DataFrame(rows)
    long.to_csv(f"{out_dir}/metrics_long.csv", index=False)
    summ = (long.groupby(["source", "trait", "stratum"])
            .agg(n=("n", "median"), n_components=("n_components", "median"), ref_sd=("ref_sd", "mean"),
                 R2=("R2", "mean"), R2_sd=("R2", "std"), RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                 NRMSE_range=("NRMSE_range", "mean"), NRMSE_range_sd=("NRMSE_range", "std"),
                 NRMSE_sd=("NRMSE_sd", "mean"), NRMSE_sd_sd=("NRMSE_sd", "std"), bias=("bias", "mean"),
                 slope=("slope", "mean"), slope_sd=("slope", "std"), n_splits=("split", "nunique")).reset_index())
    summ.to_csv(f"{out_dir}/metrics_summary.csv", index=False)
    return long, summ


# --------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--stable-only", action="store_true")
    ap.add_argument("--sources", default=None, help="comma list to restrict (debug)")
    ap.add_argument("--traits", default=None, help="comma list to restrict (debug)")
    ap.add_argument("--companion", action="append", default=[],
                    help="NAME=path.csv : extra reflectance source with columns NAME_model_<wvl>_nm keyed by point_id "
                         "(e.g. a retrained fused product); repeatable. Appended to the source list.")
    ap.add_argument("--out", default=None, help="output folder (default 5_random_modeling_clean[_stable])")
    a = ap.parse_args()
    out_dir = a.out or (OUT + ("_stable" if a.stable_only else ""))
    os.makedirs(out_dir, exist_ok=True); os.makedirs(f"{out_dir}/splits", exist_ok=True)
    sources = a.sources.split(",") if a.sources else list(SOURCES)
    traits = a.traits.split(",") if a.traits else TRAITS
    companions = {}
    for spec in a.companion:
        name, path = spec.split("=", 1)
        companions[name] = pd.read_csv(path).set_index("point_id")
        if name not in sources:
            sources.append(name)
        log(f"companion source {name}: {companions[name].shape[1]} columns from {path}")

    log("loading tables ...")
    tab = pd.read_csv(TABLE).set_index("point_id")
    sel = (tab.keep_main == 1) & (tab.veg60_ok == 1)
    if a.stable_only:
        sel &= tab.hls_mean_abs_z < STABLE_MAX
    sel_ids = tab.index[sel].values
    log(f"selected points: {len(sel_ids)}" + (" (stable-only, HLS mean|z| < %.1f)" % STABLE_MAX if a.stable_only else ""))

    # sanity check of the nested-prediction shortcut against a direct fit
    Xchk = tab.loc[sel_ids[:3000], refl_columns("EMIT")].values; ychk = tab.loc[sel_ids[:3000], "HR_LMA"].values
    m30 = PLSRegression(n_components=12, scale=True).fit(Xchk, ychk)
    p_nested = nested_predictions(m30, Xchk[:500], [5, 12])
    p_direct5 = PLSRegression(n_components=5, scale=True).fit(Xchk, ychk).predict(Xchk[:500]).ravel()
    assert np.allclose(p_nested[12].ravel(), m30.predict(Xchk[:500]).ravel(), atol=1e-6), "nested k=max mismatch"
    assert np.allclose(p_nested[5].ravel(), p_direct5, atol=1e-5), "nested k<max mismatch"
    log("nested PLS prediction check passed")

    # shared splits
    splits = {}
    for s in range(a.n_splits):
        cal, val = train_test_split(sel_ids, test_size=TEST_SIZE, random_state=s)
        splits[s] = (np.sort(cal), np.sort(val))
        pd.DataFrame({"point_id": np.concatenate([cal, val]), "set": ["cal"] * len(cal) + ["val"] * len(val)}) \
            .to_csv(f"{out_dir}/splits/split{s}_ids.csv", index=False)
    strata, breaks = build_strata(tab, sel_ids)
    json.dump({"n_points": int(len(sel_ids)), "n_splits": a.n_splits, "test_size": TEST_SIZE, "max_components": MAX_COMP,
               "cv_folds": CV_FOLDS, "n_iter": N_ITER, "bands_hyperspectral": int(len(KEEP_WVL)), "bad_windows_nm": BAD_WINDOWS,
               "stable_only": a.stable_only, "stable_max": STABLE_MAX, "tertile_breaks_on_selected_sample": breaks,
               "sources": sources, "traits": traits}, open(f"{out_dir}/run_config.json", "w"), indent=2)

    # jobs
    jobs = []
    for source in sources:
        for trait in traits:
            cols = refl_columns(source, trait)
            src_tab = companions[source] if source in companions else tab
            X_all = src_tab.loc[sel_ids, cols].values.astype(np.float64)
            y_all = tab.loc[sel_ids, ref_column(source, trait)].values.astype(np.float64)
            xy_all = tab.loc[sel_ids, ["x", "y"]].values
            ok = np.isfinite(X_all).all(axis=1) & np.isfinite(y_all)
            if ok.sum() < len(ok):
                log(f"  {source}/{trait}: {len(ok) - ok.sum()} rows with missing values dropped")
            pos = {pid: i for i, pid in enumerate(sel_ids)}
            for s, (cal, val) in splits.items():
                ic = np.array([pos[p] for p in cal]); iv = np.array([pos[p] for p in val])
                ic = ic[ok[ic]]; iv = iv[ok[iv]]
                wvl_names = [c for c in cols]
                jobs.append(delayed(run_job)(source, trait, s, X_all[ic], y_all[ic], X_all[iv], y_all[iv],
                                             sel_ids[iv], xy_all[iv], wvl_names, out_dir))
    log(f"{len(jobs)} models ({len(sources)} sources x {len(traits)} traits x {a.n_splits} splits) on {a.workers} workers")
    t0 = time.time()
    results = Parallel(n_jobs=a.workers, verbose=5)(jobs)
    log(f"modeling done in {(time.time() - t0) / 60:.1f} min")
    comp = pd.DataFrame(results); comp.to_csv(f"{out_dir}/components.csv", index=False)

    log("computing metrics ...")
    long, summ = compute_metrics(out_dir, results, strata)
    pd.set_option("display.width", 220)
    piv = summ[summ.stratum == "full"].pivot(index="source", columns="trait", values="R2").reindex(index=sources, columns=traits)
    log("\nValidation R2 (mean over splits), full validation set:\n" + piv.round(3).to_string())
    log("\nchosen components (median over splits):\n" +
        comp.groupby(["source"]).n_components.median().reindex(sources).to_string())
    log("Outputs in", out_dir)


if __name__ == "__main__":
    main()
