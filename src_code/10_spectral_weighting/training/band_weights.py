"""
Trait-specific band weights for the fusion loss, built from the field-calibrated AVIRIS-NG
PLSR models (0_shift_hr_traits_paras/SHIFT_PLSR_raw_coef/*.json), i.e. the same information
the study uses:

    1. mean PLSR coefficient over the 200 permutation models of a trait
    2. |coefficient| mapped from the AVIRIS grid (5 nm) onto the fusion band grid
       (400-2400 nm at 10 nm, bad windows removed) by averaging within +/-5 nm
    3. the N bands with the largest |coefficient| are candidate trait-relevant spectral features
    4. each feature is expanded by +/-W nm
    5. bands inside any window get weight R, others 1; the vector is normalized to mean 1
       so the mean band weight stays at one and R=1 is exactly the baseline loss

`traits` can be one trait (published per-trait design) or a list (one multi-trait model).
"""
import study_paths as study
import os
from pathlib import Path
import glob
import json
import numpy as np

COEF_DIR = str(study.WORK / '0_shift_hr_traits_paras/SHIFT_PLSR_raw_coef')
TRAITS13 = ["chl_area", "LWC_area", "LWC", "LMA", "lignin", "cellulose", "hemicellulose", "%C",
            "nitrogen", "phenolics_mg_g", "phosphorus", "potassium", "sulfur"]


def trait_importance(trait, kept_wvl, half_width_nm=5.0):
    files = glob.glob(os.path.join(COEF_DIR, f"PLSR_raw_coef_{trait}_[[]*.json"))
    if not files:
        raise FileNotFoundError(f"no PLSR coefficient file for trait {trait} in {COEF_DIR}")
    d = json.load(open(files[0]))
    coef = np.asarray(d["model"]["coefficients"], dtype=float)          # (n_perm, n_wvl)
    wl = np.asarray(d["wavelengths"], dtype=float)
    imp_src = np.abs(coef.mean(axis=0))
    imp = np.zeros(len(kept_wvl))
    for i, w in enumerate(kept_wvl):
        m = np.abs(wl - w) <= half_width_nm
        imp[i] = imp_src[m].mean() if m.any() else 0.0
    return imp, (float(wl.min()), float(wl.max()))


def build_weights(kept_wvl, traits, n_bands=10, window_nm=20, ratio=3.0):
    kept_wvl = np.asarray(kept_wvl, dtype=float)
    mask = np.zeros(len(kept_wvl), bool)
    per_trait = {}
    for t in traits:
        imp, rng = trait_importance(t, kept_wvl)
        order = np.argsort(-imp)
        top = [int(i) for i in order[:n_bands] if imp[i] > 0]
        centers = kept_wvl[top]
        win = np.zeros(len(kept_wvl), bool)
        for c in centers:
            win |= np.abs(kept_wvl - c) <= window_nm
        mask |= win
        per_trait[t] = {"model_range_nm": rng, "top_bands_nm": sorted(int(c) for c in centers),
                        "n_window_bands": int(win.sum())}
    w = np.where(mask, float(ratio), 1.0)
    w = w / w.mean()
    meta = {"traits": list(traits), "n_bands": n_bands, "window_nm": window_nm, "ratio": ratio,
            "n_kept_bands": int(len(kept_wvl)), "n_window_bands": int(mask.sum()),
            "window_share_of_bands": float(mask.mean()),
            "window_share_of_loss_weight": float(w[mask].sum() / w.sum()) if mask.any() else 0.0,
            "window_bands_nm": [int(x) for x in kept_wvl[mask]], "per_trait": per_trait}
    return w.astype(np.float32), mask, meta


if __name__ == "__main__":
    wvl = np.arange(400, 2401, 10)
    bad = [(1320, 1440), (1790, 2040)]
    kept = np.array([w for w in wvl if not any(lo <= w <= hi for lo, hi in bad)])
    w, m, meta = build_weights(kept, TRAITS13)
    print(json.dumps({k: v for k, v in meta.items() if k != "per_trait"}, indent=1))
    for t, v in meta["per_trait"].items():
        print(f"{t:15s} range {v['model_range_nm']}  top bands {v['top_bands_nm']}")
