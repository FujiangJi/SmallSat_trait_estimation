#!/usr/bin/env python3
"""
PLSR evaluation of the per-trait guided fusion grid.

For each trait, every companion table 4_point_samples/guided_n*_w*_r*_<trait>_s*_reflectance.csv
is a reflectance source that is evaluated ONLY on that trait, with the same clean sample, the
same five shared splits and the same PLSR protocol as everything else (fit_plsr.py).

Outputs -> 5_random_modeling_clean_fusion_pertrait/<trait>/   (one folder per trait; %C -> carbon)
Baseline seeds are already evaluated in 5_random_modeling_clean_fusion_baseline/ and are not rerun.

    python evaluate_grid.py                # all traits that have companions
    python evaluate_grid.py --traits cellulose,LMA
"""
import study_paths as study
import os
from pathlib import Path
import re
import glob
import argparse
import subprocess
import sys

ROOT = str(study.RESULTS)
PY = sys.executable
PLSR = str(study.PLSR)
SAMPLES = f"{ROOT}/6_retrain_fusion_model/4_point_samples"
OUT = f"{ROOT}/5_random_modeling_clean_fusion_pertrait"
TRAITS = ["chl_area", "LWC_area", "LWC", "LMA", "lignin", "cellulose", "hemicellulose", "%C",
          "nitrogen", "phenolics_mg_g", "phosphorus", "potassium", "sulfur"]
SAFE = {"%C": "carbon"}


def companions_for(trait):
    safe = SAFE.get(trait, trait)
    pat = re.compile(rf"^guided_n(\d+)_w(\d+)_r(\d+)_{re.escape(safe)}_s(\d+)_reflectance\.csv$")
    out = []
    for f in sorted(glob.glob(f"{SAMPLES}/guided_*_reflectance.csv")):
        if pat.match(os.path.basename(f)):
            tag = os.path.basename(f).replace("_reflectance.csv", "")
            out.append((tag.upper(), f, tag))                      # (PLSR source name, csv, original-case run tag)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traits", default=None)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only-complete", action="store_true", help="skip companions whose run_summary.json is missing")
    a = ap.parse_args()
    traits = a.traits.split(",") if a.traits else TRAITS
    for tr in traits:
        comps = companions_for(tr)
        if a.only_complete:
            comps = [c for c in comps if os.path.exists(f"{ROOT}/6_retrain_fusion_model/2_saved_models/{c[2]}/run_summary.json")]
        if not comps:
            print(f"{tr}: no companions yet"); continue
        out_dir = f"{OUT}/{SAFE.get(tr, tr)}"
        cmd = [PY, PLSR, "--n-splits", "5", "--workers", str(a.workers), "--traits", tr, "--out", out_dir,
               "--sources", ",".join(c[0] for c in comps)]
        for n, f, _ in comps:
            cmd += ["--companion", f"{n}={f}"]
        print(f"{tr}: {len(comps)} products -> {out_dir}", flush=True)
        log = f"{out_dir}_plsr.log"; os.makedirs(OUT, exist_ok=True)
        with open(log, "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True)
        print(f"   log: {log}", flush=True)


if __name__ == "__main__":
    main()
