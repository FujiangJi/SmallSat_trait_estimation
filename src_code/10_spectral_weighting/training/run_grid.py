#!/usr/bin/env python3
"""
Driver for one MSAHFNet fusion run (baseline or trait-guided), end to end:
    data -> band weights -> training (once-per-epoch validation, early stopping) -> held-out
    tile metrics -> whole-research-area fusion -> companion table sampled at the clean points
    (and optionally the full-area GeoTIFF).

Per-trait guided design (the paper's Section 2.3.5): one model per trait, weighted on that
trait's selected spectral windows, evaluated only on that trait.

Examples
    python run_grid.py --variant baseline --seed 0
    python run_grid.py --variant guided --seed 0 --traits cellulose --n-bands 10 --window 20 --ratio 3
    python run_grid.py --variant guided --seed 0 --traits LWC_area --n-bands 5 --window 10 --ratio 10 --no-tif

Outputs (ROOT = redo_experiments/6_retrain_fusion_model)
    ROOT/2_saved_models/<tag>/   checkpoint, training log + curves, band-weight JSON, test/validate
                                 metrics + per-band RMSE, held-out tile GeoTIFFs, run_summary.json
    ROOT/4_point_samples/<tag>_reflectance.csv     (always)
    ROOT/3_fused_images/<tag>_fused_research_area.tif   (unless --no-tif; can be regenerated
                                 later from the checkpoint with --skip-train)
    ROOT/0_log_files/<tag>.log
Tag: baseline_s<seed> | guided_n<N>_w<W>_r<R>_<trait>_s<seed>   (%C is written as carbon)
"""
import study_paths as study
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import sys
import json
import time
import argparse
import datetime
import numpy as np
import torch
torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_FREE_GPU_GB = 7.0   # a run needs ~5.5 GB; wait rather than crash when the shared GPU is full
sys.path.insert(0, HERE)
ROOT = str(study.GRID)

from data_extraction import data_extraction
from modeling_data_load import modeling_data_loader
from models.MSAHFNET import MSAHFNET
from models.loss import WeightedFusionLoss
from band_weights import build_weights, TRAITS13
from train import model_training, set_seed
from evaluate_tiles import model_testing
from fuse_full_area import fuse_area, write_tif, sample_points

SAFE = {"%C": "carbon"}


class Tee(object):
    def __init__(self, filepath):
        self.terminal = sys.__stdout__; self.log = open(filepath, "a")
    def write(self, m):
        self.terminal.write(m); self.log.write(m)
    def flush(self):
        self.terminal.flush(); self.log.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variant", choices=["baseline", "guided"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bands", type=int, default=10)
    ap.add_argument("--window", type=float, default=20.0, help="half-width in nm")
    ap.add_argument("--ratio", type=float, default=3.0)
    ap.add_argument("--traits", default="all13", help="one trait (per-trait design), a comma list, or all13")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--min-epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patch", type=int, default=120)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--skip-train", action="store_true", help="reuse an existing checkpoint for this tag")
    ap.add_argument("--no-tif", action="store_true", help="sample the clean points from memory; do not write the 8.6 GB GeoTIFF")
    ap.add_argument("--skip-area", action="store_true", help="no whole-area fusion at all")
    a = ap.parse_args()

    traits = TRAITS13 if a.traits == "all13" else a.traits.split(",")
    trait_tag = "all13" if a.traits == "all13" else "+".join(SAFE.get(t, t) for t in traits)
    if a.tag is None:
        a.tag = f"baseline_s{a.seed}" if a.variant == "baseline" else f"guided_n{a.n_bands}_w{int(a.window)}_r{a.ratio:g}_{trait_tag}_s{a.seed}"
    out_dir = f"{ROOT}/2_saved_models/{a.tag}/"; os.makedirs(out_dir, exist_ok=True); os.makedirs(f"{ROOT}/0_log_files", exist_ok=True)
    sys.stdout = Tee(f"{ROOT}/0_log_files/{a.tag}.log"); sys.stderr = sys.stdout
    print(f"\n===== {a.tag} | {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {vars(a)}")
    t0 = time.time()
    set_seed(a.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for fusion training.")
    waited = 0
    while torch.cuda.mem_get_info()[0] / 1e9 < MIN_FREE_GPU_GB:
        if waited == 0:
            print(f"waiting for >= {MIN_FREE_GPU_GB} GB free GPU memory (now {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB) ...", flush=True)
        time.sleep(60); waited += 1
    if waited:
        print(f"GPU memory available after {waited} min", flush=True)

    # ---- data (bad bands removed inside data_extraction -> 162 bands)
    train_data, test_data, validate_data, scale_ratio, target_wvl, hr_wvl, out_wvl, exclude_indices, test_gt, test_proj = \
        data_extraction(f"{ROOT}/", "2_SHIFT", 5)
    n_bands = train_data[0].shape[2]
    data_loader, vali_list, test_list = modeling_data_loader(train_data, test_data, validate_data, a.patch, scale_ratio, seed=a.seed)

    # ---- loss weights; the in/out-window report uses the run's own windows (baseline: the 13-trait union)
    if a.variant == "guided":
        w, mask, meta = build_weights(target_wvl, traits, a.n_bands, a.window, a.ratio)
        json.dump(meta, open(f"{out_dir}{a.tag}_band_weights.json", "w"), indent=1)
        print(f"guided loss for {traits}: {meta['n_window_bands']} of {n_bands} bands weighted x{a.ratio:g} "
              f"({meta['window_share_of_bands']:.0%} of bands, {meta['window_share_of_loss_weight']:.0%} of loss weight); "
              f"windows (nm): {meta['window_bands_nm']}")
        criterion = WeightedFusionLoss(w).cuda(); report_mask = mask
    else:
        _, report_mask, _ = build_weights(target_wvl, TRAITS13, 10, 20.0, 3.0)
        criterion = WeightedFusionLoss(None).cuda()
        print("baseline loss: unweighted 0.2 SAM + 0.6 MSE + 0.2 SmoothL1")

    # ---- model
    set_seed(a.seed)
    model = MSAHFNET(int(scale_ratio), len(hr_wvl), n_bands).cuda()
    model_path = f"{out_dir}{a.tag}_best.pth"
    if a.skip_train and os.path.exists(model_path):
        print(f"skipping training, loading {model_path}"); best_epoch, best_val = None, None
    else:
        model_path, best_epoch, best_val = model_training(model, criterion, data_loader, vali_list, scale_ratio, report_mask,
                                                          a.epochs, a.lr, a.patience, a.min_epochs, out_dir, a.tag, a.seed)
    ck = torch.load(model_path, map_location="cuda"); model.load_state_dict(ck["model_state_dict"])
    print(f"loaded best checkpoint from epoch {ck.get('epoch')}")

    # ---- held-out tiles (outside the training footprint)
    m_test = model_testing(model, criterion, test_list, scale_ratio, report_mask, exclude_indices, out_wvl, test_gt, test_proj, out_dir, a.tag, "test")
    m_val = model_testing(model, criterion, vali_list, scale_ratio, report_mask, exclude_indices, out_wvl, test_gt, test_proj, out_dir, a.tag, "validate")

    # ---- whole research area -> point samples (+ GeoTIFF unless --no-tif)
    fused_tif, companion = None, None
    if not a.skip_area:
        del data_loader, train_data; torch.cuda.empty_cache()
        out, invalid, gt, proj = fuse_area(model, exclude_indices, scale_ratio)
        companion = sample_points(out, invalid, gt, exclude_indices, out_wvl, a.tag.upper(), f"{ROOT}/4_point_samples/{a.tag}_reflectance.csv")
        if not a.no_tif:
            fused_tif = write_tif(out, invalid, gt, proj, exclude_indices, out_wvl, f"{ROOT}/3_fused_images/{a.tag}_fused_research_area.tif")
        del out

    json.dump({"tag": a.tag, "args": vars(a), "traits": traits, "n_bands_model": int(n_bands), "best_epoch": best_epoch,
               "best_val_loss": best_val, "test": m_test, "validate": m_val, "fused_tif": fused_tif, "companion_csv": companion,
               "hours": round((time.time() - t0) / 3600, 3)}, open(f"{out_dir}run_summary.json", "w"), indent=1, default=str)
    print(f"===== done {a.tag} in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
