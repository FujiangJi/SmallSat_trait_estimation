import os
import gc
from design import save,now,STATUS
import time
import random
import datetime
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from infer import predict_full, crop_divisible, per_band_rmse


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, criterion, ref, lr, hr, scale_ratio, report_mask):
    """One validation pass over the whole validation tile (tiled inference).
    Returns loss, overall RMSE, in-window RMSE, out-of-window RMSE (RMSE averaged over bands)."""
    ref_c, lr_c, hr_c = crop_divisible(ref, lr, hr, scale_ratio)
    out = predict_full(model, lr_c, hr_c, scale_ratio)                 # (C,H,W) cpu
    ref_cpu = ref_c[0].float().cpu()
    with torch.no_grad():
        loss = criterion(out.unsqueeze(0).to(criterion.w.device if getattr(criterion, "w", None) is not None else "cpu"),
                         ref_cpu.unsqueeze(0).to(criterion.w.device if getattr(criterion, "w", None) is not None else "cpu")).item()
    rm = per_band_rmse(out, ref_cpu)
    return loss, float(np.sqrt(np.mean(rm ** 2))), float(rm[report_mask].mean()), float(rm[~report_mask].mean())


@torch.no_grad()
def fast_evaluate(model,criterion,ref,lr,hr,scale_ratio,report_mask,device_ref):
    ref_c,lr_c,hr_c=crop_divisible(ref,lr,hr,scale_ratio)
    out=predict_full(model,lr_c,hr_c,scale_ratio,on_gpu=True)
    loss=criterion(out.unsqueeze(0),device_ref.unsqueeze(0)).item()
    rm=per_band_rmse(out,device_ref)
    return loss,float(np.sqrt(np.mean(rm**2))),float(rm[report_mask].mean()),float(rm[~report_mask].mean())


def model_training(model, criterion, data_loader, vali_list, scale_ratio, report_mask, n_epochs, lr, patience,
                   min_epochs, out_dir, tag, seed, paired=False):
    """Validate once per epoch and retain the checkpoint with the lowest validation loss.
    Only the paired extension checks whether device-side validation can be used.
    Both experiments use the same patience and minimum-epoch rules."""
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model size: {n_par / 1e6:.3f}M parameters | epochs <= {n_epochs}, patience {patience}, min epochs {min_epochs}")
    model_path = os.path.join(out_dir, f"{tag}_best.pth")
    vali_ref, vali_lr, vali_hr = vali_list

    rows = []
    best, best_epoch, since_best = float("inf"), -1, 0
    t0 = time.time()
    fast = paired and criterion.w is not None
    dev_ref=crop_divisible(*vali_list,scale_ratio)[0][0].float().to(device) if fast else None
    progress=STATUS/(tag+'.json')
    for epoch in range(n_epochs):
        model.train()
        tr_sum, nb = 0.0, 0
        for ref_b, lr_b, hr_b in data_loader:
            ref_b = ref_b.to(device).float(); lr_b = lr_b.to(device).float(); hr_b = hr_b.to(device).float()
            optimizer.zero_grad()
            out = model(lr_b, hr_b)
            loss = criterion(out, ref_b)
            loss.backward()
            optimizer.step()
            tr_sum += loss.item(); nb += 1
        if fast:
            vals=fast_evaluate(model,criterion,*vali_list,scale_ratio,report_mask,dev_ref)
            if epoch==0:
                reference=evaluate(model,criterion,*vali_list,scale_ratio,report_mask)
                print('Validation check versus legacy loss and diagnostics', np.subtract(vals,reference),flush=True)
                fast=vals[0]==reference[0] and np.allclose(vals,reference,rtol=2e-6,atol=1e-8)
                vals=reference
                if not fast:print('Using original validation implementation',flush=True)
        else:
            vals=evaluate(model,criterion,*vali_list,scale_ratio,report_mask)
        v_loss, v_rmse, v_in, v_out=vals
        if paired and not np.isfinite([tr_sum,*vals]).all():raise ValueError("nonfinite loss or metrics")
        rows.append(dict(epoch=epoch + 1, train_loss=tr_sum / nb, val_loss=v_loss, val_rmse=v_rmse,
                         val_rmse_in_window=v_in, val_rmse_out_window=v_out, seconds=time.time() - t0))
        improved = v_loss < best
        if improved:
            best, best_epoch, since_best = v_loss, epoch + 1, 0
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "val_loss": best, "tag": tag, "seed": seed}, model_path)
        else:
            since_best += 1
        if paired:
            save(progress,dict(tag=tag,when=now(),pid=os.getpid(),phase="training",fast_validation=bool(fast),best_epoch=best_epoch,best_val_loss=best,**rows[-1]))
        if epoch % 10 == 0 or improved and epoch % 5 == 0:
            print(f"{datetime.datetime.now():%H:%M:%S} epoch {epoch + 1:4d}  train {tr_sum / nb:.4f}  val {v_loss:.4f}"
                  f"  rmse {v_rmse:.4f} (in-window {v_in:.4f}, out {v_out:.4f})  best {best:.4f}@{best_epoch}", flush=True)
        if epoch + 1 >= min_epochs and since_best >= patience:
            print(f"early stop at epoch {epoch + 1}: no improvement for {patience} epochs (best {best:.4f} at {best_epoch})")
            break
        if not paired:
            torch.cuda.empty_cache()
            gc.collect()
        elif (epoch + 1) % 50 == 0:
            gc.collect()

    log = pd.DataFrame(rows); log.to_csv(os.path.join(out_dir, f"{tag}_training_log.csv"), index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    axes[0].plot(log.epoch, log.train_loss, c="r"); axes[0].set_title("train loss"); axes[0].set_yscale("log")
    axes[1].plot(log.epoch, log.val_loss, c="b"); axes[1].axvline(best_epoch, c="k", ls=":"); axes[1].set_title("validation loss"); axes[1].set_yscale("log")
    axes[2].plot(log.epoch, log.val_rmse_in_window, c="orange", label="in-window"); axes[2].plot(log.epoch, log.val_rmse_out_window, c="gray", label="out-of-window")
    axes[2].set_title("validation RMSE by band group"); axes[2].legend(fontsize=8)
    for ax in axes: ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    fig.suptitle(tag, fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{tag}_training_curves.png"), dpi=150); plt.close(fig)
    print(f"training done in {(time.time() - t0) / 3600:.2f} h; best epoch {best_epoch}, best val loss {best:.4f}")
    return model_path, best_epoch, best
