"""Build trait and split tables shared by Figs. 4 and S2."""
import study_paths as study
from pathlib import Path
import argparse
import json


import numpy as np
import pandas as pd
from scipy import stats


HERE = study.output_dir('7_temporal_revision')
STYLE = study.VIZ / "manuscript.mplstyle"
PORTABLE = (HERE / "source_data/validation_splits.csv").is_file()

# Use the same row and column order in both panels of Fig. 4.
models = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
          "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
traits = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
ylabels = ["EMIT", "PlanetScope", "DSSFNet", "MSHFNet", "MSAHFNet", "SSFCNN",
           "TFNet", "ConSSFCNN", "ResTFNet", "MSDCNN", "SSRNet"]
tr_names = dict(zip(traits, [
    "Chl a+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
    "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"
]))
units = dict(zip(traits, [
    "(μg cm⁻²)", "(mol m⁻²)", "(% FW)", "(g m⁻²)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)",
    "(% DM)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)"
]))
model_names = dict(zip(models, ylabels))
n_train, n_test, n_splits = 15321, 3831, 5


# The original notebook's statistic is the square of Pearson's r, per split.
def rsquared(x, y):
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    a = r_value**2
    return a


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_predictions(root, qa):
    """Calculate the figure using all validation pixels shared across inputs."""
    data_path = root.parent / "5_random_modeling_clean"
    cfg = json.loads((data_path / "run_config.json").read_text())
    check(cfg["traits"] == traits and not cfg["stable_only"], "Need the full-sample fits")
    check(cfg["n_points"] == n_train+n_test and cfg["n_splits"] == n_splits, "Wrong protocol")
    ref_columns = [prefix + name for prefix in ("upscaled_", "HR_") for name in traits]
    sample = pd.read_csv(root.parent / "4_sample_table_clean/sample_table.csv",
                         usecols=["point_id", "x", "y", "keep_main", "veg60_ok"] + ref_columns)
    sample = sample.query("keep_main == 1 and veg60_ok == 1").set_index("point_id")
    check(len(sample) == n_train+n_test and not sample[["x","y"]].duplicated().any(),
          "Expected 19,152 unique locations")
    validation = []
    for j in range(n_splits):
        part = pd.read_csv(data_path / "splits" / f"split{j}_ids.csv")
        cal = part.loc[part.set == "cal", "point_id"].to_numpy()
        val = np.sort(part.loc[part.set == "val", "point_id"].to_numpy())
        check(len(cal) == n_train and len(val) == n_test and part.point_id.is_unique
              and set(part.point_id) == set(sample.index), "Calibration and validation ID mismatch")
        validation.append(val)

    rows, audit = [], []
    for arch in models:
        # Only native EMIT is calibrated and evaluated against the 60 m reference.
        reference = "upscaled_" if arch == "EMIT" else "HR_"
        for tr in traits:
            for j, ids in enumerate(validation):
                file = data_path / arch / f"{tr}_split{j}_df.csv"
                df = pd.read_csv(file, usecols=["point_id", tr, "mean"]).sort_values("point_id")
                np.testing.assert_array_equal(df.point_id.to_numpy(), ids)
                x = df["mean"].to_numpy()
                y = df[tr].to_numpy()
                np.testing.assert_allclose(y, sample.loc[ids, reference+tr].to_numpy(), atol=1e-9)
                check(np.isfinite(x).all() and np.isfinite(y).all(), f"Missing value in {file}")
                # The previous figure applied x > 0 separately to every fit.
                # Keep common held-out pixels. Record the filter's impact in QA only.
                positive = x > 0
                old_r2 = rsquared(x[positive], y[positive])
                if tr == "LWC":
                    # SHIFT LWC is water as percent fresh weight. LWC_area is separate.
                    x, y = 100.0 - x, 100.0 - y
                r2 = rsquared(x, y)
                rmse = np.sqrt(np.mean((x-y)**2))
                rows.append((arch, tr, j, len(ids), 60 if arch == "EMIT" else 5, r2, rmse))
                audit.append((arch, tr, j, int((~positive).sum()), old_r2, r2))
    splits = pd.DataFrame(rows, columns=["source","trait","split","n","reference_m","r2","RMSE"])
    changes = pd.DataFrame(audit, columns=["source","trait","split","n_removed","r2_positive","r2_all"])
    qa.mkdir(exist_ok=True, parents=True)
    changes.to_csv(qa / "positive_filter_check.csv", index=False)
    means = changes.groupby(["source","trait"])[["r2_positive","r2_all"]].mean()
    print("Predictions excluded by the old rule on the new data:", changes.n_removed.sum())
    print("Max absolute change in a 5-split mean R² from the filter alone:",
          (means.r2_positive - means.r2_all).abs().max())

    saved = pd.read_csv(root / "tables/metrics_splits.csv").query('group == "full"')
    original = pd.read_csv(data_path / "metrics_long.csv").query('stratum == "full"')
    keys = ["source","trait","split"]
    tab = splits.set_index(keys)
    for ref in [saved, original.rename(columns={"R2": "r2"})]:
        comp = ref.set_index(keys).loc[tab.index]
        np.testing.assert_allclose(tab[["r2","RMSE"]], comp[["r2","RMSE"]], rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(tab.n, comp.n)
    print("Verified all 715 R² and RMSE pairs against the two archived result tables.")
    return splits


def summarize(splits):
    """Average split-specific statistics before any rounding or paired comparison."""
    keys = ["source","trait","split"]
    wanted = pd.MultiIndex.from_product([models, traits, range(n_splits)], names=keys)
    ranked = splits.set_index(keys)
    check(ranked.index.is_unique and ranked.index.sort_values().equals(wanted.sort_values()),
          "Need all 11 sources, 13 traits and five splits")
    check(splits.n.eq(n_test).all() and np.isfinite(splits[["r2","RMSE"]].to_numpy()).all(),
          "Missing metrics or incorrect validation size")
    check(np.array_equal(splits.reference_m, np.where(splits.source == "EMIT", 60, 5)),
          "Wrong reference scale")
    check(splits.r2.between(0,1).all() and splits.RMSE.gt(0).all(), "Invalid score")
    cells = splits.groupby(["source", "trait"], sort=False).agg(
        reference_m=("reference_m","first"), r2=("r2","mean"), r2_sd=("r2","std"),
        RMSE=("RMSE","mean"), RMSE_sd=("RMSE","std")).reset_index()
    cells["model"] = cells.source.map(model_names)
    cells["trait_label"] = cells.trait.map(tr_names)
    cells["unit"] = cells.trait.map(units)
    accu_df = cells.pivot(index="source", columns="trait", values="r2").loc[models,traits]
    ref = cells[cells.source == "Planet"].set_index("trait")
    paired = cells[cells.source.isin(models[2:])].copy()
    paired["delta_r2"] = paired.r2 - paired.trait.map(ref.r2)
    paired["reduction_pct"] = 100*(1 - paired.RMSE/paired.trait.map(ref.RMSE))
    check(len(paired) == 117 and paired.reference_m.eq(5).all(), "Only 5 m paired contrasts")
    return cells, accu_df, paired


def cross_check(root, cells, paired):
    """Reconcile the table with the independent protocol check and Fig. S17."""
    keys = ["source", "trait"]
    ref = pd.read_csv(root / "tables/metrics_5split.csv").query('group == "full"')
    comp = cells.set_index(keys)
    np.testing.assert_allclose(comp[["r2","RMSE"]], ref.set_index(keys).loc[comp.index,["r2","RMSE"]],
                               rtol=1e-9, atol=1e-10)
    audit_path = root.parent / "8_protocol_check/metrics.csv"
    if audit_path.is_file():
        audit = pd.read_csv(audit_path).query('model == "clean" and evaluation == "all"')
        np.testing.assert_allclose(comp[["r2","RMSE"]], audit.set_index(keys).loc[comp.index,["r2","RMSE"]],
                                   rtol=1e-6, atol=1e-6)
    other = pd.read_csv(root / "figures/Fig_S17/source_data/rmse_by_model_trait.csv")
    other = other[other.group == "full"].set_index(keys)
    p = paired.set_index(keys)
    np.testing.assert_allclose(p.reduction_pct, other.loc[p.index, "reduction_pct"], atol=1e-9)
    print("Verified all 143 means and 117 paired comparisons.")


def build(out=None, csv_dir=None):
    out = Path(out) if out is not None else (HERE if PORTABLE else HERE/"figures/Fig_4")
    src = Path(csv_dir) if csv_dir else (HERE/"source_data" if PORTABLE else None)
    out.mkdir(parents=True, exist_ok=True)
    dest = out/"source_data"
    dest.mkdir(exist_ok=True)
    if src is None:
        splits = load_predictions(HERE, HERE/"qa/Fig_4")
    else:
        splits = pd.read_csv(src/"validation_splits.csv", float_precision="round_trip")
    cells, accu_df, paired = summarize(splits)
    if src is None:
        cross_check(HERE, cells, paired)
    if src is None or src.resolve() != dest.resolve():
        splits.to_csv(dest/"validation_splits.csv", index=False)
    cells.to_csv(dest/"validation_means.csv", index=False)
    display_table = accu_df.rename(index=model_names, columns=tr_names)
    display_table.to_csv(dest/"Fig_4_R2.csv", index_label="Reflectance source", float_format="%.3f")
    paired.to_csv(dest/"fusion_vs_planetscope_5m.csv", index=False)
    print("5 m comparisons with higher R²:", (paired.delta_r2 > 0).sum(), "/", len(paired))
    print("Median R² difference:", round(paired.delta_r2.median(), 5))
    print("Median RMSE reduction (%):", round(paired.reduction_pct.median(), 5))

    print("Figure directory:", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Override the output directory.")
    parser.add_argument("--csv-dir", type=Path, help="Redraw from validation_splits.csv in this folder.")
    args = parser.parse_args()
    build(args.out, args.csv_dir)
