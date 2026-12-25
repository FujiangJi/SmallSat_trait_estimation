"""Recover the Fig. 4 PLSR fits for full-scene mapping. No model is refitted.

Uses 20 calibration subsamples per split. Each member is checked against the
saved predictions before weights are made available for raster processing.
"""
import study_paths as study
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = study.output_dir('7_temporal_revision')
MODELS = HERE.parent / "5_random_modeling_clean"
CACHE = HERE / "cache/Fig_S3"
DATA = HERE / "figures/Fig_S3/source_data"
SOURCES = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
           "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
TRAITS = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
N_ITER = 20
N_SPLITS = 5


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    DATA.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((MODELS/"run_config.json").read_text())
    assert cfg["traits"] == TRAITS and cfg["n_iter"] == N_ITER and cfg["n_splits"] == N_SPLITS
    assert not cfg["stable_only"] and cfg["n_points"] == 19152
    tab = pd.read_csv(HERE.parent/"4_sample_table_clean/sample_table.csv").set_index("point_id")
    tab = tab.loc[(tab.keep_main == 1) & (tab.veg60_ok == 1)].sort_index()
    assert len(tab) == 19152 and tab.index.is_unique
    with np.load(HERE/"figures/Fig_S2/source_data/validation_pairs.npz") as z:
        assert list(z["sources"]) == SOURCES
        assert list(z["trait_labels"])[2] == "LDMC"
        expected = z["predicted"]
        expected_ref = z["reference"]
    splits = []
    for s in range(N_SPLITS):
        split = pd.read_csv(MODELS/"splits"/f"split{s}_ids.csv")
        assert split.point_id.is_unique and set(split.point_id) == set(tab.index)
        cal, val = [np.sort(split.loc[split.set == role,"point_id"].values) for role in ("cal","val")]
        assert (len(cal),len(val)) == (15321,3831)
        # The original run_job applied the same iteration seeds to every output.
        sub = [train_test_split(np.arange(len(cal)), test_size=.3, random_state=i)[0]
               for i in range(N_ITER)]
        splits.append((cal, val, sub))

    fields = [f"iteration_{i+1}" for i in range(N_ITER)]
    checks = []
    for j, source in enumerate(SOURCES):
        refcols = [("upscaled_" if source=="EMIT" else "HR_")+t for t in TRAITS]
        folder = MODELS/source
        bands = pd.read_csv(folder/"chl_area_split0_coefficients.csv", nrows=0).columns.tolist()
        assert len(bands) == (8 if source=="Planet" else 160)
        beta, offset = [], []
        for s,(cal, val, subset) in enumerate(splits):
            xcal, ycal = tab.loc[cal,bands].values, tab.loc[cal,refcols].values
            xval, yval = tab.loc[val,bands].values, tab.loc[val,refcols].values
            assert np.isfinite(xcal).all() and np.isfinite(xval).all()
            mu, sd, intercept = [], [], []
            for ids in subset:
                xx = xcal[ids]
                mx = xx.mean(axis=0)
                sigma = (xx-mx).std(axis=0, ddof=1)
                sigma[sigma == 0] = 1
                mu.append(mx)
                sd.append(sigma)
                intercept.append(ycal[ids].mean(axis=0))
            mu, sd, intercept = map(np.asarray, (mu, sd, intercept))
            split_b, split_a = [], []
            for k,t in enumerate(TRAITS):
                cf = pd.read_csv(folder/f"{t}_split{s}_coefficients.csv")
                assert list(cf.columns) == bands and len(cf)==N_ITER
                # The archived scikit-learn coefficients multiply standardized X.
                # Recover the slope and intercept on the original reflectance scale.
                b = cf.values/sd
                a = intercept[:,k] - (mu*b).sum(axis=1)
                results = pd.read_csv(folder/f"{t}_split{s}_df.csv").sort_values("point_id")
                np.testing.assert_array_equal(results.point_id, val)
                np.testing.assert_allclose(results[t], yval[:,k], rtol=1e-10, atol=1e-10)
                target = results[fields].values
                predicted = xval @ b.T + a
                err_member = np.max(np.abs(predicted-target))
                err_mean = np.max(np.abs(predicted.mean(axis=1) - results["mean"].values))
                check_y, check_p = yval[:,k], predicted.mean(axis=1)
                if t == "LWC":
                    check_y, check_p = 100.-check_y, 100.-check_p
                np.testing.assert_allclose(check_y,expected_ref[int(source=="EMIT"),s,:,k],
                                           rtol=1e-10,atol=1e-10)
                err_s2 = np.max(np.abs(check_p-expected[j,s,:,k]))
                if max(err_member,err_mean,err_s2) > 1e-5:
                    raise ValueError((source,t,s,err_member,err_mean,err_s2))
                checks.append((source,t,s,len(val),len(b),err_member,err_mean,err_s2))
                split_b.append(b.mean(axis=0))
                split_a.append(a.mean())
            beta.append(np.stack(split_b,axis=1))
            offset.append(split_a)

        # Averaging all 5 × 20 linear predictions is algebraically equivalent
        # to applying this one set of mean slopes and intercepts to the pixels.
        B, A = np.mean(beta,axis=0),np.mean(offset,axis=0)
        k = TRAITS.index("LWC")
        B[:,k] *= -1
        A[k] = 100 - A[k]
        check_points = tab[bands].values @ B + A
        np.savez(CACHE/f"{source}_weights.npz", bands=bands,traits=TRAITS,
                 slope=B,intercept=A,xy=tab[["x","y"]].values,expected=check_points)
        print("Verified",source,"max member error",max(row[5] for row in checks[-65:]),flush=True)
    verify = pd.DataFrame(checks, columns=["source","trait","split","n_val","n_members",
        "max_error_member","max_error_split_mean","max_error_Fig_S2"])
    assert len(verify)==715
    verify.to_csv(DATA/"model_verification.csv",index=False)
    print("Individual validation predictions checked:",int((verify.n_val*verify.n_members).sum()))


if __name__ == "__main__":
    prepare()
