"""Internal checks on native predictions in Fig. S3. No values are filtered.

Count negative estimates for each trait. Also count values above 100% for
traits reported in percent. This is a limited diagnostic, not a complete
biophysical quality screen. It has no effect on validation or map colors.
"""
import study_paths as study
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import rasterio as rio

HERE=study.output_dir('7_temporal_revision')
MAPS=HERE/"maps/Fig_S3"
DATA=HERE/"figures/Fig_S3/source_data"
CHECKS=HERE/"qa/Fig_S3"


def check(folder):
    records=[]
    for row in pd.read_csv(folder/"map_checks.csv").itertuples():
        with rio.open(folder/f"{row.label}.tif") as src:
            a=src.read(1)
        finite=np.isfinite(a)
        assert int(finite.sum())==row.mapped_n
        below=finite & (a<0)
        high=finite & (a>100) if row.label in ("LDMC","Carbon") else np.zeros_like(below)
        assert below.sum()==row.negative_n
        flag=below|high
        records.append([row.source,row.label,row.pixel_m,row.mapped_n,int(below.sum()),
                        int(high.sum()) if row.label in ("LDMC","Carbon") else None,
                        int(flag.sum()),100*flag.sum()/row.mapped_n,row.min,row.max])
    frame=pd.DataFrame(records,columns=["source","trait","m","n_mapped","n_negative",
        "n_above_100_if_percent","n_flagged","flagged_pct","minimum","maximum"])
    frame["n_above_100_if_percent"]=frame.n_above_100_if_percent.astype("Int64")
    path=CHECKS/f"limits_{folder.name}.csv"
    frame.to_csv(path,index=False)
    print("Checked",folder.name,"max flagged %",round(frame.flagged_pct.max(),4),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+")
    args=p.parse_args()
    CHECKS.mkdir(exist_ok=True,parents=True)
    checked=[f.parent for f in MAPS.glob("*/map_checks.csv")]
    for folder in sorted(checked):
        if args.sources and folder.name not in args.sources:
            continue
        result=CHECKS/f"limits_{folder.name}.csv"
        if not result.exists() or result.stat().st_mtime < (folder/"map_checks.csv").stat().st_mtime:
            check(folder)
    checks=[CHECKS/f"limits_{f.name}.csv" for f in checked]
    if len(checks)==11 and all(p.exists() for p in checks):
        order=pd.read_csv(DATA/"map_verification.csv")[["source","label"]].rename(columns={"label":"trait"})
        report=pd.concat([pd.read_csv(p) for p in checks],ignore_index=True)
        report=order.merge(report,on=["source","trait"],validate="one_to_one")
        assert len(report)==143
        report["n_above_100_if_percent"]=report.n_above_100_if_percent.astype("Int64")
        report.to_csv(DATA/"prediction_range_checks.csv",index=False)
        print(report.nlargest(5,"flagged_pct").round(5).to_string(index=False))
