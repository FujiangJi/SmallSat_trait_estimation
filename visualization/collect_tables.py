"""Collect source CSVs by the final supplementary table numbers, without changing results."""
import study_paths as study
from pathlib import Path
import argparse
import shutil

HERE = study.WORK
T = '7_temporal_revision/tables/'
DATES = T + 'Tables_S3_S4/source_data/'
PIXELS = T + 'Tables_S1_S2/source_data/'
SCALE = '12_spatial_scale/source_data/'
SPATIAL = '9_spatial_independence/'
UNC = '10_reference_uncertainty/'
ROWS = {
    1: {'displacement': '11_geometric_coregistration/summary.csv'},
    2: {k: DATES + 'S3' + k + '.csv' for k in 'abc'},
    3: {'below_20_pct': PIXELS + 'Table_S1.csv'},
    4: {'below_30_pct': PIXELS + 'Table_S2.csv'},
    5: {k: DATES + 'S4' + k + '.csv' for k in 'ab'},
    6: {k: SCALE + k + '.csv' for k in ['block_intervals', 'reference_variance',
                                        'scale_fixed', 'scale_refit']},
    7: {k: SPATIAL + k + '.csv' for k in ['summary', 'by_trait', 'by_region', 'by_pair']},
    8: {k: UNC + 'formal/results/' + k + '.csv' for k in
        ['overall', 'by_trait', 'spatial_diagnostic']},
    9: {k: UNC + 'spatial_maps/results/' + k + '.csv' for k in ['overall', 'rank_by_trait']},
    10: {k: '14_spectral_weighting/part5_figures_tables/source_data/TableS10_' + k + '.csv'
         for k in ['traits', 'medians', 'seeds']},
}
ROWS[8]['scales'] = UNC + 'formal/checks/scale_5m.csv'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables', type=int, nargs='+', choices=sorted(ROWS), default=sorted(ROWS))
    args = p.parse_args()
    inputs = [(study.RESULTS / path, f'Table_S{i}_{label}.csv')
              for i in args.tables for label, path in ROWS[i].items()]
    missing = [str(path) for path, _ in inputs if not path.is_file()]
    if missing:
        p.error('Run the corresponding analysis first. Missing inputs\n' + '\n'.join(missing))
    out = HERE / 'table_sources'
    out.mkdir(exist_ok=True)
    for file, name in inputs:
        shutil.copyfile(file, out / name)
    print(f'Collected {len(inputs)} source tables in {out}')


if __name__ == '__main__':
    main()
