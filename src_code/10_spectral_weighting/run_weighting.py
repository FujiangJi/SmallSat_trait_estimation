"""Run the spectral weighting experiments one stage at a time.

Use the same working tree for all stages. Only grid and extend train networks.
Dry runs print commands without running the experiments.
"""
import study_paths as study
from pathlib import Path
import argparse
import itertools
import subprocess
import sys

RD = study.RESULTS
GRID = study.GRID
SRC = study.TRAINING
sys.path.insert(0, str(SRC))
from design import NEW, TRAITS, safe, train_ok, pls_ok


def grid():
    for seed in range(5):
        yield f'baseline_s{seed}', ['--variant', 'baseline', '--seed', str(seed)]
    for seed, ratio, n, window, trait in itertools.product(
            range(3), (3, 10), (10, 5), (20, 10), TRAITS):
        tag = f'guided_n{n}_w{window}_r{ratio}_{safe(trait)}_s{seed}'
        yield tag, ['--variant', 'guided', '--seed', str(seed), '--n-bands', str(n),
                    '--window', str(window), '--ratio', str(ratio), '--traits', trait]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['grid', 'grid-plsr', 'contrasts', 'extend',
                                         'extend-plsr', 'summarize', 'plot'])
    parser.add_argument('--workers', type=int, default=4, help='Workers for grid-plsr')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    def run(script, *params):
        if not script.is_file():
            raise FileNotFoundError(script)
        cmd = [sys.executable, '-u', str(script)] + list(map(str, params))
        print(' '.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=script.parent, check=True)

    if args.stage == 'grid':
        for tag, options in grid():
            if ((GRID / '2_saved_models' / tag / 'run_summary.json').is_file()
                    and (GRID / '4_point_samples' / (tag + '_reflectance.csv')).is_file()):
                continue
            run(SRC / 'run_grid.py', *options, '--no-tif')
    elif args.stage == 'grid-plsr':
        names = [f'BASELINE_S{i}' for i in range(5)]
        companions = []
        for name in names:
            file = GRID / '4_point_samples' / (name.lower() + '_reflectance.csv')
            companions.extend(['--companion', name + '=' + str(file)])
        run(study.PLSR,
            '--sources', ','.join(names), '--workers', args.workers,
            '--out', RD / '5_random_modeling_clean_fusion_baseline', *companions)
        run(study.WEIGHTING / 'evaluate_grid.py', '--only-complete', '--workers', args.workers)
    elif args.stage == 'contrasts':
        for name in ('audit_predictions', 'audit_training', 'check_figure3',
                     'paired_contrasts', 'conditional_blocks'):
            run(study.WEIGHTING / 'diagnostics' / (name + '.py'))
        run(SRC / 'design.py')
    elif args.stage in ('extend', 'extend-plsr'):
        for job in NEW:
            if args.stage == 'extend' and not train_ok(job):
                run(SRC / 'run_paired.py', job['tag'])
            elif args.stage == 'extend-plsr' and not pls_ok(job):
                run(SRC / 'evaluate_plsr.py', job['tag'])
    elif args.stage == 'summarize':
        run(SRC / 'summarize.py')
        run(study.VIZ / 'main_figures/prepare_fig_3_10_s19.py')
    elif args.stage == 'plot':
        run(study.VIZ / 'main_figures/fig_3_10_s19.py')


if __name__ == '__main__':
    main()
