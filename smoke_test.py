"""Small CPU tests of the public code. No imagery or GPU required."""
from pathlib import Path
import importlib
import json
import sys

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parent
CODE = REPO / 'src_code'
sys.path[:0] = [str(CODE), str(CODE/'02_trait_modeling'), str(CODE/'10_spectral_weighting')]
model = importlib.import_module('04_PLSR_modeling')
data = importlib.import_module('03_extract_training_samples')
from run_weighting import grid, NEW
from run import STAGES


def main():
    for stage, files in STAGES.items():
        assert files and all(path.is_file() for path in files), stage
    notebooks = sorted((CODE / '01_data_preprocessing').glob('*.ipynb'))
    assert len(notebooks) == 2
    for file in notebooks:
        cells = json.loads(file.read_text())['cells']
        for cell in cells:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), str(file), 'exec')
    for folder in [CODE, REPO/'visualization']:
        for source in folder.rglob('*.py'):
            compile(source.read_text(), str(source), 'exec')
    assert len(data.SOURCES) == 11 and len(data.TRAITS) == 13
    assert data.KEEP.sum() == 160
    assert data.rio.crs.CRS.from_epsg(32611).to_epsg() == 32611
    assert len(set(tag for tag, _ in grid())) == 317
    assert len(set(job['tag'] for job in NEW)) == 96
    assert len(set(tag for tag, _ in grid()) & set(job['tag'] for job in NEW)) == 0
    cal, val = model.split_indices(19152, 0)
    assert (len(cal), len(val)) == (15321, 3831)
    assert len(np.intersect1d(cal, val)) == 0
    rng = np.random.default_rng(2023)
    x = rng.normal(size=(140, 8))
    y = x @ rng.normal(size=(8, 2)) + rng.normal(size=(140, 2)) * .4
    cal, val = model.split_indices(len(x), 2)
    beta, k, _ = model.fit_split(x, y, cal, 2)
    pred = x[val] @ beta[:-1] + beta[-1]
    for i in range(y.shape[1]):
        p = []
        for seed in range(20):
            take, _ = train_test_split(cal, test_size=.3, random_state=seed)
            reg = PLSRegression(n_components=int(k[i])).fit(x[take], y[take, i])
            p.append(reg.predict(x[val]).ravel())
        np.testing.assert_allclose(pred[:, i], np.mean(p, axis=0), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(model.metrics(y[:, 0], y[:, 0])['R2'], 1)
    print(f'{len(STAGES)} stage paths, source syntax, split sizes, bands, PLSR predictions and run counts passed.')


if __name__ == '__main__':
    main()
