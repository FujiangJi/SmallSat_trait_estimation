"""Source paths and the external study workspace.

SMALLSAT_ROOT is the parent directory of the imagery, reference maps and
analysis outputs. New calculations never need a copy of the source tree.
The archived output folder names allow reuse of the original intermediate data.
"""
from pathlib import Path
import os

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
VIZ = REPO / "visualization"
MODELING = CODE / "02_trait_modeling"
MAPPING = CODE / "03_spatial_mapping"
TEMPORAL = CODE / "04_temporal_sensitivity"
UNCERTAINTY = CODE / "06_reference_uncertainty"
SCALE = CODE / "08_spatial_scale"
WEIGHTING = CODE / "10_spectral_weighting"
TRAINING = WEIGHTING / "training"
PLSR = MODELING / "fit_plsr.py"

WORK = Path(os.environ.get("SMALLSAT_ROOT") or Path.home() / "shift-trait-run").expanduser().resolve()
RESULTS = WORK / "redo_experiments"
GRID = RESULTS / "6_retrain_fusion_model"
WEIGHTED = RESULTS / "14_spectral_weighting"


def output_dir(relative):
    """Create only the output directory for the requested analysis."""
    folder = RESULTS / relative
    folder.mkdir(parents=True, exist_ok=True)
    return folder
