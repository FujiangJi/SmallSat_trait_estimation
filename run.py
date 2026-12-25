"""Run one analysis stage from any directory. No study files are changed by --list or --dry-run."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


REPO = Path(__file__).resolve().parent
CODE = REPO / "src_code"
MAIN = REPO / "visualization" / "main_figures"
SUPP = MAIN.parent / "supplementary_figures"
MODELS = CODE / "02_trait_modeling"
MAPS = CODE / "03_spatial_mapping"
TIME = CODE / "04_temporal_sensitivity"
SPACE = CODE / "05_spatial_validation"
ERROR = CODE / "06_reference_uncertainty"
FORMAL = ERROR / "formal"
SCENE = ERROR / "spatial_maps"
REG = CODE / "07_geometric_coregistration"
SCALE = CODE / "08_spatial_scale"
MIXED = CODE / "09_mixed_pixels"
WEIGHT = CODE / "10_spectral_weighting"


def scripts(folder, *names):
    return tuple(folder / (name + ".py") for name in names)


# Each stage runs in the Python environment of the caller. Keep CUDA stages explicit.
STAGES = {
    "check": scripts(REPO, "smoke_test"),
    "study-area": scripts(MAIN, "fig_1"),
    "registration": scripts(REG, "measure", "verify"),
    "download-hls": scripts(TIME, "1_temporal_comparison"),
    "download-s2": scripts(TIME, "1_temporal_comparison_S2"),
    "seasonal": scripts(TIME, "2_hls_year_comparison"),
    "change": scripts(TIME, "3_interannual_change_score"),
    "samples": scripts(MODELS, "build_sample_table"),
    "fit": scripts(MODELS, "fit_plsr"),
    "matched": scripts(TIME, "01_matched_training"),
    "temporal": scripts(TIME, "02_dates", "03_traits", "04_blocks"),
    # The Fig. 4 cross-check uses the per-trait RMSE exported by Fig. S17.
    "temporal-figures": (scripts(SUPP, "fig_s1", "fig_s17")
                         + scripts(MAIN, "prepare_fig_4")
                         + scripts(SUPP, "prepare_tables_s2_s5", "fig_s2")),
    "recover": scripts(MAPS, "recover_fig_s3_models"),
    "maps": scripts(MAPS, "apply_fig_s3_models"),
    "map-figures": (scripts(MAPS, "check_fig_s3_ranges")
                    + scripts(SUPP, "prepare_fig_s3_panels", "fig_s3", "prepare_fig_s4",
                              "fig_s4", "prepare_tables_s3_s4")
                    + scripts(MAIN, "prepare_fig_5_s5", "fig_5_s5", "prepare_fig_maps",
                              "prepare_map_layout", "fig_6_8_s6_s15")),
    "map-checks": scripts(MAPS, "check_maps"),
    "protocol": scripts(MODELS, "audit_pls"),
    "spatial": scripts(SPACE, "spatial_fit", "spatial_score", "verify"),
    "scale": scripts(SCALE, "prepare", "fit", "metrics", "intervals"),
    "fig-4": scripts(MAIN, "fig_4"),
    "mixed": scripts(MIXED, "prepare", "model", "summary", "verify") + scripts(MAIN, "prepare_fig_9_s16"),
    "fig-9": scripts(MAIN, "fig_9_s16"),
    "reference": scripts(ERROR, "01_characterize", "02_draw_pilot", "03_fit_pilot")
                 + scripts(FORMAL, "formal_inputs"),
    "simulate": scripts(FORMAL, "fit_formal"),
    "simulate-subsets": scripts(FORMAL, "extension"),
    "simulate-spatial": scripts(FORMAL, "spatial_check"),
    "reference-results": scripts(FORMAL, "verify_formal", "verify_spatial", "summarize")
                         + scripts(SUPP, "fig_s18"),
    "geometry": scripts(SCENE, "project"),
    "spectra": scripts(SCENE, "prepare"),
    "basis": scripts(SCENE, "replay", "weights"),
    "propagate": scripts(SCENE, "mapping"),
    "finish-maps": scripts(SCENE, "finish"),
    "map-uncertainty": scripts(SCENE, "summaries", "overall", "regional", "where",
                               "local_points", "audit_maps", "validate"),
    "weighting": scripts(WEIGHT, "run_weighting"),
    "fidelity": scripts(WEIGHT / "spectral_fidelity", "audit_bands", "rebuild_pairs",
                        "check_forward", "summarize_pairs", "check_results"),
    "tables": scripts(MAIN.parent, "collect_tables"),
    # The compact example uses the same notebooks and separate, smaller outputs.
    "quick-samples": scripts(MODELS, "03_extract_training_samples"),
    "quick-fit": scripts(MODELS, "04_PLSR_modeling"),
    "quick-scale": scripts(SCALE, "05_PLSR_modeling_60m"),
    "quick-maps": scripts(MAPS, "06_generate_trait_maps", "07_spatial_trait_analysis"),
    "quick-mixed": scripts(MIXED, "08_sparse_vegetation_modeling"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List the scripts in each stage.")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without running them.")
    parser.add_argument("stage", nargs="?", choices=STAGES)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Options for a single-script stage.")
    args = parser.parse_args()
    if args.list or not args.stage:
        for name, steps in STAGES.items():
            print(f"{name:20} " + ", ".join(str(p.relative_to(REPO)) for p in steps))
        return
    steps = STAGES[args.stage]
    # Forward a trailing dry run to the weighting scheduler for per-seed commands.
    if "--dry-run" in args.options and args.stage != "weighting":
        args.options.remove("--dry-run")
        args.dry_run = True
    if "-h" in args.options or "--help" in args.options:
        print("\n".join(str(p.relative_to(REPO)) for p in steps))
        print("See WORKFLOW.md for inputs and options.")
        return
    if len(steps) > 1 and args.options:
        parser.error("Pass extra arguments only to a single-script stage.")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(CODE), env.get("PYTHONPATH"))))
    for var in ("SMALLSAT_ROOT", "SMALLSAT_OUTPUT"):
        if env.get(var):
            env[var] = str(Path(env[var]).expanduser().resolve())
    for path in steps:
        if not path.is_file():
            raise FileNotFoundError(path)
        cmd = [sys.executable, str(path), *args.options]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            result = subprocess.run(cmd, env=env)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

