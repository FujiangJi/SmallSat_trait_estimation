# Reproducing the manuscript

[Overview](README.md) · [Inputs](#inputs) · [Reference uncertainty](#reference-uncertainty) · [Spectral weighting](#spectral-weighting) · [Figure and table index](#figure-and-table-index)

Start from the two notebooks or their prepared outputs. The full study uses one sample table, shared split IDs and saved predictions. The compact example in the README is optional. Its `samples.npz` is a different format.

## Environment and working directory

The numerical checks in these scripts use the original SHIFT study extent, band order, sampling locations, masks and split identifiers. Some check counts or values specific to this study. Keep Python assertions enabled. For a different area, replace those checks with appropriate tests of the new inputs.

* **PLSR environment**. Use the Linux environment in [environment.yml](environment.yml) with the extra packages listed in the [main README](README.md#setup). It targets Python 3.8, NumPy 1.24.4, pandas 2.0.3 and scikit-learn 1.3.2. Use it for the original model fits, especially the coefficient files used by `recover_fig_s3_models.py`. That script expects coefficients on standardized predictors. The model recovery step checks every held-out prediction. Training also requires PyTorch with CUDA. The retraining runs used PyTorch 2.2.0 with CUDA 11.8. The original notebook environment lists PyTorch 2.4.1.
* **Analysis environment**. [environment-analysis.yml](environment-analysis.yml) lists the separate Python 3.10 environment for spatial analyses, figures and summaries. Install it with `conda env create -f environment-analysis.yml` from the repository root. Use `conda run -n smallsat-analysis python` to run its scripts, or activate the environment.
* **GPU simulations**. The formal uncertainty fits and full-scene propagation also need a CUDA-enabled PyTorch environment, the analysis libraries, a C++ compiler and the CUDA toolkit. The simulation runs used Python 3.12 and PyTorch 2.11.0 with CUDA 12.8. The training and simulation environments are separate.

Run all commands from the repository root, including after switching environments. The launcher [run.py](run.py) supplies the project import path, starts each script in its own process and stops at the first error. Use `python run.py --list` to locate scripts. Use `python run.py --dry-run temporal-figures` to see their order. For direct execution without the launcher, run `export PYTHONPATH="$PWD/src_code${PYTHONPATH:+:$PYTHONPATH}"` in Bash first.

Use a fresh data workspace outside the Git checkout. Some steps reuse existing results. Keep the original archive separate. Leave the variables in effect across environment switches.

```bash
export SMALLSAT_ROOT="$HOME/shift-trait-run"
export R="$SMALLSAT_ROOT/redo_experiments"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GDAL_PAM_ENABLED=NO
mkdir -p "$R"
python run.py check
```

[study_paths.py](src_code/study_paths.py) separates source paths from the workspace. The default workspace is `$HOME/shift-trait-run`. The subdirectory `redo_experiments` preserves the original intermediate file layout. All paths in the input table are relative to `SMALLSAT_ROOT`.

## Inputs

| Path relative to `SMALLSAT_ROOT` | Inputs and use |
| --- | --- |
| `1_imagery_data/` | April 22, 2023 EMIT and PlanetScope reflectance. Notebook 01 produces `EMIT_L2A_RFL_20230422_clipped_resampled.tif`, `PlanetScope_RFL_20230422_clipped_resampled.tif` and nine images in `1_fused_imagery/`. Preserve the original wavelength descriptions and grids. |
| `3_fusion_models/` | Checkpoints named `<architecture>/<architecture>_full_spectrum.pth` for notebook 01 if you need to reconstruct the nine inputs. The input reader uses Fusion3 for MSHFNet and Fusion5 for MSAHFNet. |
| `1_imagery_data/shp/` | Clip boundary `1_clip.shp`, training polygon `2_whole_training_shp.shp` and the study-area layers listed in [plot_fig_1.py](visualization/main_figures/fig_1.py). Fig. 1 also requests map tiles and Natural Earth features. |
| `1_imagery_data/SHIFT_RFL_20220420_vnir*.tif` | Original, reprojected and clipped airborne VNIR rasters used in the registration analysis and checks. |
| `2_high_resolution_trait_maps/` | Two-band reference rasters from notebook 02 in `3_clipped_trait_maps/` and the original coarse references in `4_upscaling_trait_maps/`. Preserve the uncertainty band. |
| `2_high_resolution_trait_maps/5_extract_training_samples/` | Ordered candidate points `2_extracted_points_filter.shp` with vegetation fraction in field `Z`. For mixed pixels, use `0_sparse_vagetated_area/2_selected_EMIT_points.shp` and `0_sparse_vagetated_area/2_selected_HR_points.shp`. The directory spelling matches the original inputs. Supply shapefile sidecars. |
| `9_trait_maps_analysis/` | Five EMIT centers in `EMIT_trait_points_final.csv` with `X,Y,id` and the corresponding `0_selected_points/points_final.shp`. |
| `redo_experiments/1_Temporal_mismatch/` | One study polygon in `research_area/` for Earth Engine (the study used `0_for_plotting_study_area_figure.shp`), or precomputed dated index GeoTIFFs in `HLS_timeseries/indices/` and `S2_timeseries/indices/`. |
| `redo_experiments/6_retrain_fusion_model/data/` | The original aligned training, testing and validation tiles. The filenames and raster order are in [data_extraction.py](src_code/10_spectral_weighting/training/data_extraction.py). The spatial analysis uses their georeferenced extents. |
| `0_shift_hr_traits_paras/` | Field model summary CSV renamed `field_model_summary.csv` for [01_characterize.py](src_code/06_reference_uncertainty/01_characterize.py). Keep trait keys and train/test metrics, including SD columns. The original coefficient JSONs in `SHIFT_PLSR_raw_coef/` provide per-model coefficients, wavelength grids, transformations and output limits. |

This is a source-code release. It excludes licensed imagery, field observations, sampling coordinates, intermediate tables, coefficients, model checkpoints, and Earth Engine credentials. The airborne trait maps are input products. Their original field-to-airborne calibration is outside these scripts. Access to the study-specific inputs is required for exact replication.

## Time series and model fitting

Prepare imagery with [notebook 01](src_code/01_data_preprocessing/01_imagery_processing.ipynb) and the reference rasters with [notebook 02](src_code/01_data_preprocessing/02_reference_trait_processing.ipynb). Use the PLSR environment. For the optional Earth Engine downloads, set `EE_PROJECT` to your own project and authenticate. Skip the downloads if the dated HLS and Sentinel-2 index rasters are already available.

```bash
python run.py download-hls --project "$EE_PROJECT" --authenticate
python run.py download-s2 --project "$EE_PROJECT"
```

Create both sets of interannual change scores before building the study sample table. HLS includes Sentinel-2 observations. A separate Sentinel-2 processing stream supplies an additional sensitivity check.

```bash
python run.py seasonal
python run.py seasonal --idx-dir "$R/1_Temporal_mismatch/S2_timeseries/indices" \
  --prefix S2_indices_ --label Sentinel-2 --out "$R/1_Temporal_mismatch/2_year_comparison_S2"
python run.py change --source hls --indices NDVI,NDMI,DMCI --tag 3idx
python run.py change --source s2
python run.py samples
python run.py fit --workers 4
python run.py fit --stable-only --workers 4
python run.py matched
```

The full and low-change samples contain 19,152 and 6,844 locations. The same five splits are shared across products within each sample. `EMIT_5m` is an additional diagnostic using 5 m target values. The main EMIT evaluation uses 60 m reference values. The matched-resolution refits use the native EMIT grid. The primary 5 m comparison pairs each fused product with PlanetScope. In the source identifiers, `LWC_area` gives LWC and `LWC` gives water as a fresh-mass percentage. LDMC is 100 minus that percentage. The spectral reconstruction model uses 162 bands and downstream PLSR uses 160.

## Temporal sensitivity, mapping and spatial validation

Switch to the analysis environment. The first command summarizes dates, validation subsets and spatial block intervals. The second creates Figs. S1 and S17, checks the Fig. 4a summaries against the per-trait RMSE in Fig. S17, prepares Tables S2 and S5 and renders Fig. S2. Fig. S2 exports the validation pairs required by the next step.

```bash
conda activate smallsat-analysis
python run.py temporal
python run.py temporal-figures
```

Recover the 100 fits per product and trait in the PLSR environment. This step checks the reconstructed predictions against the stored validation rows. Then return to the analysis environment for full-scene processing. The maps need substantial memory and disk space.

```bash
conda run -n smallsat python run.py recover
python run.py maps --workers 2
python run.py map-figures
python run.py map-checks
```

The optional `map-checks` step writes `within_pixel_agreement.csv` and `full_map_ranges.csv` in `$R/7_temporal_revision/tables/map_checks`. It compares 144 paired subpixels within each fully covered EMIT cell and measures sensitivity to restricting the reference range to the central 99%. This restriction applies only to the map diagnostics.

Keep the analysis environment active. The protocol check creates calibration files used by both the spatial verification and the common-grid comparison. Fig. 4b aggregates reflectance and refits the models at 60 m. Fig. 5 aggregates the 5 m predictions over common valid pixels.

```bash
CHECK_JOBS=4 python run.py protocol
SPATIAL_JOBS=4 python run.py spatial
python run.py scale
python run.py fig-4
```

## Registration and mixed pixels

These analyses can run independently once their imagery and GIS inputs are available. Registration measures displacement without revising the imagery. The mixed-pixel analysis pairs a 5 m vegetation location with its 60 m EMIT footprint and uses identical splits across sources. Run this analysis before propagating reference errors through the mixed-pixel models. The optional `study-area` stage requests map tiles and Natural Earth features for Fig. 1.

```bash
python run.py study-area
python run.py registration
python run.py mixed
python run.py fig-9 --only 9 S16
```

## Reference uncertainty

Run after the temporal, spatial, mapping and mixed-pixel steps. Set `GPU_PYTHON` to the Python executable in the CUDA simulation environment. The first stage prepares the baseline, pilot estimates and simulated inputs. The formal workflow uses 500 draws per scenario. The scenarios represent assumed errors. Their intervals cannot measure error against simultaneous field observations.

```bash
python run.py reference
"$GPU_PYTHON" run.py simulate
"$GPU_PYTHON" run.py simulate --sources EMIT
"$GPU_PYTHON" run.py simulate-subsets bound_S3 spatial_main matched_random low_change mixed
"$GPU_PYTHON" run.py simulate-spatial
python run.py reference-results
```

The full-scene experiment is computationally intensive. The original spectral caches alone needed roughly 210 GiB of scratch space. Keep the simulation inputs and completed parts until the checks are finished. Choose a CUDA architecture for your GPU. The example uses the study hardware setting. The default `prepare.py` reader works through Rasterio. For the original uncompressed row-strip GeoTIFFs, an optional optimized reader is included in `scan.py` and `gather.cpp`.

```bash
python run.py geometry
python run.py spectra reference spectra
export CACHE_ALL=1
WORKERS=4 python run.py basis
nvcc -O3 -arch=sm_89 -Xcompiler -fPIC --shared \
  -o "$R/10_reference_uncertainty/spatial_maps/cache/map.so" \
  src_code/06_reference_uncertainty/spatial_maps/map.cu
"$GPU_PYTHON" run.py propagate --sources 0 1 7 2 3 4 --traits 4 5 6 7 8 9 10 11 12
USE_RAM=0 "$GPU_PYTHON" run.py finish-maps
python run.py map-uncertainty
```

## Spectral weighting

Use the calibrated sample table, the five shared split files, the original fusion tiles, the full-scene inputs and the airborne PLSR coefficient files. [run_weighting.py](src_code/10_spectral_weighting/run_weighting.py) schedules one training job at a time. Use `python run.py weighting grid --dry-run` to inspect the individual training commands. No stage runs automatically during installation.

1. Use the CUDA training environment for `grid`. It creates five unweighted MSAHFNet runs and 312 trait-specific runs covering 13 traits, eight configurations and seeds 0–2.
2. Use the PLSR environment for `grid-plsr`, then the analysis environment for `contrasts`. The sensitivity analysis uses seeds 0–2 for both sides of each comparison.
3. Switch back to the CUDA training environment for `extend`. The five-seed primary comparison reuses 44 runs and adds 26 MSAHFNet and 70 TFNet runs. This yields 140 runs for the primary setting. The shared baseline is trained once per architecture and seed.
4. Use the PLSR environment for `extend-plsr`. Run `summarize` and `plot` in the analysis environment. Summaries use paired seed comparisons, exact sign flips, Holm adjustments and spatial block resampling.

The training stages share [network implementations](src_code/10_spectral_weighting/training/models), [inference](src_code/10_spectral_weighting/training/infer.py), [training](src_code/10_spectral_weighting/training/train.py), and [downstream PLSR](src_code/02_trait_modeling/fit_plsr.py). The grid stage writes held-out image tiles. The additional paired runs save tile metrics and check the device-based validation against the original evaluation at the first weighted epoch.

```bash
# Set TRAIN_PYTHON to the Python executable in the training environment.
"$TRAIN_PYTHON" run.py weighting grid
conda run -n smallsat python run.py weighting grid-plsr --workers 4
python run.py weighting contrasts
"$TRAIN_PYTHON" run.py weighting extend
conda run -n smallsat python run.py weighting extend-plsr
python run.py weighting summarize
python run.py weighting plot
```

After the main, map, spatial and common-grid analyses, the optional `python run.py fidelity` command examines spectral fidelity and trait agreement on the held-out fusion test tile. It uses the imagery and existing predictions.

```bash
python run.py fidelity
```

## Figure and table index

After the analyses run `python run.py tables` to collect 25 numerical source files for Tables S1–S10 in `$SMALLSAT_ROOT/table_sources`. Use `python run.py tables --tables 1 2 5` to collect a subset. The CSVs retain additional precision and contrasts. The source directories retain their original table identifiers. The [collector](visualization/collect_tables.py) maps the original S3 and S4 source files to Tables S2 and S5, and the original S1 and S2 files to Tables S3 and S4.

```bash
python run.py tables
```

| Output | Stages | Source |
| --- | --- | --- |
| Fig. 1 and Fig. 2 | `study-area` and the workflow diagram | [Fig. 1](visualization/main_figures/fig_1.py) and [Fig. 2](figs/workflows.png) |
| Figs. 3, 10 and S19, Table S10 | `weighting summarize`, `weighting plot` | [Prepare](visualization/main_figures/prepare_fig_3_10_s19.py) and [plot](visualization/main_figures/fig_3_10_s19.py) |
| Fig. 4 and Table S6 | `temporal-figures`, `protocol`, `scale`, `fig-4` | [Original resolutions](visualization/main_figures/prepare_fig_4.py), [common grid](src_code/08_spatial_scale) and [plot](visualization/main_figures/fig_4.py) |
| Figs. 5 and S5 | `map-figures` | [Map comparison](visualization/main_figures/fig_5_s5.py) |
| Figs. 6–8 and S6–S15 | `map-figures` | [Five example cells](visualization/main_figures/fig_6_8_s6_s15.py) |
| Figs. 9 and S16 | `mixed`, `fig-9` | [Mixed pixels](visualization/main_figures/fig_9_s16.py) |
| Figs. S1 and S17, Tables S2 and S5 | `temporal`, `temporal-figures` | [Fig. S1](visualization/supplementary_figures/fig_s1.py), [Fig. S17](visualization/supplementary_figures/fig_s17.py) and [tables](visualization/supplementary_figures/prepare_tables_s2_s5.py) |
| Fig. S2 | `temporal-figures` | [Validation pairs](visualization/supplementary_figures/fig_s2.py) |
| Figs. S3 and S4, Tables S3 and S4 | `recover`, `maps`, `map-figures` | [Fig. S3](visualization/supplementary_figures/fig_s3.py), [Fig. S4](visualization/supplementary_figures/fig_s4.py) and [tables](visualization/supplementary_figures/prepare_tables_s3_s4.py) |
| Table S1 | `registration` | [Co-registration](src_code/07_geometric_coregistration) |
| Table S7 | `protocol`, `spatial` | [Spatial validation](src_code/05_spatial_validation) |
| Fig. S18 and Tables S8–S9 | `reference-results`, `map-uncertainty` | [Fig. S18](visualization/supplementary_figures/fig_s18.py) and [reference uncertainty](src_code/06_reference_uncertainty) |

Several scripts produce both main and supplementary panels from the same data. These shared scripts are in `visualization/main_figures`. Standalone supplementary scripts are in `visualization/supplementary_figures`.
