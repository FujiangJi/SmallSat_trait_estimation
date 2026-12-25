# Fusion of EMIT hyperspectral and PlanetScope multispectral imagery enhances fine-scale characterization of plant functional traits

Fujiang Ji <sup>a</sup>, Ting Zheng <sup>a</sup>, Philip A. Townsend <sup>a</sup>, Kyle R. Kovach <sup>a</sup>, Ming Liu <sup>b</sup>, Min Chen <sup>a,*</sup>

<sup>a</sup> Department of Forest and Wildlife Ecology, University of Wisconsin-Madison, 1630 Linden Drive, Madison, WI 53706, USA<br>
<sup>b</sup> Department of Computer Sciences, University of Wisconsin-Madison, 1210 W. Dayton Street, Madison, WI 53706, USA<br>
<sup>*</sup> Corresponding author

## Summary

* We used partial least squares regression (PLSR) to estimate **13 plant functional traits** from EMIT, PlanetScope, and nine fused high-resolution hyperspectral imagery (HR-HSI) products.
* We compared April 2023 satellite estimates with April 2022 AVIRIS-NG trait maps from NASA’s SHIFT campaign. The one-year gap limits conclusions about absolute accuracy.
* **At 5 m**, all nine fused products reduced validation RMSE relative to PlanetScope for every trait. The median reduction was **8.37%**.
* **At 60 m**, fusion reduced validation RMSE relative to EMIT in **18 of 117** product–trait combinations. The 5 m maps captured variation within EMIT pixels but showed narrower trait ranges than the reference maps.
* Trait-specific spectral weighting showed small and inconsistent changes in RMSE across traits, architectures and repeated training runs.

**Research questions**

* **_(1) How does the performance of reconstructed HR-HSI in estimating plant functional traits compare with that of PlanetScope and EMIT across traits and spatial scales?_**
* **_(2) How does trait-specific spectral weighting affect trait estimation performance, and how consistent are these effects across traits, fusion architectures, and training runs?_**

## Study area

<div align="center">
  <img src="figs/study_area.jpg" alt="PlanetScope, EMIT, and AVIRIS-NG coverage, fusion training area, and field sampling plots in Santa Barbara County" width="100%">
  <p><b>Fig. 1.</b> Study area within NASA’s SHIFT campaign region in Santa Barbara County, California.</p>
</div>

## Using this repository

Start with the two notebooks in [01_data_preprocessing](src_code/01_data_preprocessing) or supply the prepared imagery. All analyses use the same source tree and a separate workspace for data and outputs.

* **To reproduce the manuscript**, follow the [study workflow](WORKFLOW.md). The [figure and table index](WORKFLOW.md#figure-and-table-index) links the final figure and table numbers to their source files.
* **To run the core PLSR example**, follow the [compact example](#compact-example). It skips the uncertainty and sensitivity analyses. You can skip this example when reproducing the full study.

The airborne reference maps were calibrated with field data. Reported errors measure agreement with those maps. Full-scene comparisons include calibration locations. Held-out validation is reported separately.

## Workflow

<div align="center">
  <img src="figs/workflows.png" alt="Workflow for fusing PlanetScope and EMIT imagery, preparing airborne reference maps, and estimating and evaluating plant traits" width="95%">
  <p><b>Fig. 2.</b> Workflow for plant functional trait estimation from PlanetScope, EMIT, and fused HR-HSI.</p>
</div>

## Repository layout

| Module | Contents |
| --- | --- |
| [01_data_preprocessing](src_code/01_data_preprocessing) | Prepare imagery and airborne reference maps. |
| [02_trait_modeling](src_code/02_trait_modeling) | Extract samples, select PLSR components and fit trait models. |
| [03_spatial_mapping](src_code/03_spatial_mapping) | Generate trait maps and check spatial agreement. |
| [04_temporal_sensitivity](src_code/04_temporal_sensitivity) | Compare annual trajectories and evaluate interannual spectral differences. |
| [05_spatial_validation](src_code/05_spatial_validation) | Compare buffered geographic validation and matched random splits. |
| [06_reference_uncertainty](src_code/06_reference_uncertainty) | Propagate reference errors through model fitting and mapping. |
| [07_geometric_coregistration](src_code/07_geometric_coregistration) | Measure and verify image displacement. |
| [08_spatial_scale](src_code/08_spatial_scale) | Refit models and compare performance on the common 60 m grid. |
| [09_mixed_pixels](src_code/09_mixed_pixels) | Evaluate the 367 visually selected pairs. |
| [10_spectral_weighting](src_code/10_spectral_weighting) | Train MSAHFNet and TFNet and compare paired runs. |
| [visualization](visualization) | Prepare figures, supplementary panels and numerical table sources. |

The numbers group related code. Some analyses require outputs from other modules. Follow [WORKFLOW.md](WORKFLOW.md) for the execution order.

## Setup

Run the Bash commands from the repository root. The original Linux environment uses Python 3.8.20. See the [environment notes](WORKFLOW.md#environment-and-working-directory) for the analysis and GPU requirements.

```bash
conda env create -n smallsat -f environment.yml
conda activate smallsat
python -m pip install rasterio==1.3.11 pyproj==3.5.0 pyogrio==0.9.0 shapely==2.0.1 fiona==1.9.1
python run.py check
python run.py --list
export SMALLSAT_ROOT="$HOME/shift-trait-run"
```

The check uses synthetic data and runs on a CPU. Set `SMALLSAT_ROOT` before starting Jupyter. See [required inputs](WORKFLOW.md#inputs) for the expected data layout. Run `python run.py --dry-run mixed` to inspect the commands for a stage.

## Datasets

* **Reference trait maps.** Download the April 20, 2022 AVIRIS-NG mosaics from [ORNL DAAC (Zheng et al., 2025)](https://doi.org/10.3334/ORNLDAAC/2453). Place the ENVI files and their headers in `2_high_resolution_trait_maps/1_HR_trait_maps/`.
* **Satellite and fused imagery.** Supply EMIT and PlanetScope reflectance for April 22, 2023 and the nine reconstructed cubes. Notebook 01 documents the alternative reconstruction step for users with the corresponding checkpoints. PlanetScope access depends on the data provider's license.
* **Geometry and sampling.** The [input list](WORKFLOW.md#inputs) covers the ordered candidate locations, the five example cells, the mixed-cell polygons and the paired 5 m points.
* **Estimated trait maps.** [Derived map collection](https://huggingface.co/datasets/FujiangJi/SHIFT-Plant_functional_traits_spaceborne-derived). Access depends on the dataset settings. Derived maps alone cannot reproduce the regression fits.
* **Code and data scope.** The repository contains code, environment descriptions and two overview illustrations. It excludes the study data, proprietary imagery, field coordinates, Earth Engine credentials and trained weights.

## Compact example

This example uses the original scripts 01–08, grouped by analysis. Its outputs in `$SMALLSAT_ROOT/primary_results` are independent of the full study's intermediate tables. Set `SMALLSAT_OUTPUT` to change the example output directory.

### Prepare the inputs

* [01_imagery_processing.ipynb](src_code/01_data_preprocessing/01_imagery_processing.ipynb) clips and resamples the satellite imagery and applies the nine pretrained fusion models. The notebook reuses existing GeoTIFFs. The original fusion model training code is available in [SmallSat_hyperspectral_reconstruction](https://github.com/FujiangJi/SmallSat_hyperspectral_reconstruction).

* [02_reference_trait_processing.ipynb](src_code/01_data_preprocessing/02_reference_trait_processing.ipynb) clips the 5 m SHIFT reference maps, applies the vegetation mask, and prepares the original 60 m reference maps for EMIT.
* [03_extract_training_samples.py](src_code/02_trait_modeling/03_extract_training_samples.py) extracts reflectance and reference values at the same locations for all products and traits. The study retained 19,152 of 21,209 candidate locations. The script saves `sites.csv` and `samples.npz` in `$SMALLSAT_OUTPUT`.

### Fit models and map traits

* [04_PLSR_modeling.py](src_code/02_trait_modeling/04_PLSR_modeling.py) evaluates PlanetScope and the nine fused products at 5 m and EMIT at 60 m using five shared random splits with 80% of locations for calibration and 20% for validation (Figs. 4a and S2).
* [05_PLSR_modeling_60m.py](src_code/08_spatial_scale/05_PLSR_modeling_60m.py) averages 5 m **reflectance** within each native EMIT cell and refits all 11 products using the same 60 m reference values and splits (Fig. 4b).
* [06_generate_trait_maps.py](src_code/03_spatial_mapping/06_generate_trait_maps.py) applies the models from script 04 to generate 143 GeoTIFF trait maps in `maps/`, one for each product and trait (Fig. S3).
* [07_spatial_trait_analysis.py](src_code/03_spatial_mapping/07_spatial_trait_analysis.py) averages 5 m **trait estimates** over shared valid subpixels for the 60 m map comparison (Fig. 5). It also compares 144 paired 5 m values within each of five selected EMIT pixels (Figs. 6–8). These map comparisons include calibration locations.
* [08_sparse_vegetation_modeling.py](src_code/09_mixed_pixels/08_sparse_vegetation_modeling.py) fits and evaluates models for a separate sample of 367 mixed EMIT pixels, each paired with one vegetation-dominated 5 m subpixel (Fig. 9).

```bash
python run.py quick-samples
python run.py quick-fit
python run.py quick-scale
python run.py quick-maps
python run.py quick-mixed
```

The last command can run independently once the imagery, reference maps and paired GIS layers are available. The other commands require the corresponding inputs and preceding fits.

## Reference

If you use this code in your research, please cite our manuscript.

```text
Ji, F., Zheng, T., Townsend, P. A., Kovach, K. R., Liu, M., & Chen, M.
Fusion of EMIT hyperspectral and PlanetScope multispectral imagery enhances
fine-scale characterization of plant functional traits. Manuscript.
```

## Contact

```text
fujiang.ji@wisc.edu
min.chen@wisc.edu
```

## Credits

* NASA supported this study through the Commercial Smallsat Data Scientific Analysis (CSDSA) program under grant 80NSSC24K0054.
* We thank the NetLab group in the Department of Computer Sciences at the University of Wisconsin-Madison for high-performance computing support.
