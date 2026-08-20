# Experimental area-conserving snow downscaling

This folder is an independent alternative to the repository's existing workflow.
It does not import or modify the original reconstruction scripts.

## What is different

The original workflow repeats each MODIS fraction onto its complete fine-grid
block and uses SCF-bin-specific probability maps. That makes the 500 m support
visible in the 50 m result. This implementation separates **snow quantity** from
**snow location**:

1. A nonlinear suitability model is trained on dates with both real MODIS and
   Sentinel-2 observations.
2. The model predicts where snow is plausible at 50 m using:
   - local MODIS SCF;
   - a bilinearly interpolated MODIS neighbourhood field;
   - elevation, slope, northness, and eastness;
   - per-pixel historical Sentinel-2 snow persistence;
   - cyclic day-of-year variables.
3. The closest preceding and following Sentinel-2 maps provide decaying temporal
   guidance. The current S2 scene is deliberately excluded from this guidance.
4. The suitability score is spatially smoothed across MODIS boundaries.
5. A logistic offset is fitted separately inside each MODIS cell so the mean
   fine-scale probability equals its MODIS fraction.
6. If binary SCA is required, the most suitable fine pixels are selected so the
   number of snow pixels matches the MODIS fraction after integer rounding.
7. Valid same-day Sentinel-2 pixels can be kept fixed. When those observations
   make the MODIS constraint impossible, the conflict is reported in the daily
   diagnostics rather than silently changing S2.

The result contains two variables:

- `snow_probability`: calibrated 0-100 fine-scale snow probability;
- `SCA`: area-constrained binary values of 0 or 100.

Water remains code 210 and masked/no-data pixels use 255.

## Run

From the repository root:

```bash
python -m improved_downscaling.run improved_downscaling/config_rofental.json
```

A short smoke test can be run with:

```bash
python -m improved_downscaling.run \
  improved_downscaling/config_rofental.json --limit-days 3
```

Outputs configured for Rofental are written to `improved_downscaling/output/`:

- `Rofental_hy2021_improved.nc`: daily probability and binary maps;
- `Rofental_hy2021_improved.csv`: daily constraint diagnostics;
- `Rofental_hy2021_improved_model.joblib`: fitted suitability model;
- `Rofental_hy2021_improved_persistence.npz`: cached S2 persistence field;
- `Rofental_hy2021_improved_metrics.json`: held-out-date model diagnostics.

The existing interactive viewer can open either result variable:

```bash
python view_daily_sca.py \
  improved_downscaling/output/Rofental_hy2021_improved.nc \
  --variable snow_probability \
  --modis-dir /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/MOD10A1 \
  --s2-dir /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/Sentinel2
```

Use `--variable SCA` for the binary map.

## Configuration controls

- `sentinel_snow_threshold`: converts S2 SCF to the binary training label.
- `samples_per_scene`: maximum balanced training samples per paired date.
- `max_training_scenes`: randomly limits paired dates for runtime control.
- `temporal_decay_days`: controls how quickly nearby S2 guidance loses weight.
- `temporal_guidance_weight`: strength of previous/next S2 information.
- `spatial_smoothing_sigma_pixels`: Gaussian smoothing of suitability scores,
  expressed in fine pixels.
- `preserve_same_day_sentinel`: keeps valid current S2 classifications fixed.
- `overwrite_model`: retrains even when a saved model exists.

Set `overwrite_model` to `true` after changing training features, thresholds, or
model hyperparameters. Changes that only affect allocation or output do not
require retraining.

Scikit-learn model files are not portable across all library versions. The
pipeline records the active scikit-learn version and automatically retrains if
the cached model is incompatible with the current environment.

## Diagnostics and limitations

Validation dates are withheld as complete acquisitions rather than random pixels.
The Rofental default model also uses a long-term persistence map calculated from
the full archive, so its validation statistics are useful for comparison but are
not a completely leakage-free benchmark.

Exact per-cell conservation cannot remove all evidence of MODIS support: adjacent
coarse cells can genuinely prescribe different snow quantities. Spatial smoothing
and fine-scale ranking reduce square, uniform blocks, but completely erasing the
boundaries would mean relaxing the MODIS constraint. The probability layer is
usually the better scientific output; the binary layer necessarily introduces a
hard decision.

This is an experimental retrospective reconstruction. Before operational use it
should be validated by withholding full Sentinel-2 dates and comparing the new
and original workflows using spatially explicit metrics, not only catchment SCA.
