# Historical-shape-constrained gap filling

This is an independent experiment. It refines an existing binary daily SCA
NetCDF without changing the established reconstruction code.

For a date with a partially visible Sentinel-2 image, the experiment:

1. keeps every visible Sentinel-2 snow/bare pixel fixed;
2. retrieves historical Sentinel-2 scenes with similar season, catchment SCA,
   and snow pattern over the currently visible pixels;
3. calculates a conditional historical snow probability for every obscured
   pixel;
4. exchanges snow and bare pixels only within the same MODIS cell when the
   historical evidence improves the spatial allocation;
5. retains the original number of snow pixels in each MODIS cell unless the
   direct Sentinel-2 observations make that count impossible.

Thus MODIS controls snow quantity, while target-conditioned historical HR
shapes influence snow location. A configurable inertia term leaves uncertain
pixels unchanged.

## Run

From the repository root:

```bash
python -m historical_shape_gapfill.run \
  historical_shape_gapfill/config_rofental.json
```

Use a limited smoke run first:

```bash
python -m historical_shape_gapfill.run \
  historical_shape_gapfill/config_rofental.json --limit-days 10
```

The output contains:

- `SCA`: adjusted reconstruction;
- `SCA_original`: unchanged input reconstruction;
- `historical_shape_probability`: conditional historical snow probability;
- `historical_shape_support`: effective number of analogues per pixel;
- `historical_shape_observed`: immutable same-day Sentinel-2 anchors;
- `historical_shape_changed`: pixels changed by the experiment;
- `historical_shape_conflict`: coarse cells where anchors and the original
  snow count cannot both be satisfied;
- `reconstruction_method`: copied provenance with changed pixels assigned class
  7 (`historical_shape_adjustment`).

A companion CSV contains daily analogue and allocation diagnostics.

To compare the original and experimental result:

```bash
python view_daily_sca.py \
  /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/daily_MOD10A1/Rofental_hy2021.nc \
  --compare-netcdf historical_shape_gapfill/output/Rofental_hy2021_historical_shape.nc \
  --label "Original reconstruction" \
  --compare-label "Historical-shape gap fill"
```

## Important controls

- `anchor_mismatch_scale`: how strongly current visible pixels determine which
  historical scenes are credible;
- `historical_weight`: strength of the conditional shape probability;
- `support_scale`: shrinks probabilities toward 50% when few analogues observe
  a pixel;
- `inertia_log_odds`: preference for retaining the original classification;
- `min_swap_score_gain`: evidence required before exchanging a snow/bare pair;
- `max_changed_fraction_per_cell`: conservative limit on within-cell changes.

This remains a retrospective prototype. It should be validated by masking
known Sentinel-2 pixels and comparing the reconstruction with the withheld
truth before being integrated into the main workflow.
