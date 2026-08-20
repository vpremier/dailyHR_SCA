# Event-driven SCA prototype

This folder now contains both the original isolated experiment and the
event-forcing helpers used by `main_new.py`.

## Integration in the established workflow

The preferred implementation is the optional `event_driven_interpolation`
section in the main JSON configuration (see `config_rofental.json`). The normal
low-resolution interpolation, historical blocks, and GAM reconstruction run
unchanged. Afterward, the event step retimes accumulation at 50 m resolution:

- only 50 m pixels inside coarse pixel/time cells actually filled by temporal
  SCF interpolation are eligible;
- valid Sentinel-2/high-resolution pixels are hard anchors and never change;
- the GAM output determines which fine pixels become snow covered;
- an existing binary `0 -> 100` onset is snapped to the first snowfall event
  whose temperature-derived snowline lies below that pixel's DEM elevation;
- all binary `100 -> 0` melt transitions remain on the dates produced by the
  normal reconstruction;
- the next observation/reconstruction endpoint remains unchanged.

In new outputs, ordinary temporal interpolation remains provenance class `3`,
while pixel-days actually changed by this snowfall-line retiming are written as
class `6` (`event_driven_snowline_adjustment`).

This avoids converting a separate elevation fraction into SCF inside each
MODIS cell, which had amplified coarse-grid patterns in the final map.

Set `event_driven_interpolation.enabled` to `false` (or omit the section) to get
the original interpolation behavior.

If event-driven interpolation is enabled but `model_output` is omitted or set
to `null`, the event step reports zero snowfall events and becomes a no-op. The
normal interpolation, historical blocks, and GAM reconstruction still run.

Compare the established reconstruction (top row) with this integrated
snowfall-line retiming (bottom row):

```bash
python view_daily_sca.py \
  /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/daily_MOD10A1/Rofental_hy2021.nc \
  --compare-netcdf /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/daily_MOD10A1_event_pixel_test/Rofental_hy2021.nc \
  --label "Original reconstruction" \
  --compare-label "Snowfall-line interpolation"
```

This comparison is the conservative integrated variant: it only retimes an
accumulation onset that already exists in the original reconstruction, and
only where coarse SCF was temporally interpolated. It does not add a new
accumulation transition.

## Standalone prototype

The older standalone reconstruction remains available for comparison. Unlike
the integration above, it reconstructs a complete Sentinel-resolution time
series and does not use the established downscaling chain.

The method uses one pixel from the openAMUNDSEN-DA grid as a simulated snow
station. A daily snow-depth increase marks a snowfall event. Station temperature
and a monthly lapse rate give a theoretical snowfall-line elevation; snow is
then added above that line on the 50 m DEM.

Between sufficiently clear Sentinel-2 acquisitions:

- if endpoint SCA decreases by more than the configured tolerance, the two
  spatial snow states are linearly interpolated (melt mode);
- otherwise SCA is held constant, except that detected snowfall events can add
  snow above the inferred snowfall line;
- each sufficiently clear Sentinel-2 acquisition updates the visible pixels;
- water and glaciers are written with codes 210 and 215.

This is intentionally a minimal state-transition model. It does not model SWE,
snow redistribution, aspect-dependent melt, precipitation amount, or snow
density.

Run from the repository root:

```bash
python event_driven_sca/run.py event_driven_sca/config_rofental.json
```

If neither station snow height nor model output is available, omit
`model_output` from the configuration or set it to `null`. The standalone
prototype then runs in Sentinel-only fallback mode: decreasing-SCA intervals
are interpolated as before, while stable or increasing intervals are held
constant without snowfall-event forcing. A configured but invalid model path
still raises an error so that path mistakes are not silently ignored.

The default output directory is ignored by Git. Outputs include a daily NetCDF
compatible with `view_daily_sca.py`, daily and interval diagnostic CSV files, a
metadata JSON file, and a summary figure.

To inspect the result interactively from the repository root:

```bash
python view_daily_sca.py \
  event_driven_sca/output/Rofental_event_driven_SCA_2020-2024.nc \
  --modis-dir /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/MOD10A1 \
  --s2-dir /mnt/CEPH_PROJECTS/FRAM3S/Kathi/daily_SCA_downscaling/Rofental/Sentinel2
```

Important configurable assumptions are:

- `model_output`: optional; omit it or set it to `null` for Sentinel-only mode;
- `station_x`, `station_y`: explicit station pixel coordinates; when null, a
  valid central model pixel near 2500 m is selected automatically;
- `min_snow_depth_increase_m`: event detection threshold (default 0.02 m);
- `max_event_temperature_c`: rejects warm positive snow-depth changes;
- `max_cloud_fraction`: selects Sentinel-2 endpoints used by the reconstruction;
- `lapse_rates_k_m`: monthly fixed temperature lapse rates.

The configured `ens_mean_snowdepth_daily` is a posterior DA field and therefore
is not independent of the assimilated station/Sentinel information. For a
strict validation experiment, use genuine withheld station snow depth or set
`snow_depth_variable` to `open_loop_snowdepth_daily`.
