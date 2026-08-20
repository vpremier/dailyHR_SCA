# Conservative MODIS-grid cleanup

This is an independent post-processing experiment. It reads an existing daily
SCA NetCDF and does not modify the main reconstruction workflow.

The cleanup detects binary snow boundaries that coincide unusually strongly
with the MODIS grid. For each suspicious boundary it may exchange a snow pixel
and a bare pixel **inside the same MODIS cell**. Consequently, every MODIS
cell retains exactly the same number of snow pixels. Pixels marked as direct
high-resolution observations (`reconstruction_method == 1`) are never changed.

Because the existing reconstruction file contains binary classes but not the
GAM's continuous probabilities, the experiment builds a spatial prior from
historical Sentinel-2 scenes. It selects scenes with similar day of year and
catchment SCA, optionally scores their agreement with observed pixels on the
target date, and calculates their weighted per-pixel snow frequency.

## Run

From the repository root:

```bash
python -m conservative_cleanup.run conservative_cleanup/config_rofental.json
```

Use a short smoke run first:

```bash
python -m conservative_cleanup.run \
  conservative_cleanup/config_rofental.json --limit-days 10
```

With `--limit-days`, later dates are copied unchanged and their cleanup
probability remains the no-data value 255.

The output contains:

- `SCA`: cleaned binary map;
- `SCA_original`: unchanged input map;
- `cleanup_probability`: 0-100 historical Sentinel-2 snow probability;
- `cleanup_changed`: 1 only where the cleanup exchanged a class;
- `reconstruction_method`: copied from the source when available.

A companion CSV reports the number of comparable Sentinel patterns, detected
artifact segments, accepted swaps, and changed pixels for each day.

## Important controls

- `min_boundary_rate`: minimum fraction of class changes along a MODIS edge;
- `min_boundary_excess`: required excess over the two nearby parallel edges;
- `band_width_pixels`: distance from a flagged boundary considered for swaps;
- `max_changed_fraction_per_cell`: strict limit on changed pixels per cell;
- `boundary_weight`: strength of the preference against MODIS-aligned edges;
- `spatial_weight`: preference for locally connected classes.

The defaults are intentionally cautious. If no boundary passes the detector or
no probability-supported swap improves the objective, that part of the image is
left unchanged.
