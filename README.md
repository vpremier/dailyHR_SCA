# dailyHR_SCA
Workflow to get daily high-resolution snow cover area (SCA) from multi-resolution EO snow cover maps

## Interactive comparison viewer

Start the viewer without dataset arguments:

```bash
python view_daily_sca.py
```

The startup window lets you select the reconstructed daily HR SCA NetCDF, one
low-resolution dataset, and one or more high-resolution datasets. Its dropdowns
are populated from the repository's `config*.json` files; each field also has a
Browse button for selecting another file or directory. Choosing a reconstruction
automatically preselects the LR and HR inputs from the same config when possible.

Paths can still be supplied on the command line for scripted use. The viewer can
also show a baseline reconstruction and a second reconstruction (for
example, pixel-based interpolation) as two rows. Each row contains reconstructed
SCA, the LR input, the combined HR input(s), and the per-pixel reconstruction
method:

```bash
python view_daily_sca.py baseline.nc \
  --compare-netcdf pixel_interpolation.nc \
  --lr-dir /path/to/MOD10A1 \
  --hr-dir /path/to/Sentinel2 \
  --hr-dir /path/to/Landsat8
```

New NetCDF outputs from `main_new.py` include `reconstruction_method`, whose
flags distinguish high-resolution observations, downscaled observed MODIS,
linear interpolation gap filling, event-driven snowfall-line adjustments, GAM
gap filling, and historical high-resolution gap filling. Older files remain
viewable; the fourth panel reports that no method map is available until they
are regenerated.

An independent, target-conditioned historical Sentinel-2 shape experiment is
available in `historical_shape_gapfill/`. It keeps visible HR pixels fixed and
conserves within-MODIS-cell snow counts while reallocating obscured pixels.

## Multiple high-resolution sensors and Sentinel-3

`main_new.py` accepts any number of aligned high-resolution snow products.
Each entry may be a legacy directory string or an object with its own file
pattern:

```json
"HR_directories": {
  "Sentinel2": {
    "directory": "/data/Sentinel2",
    "pattern": "*/SCF/*_SnowFLAKES.tif"
  },
  "Landsat8": {
    "directory": "/data/Landsat8",
    "pattern": "*/*_SnowFLAKES.tif"
  }
},
"LR_directory": "/data/Sentinel3",
"LR_pattern": "SCF_S3_*.tif",
"pixel_ratio": 5
```

All HR rasters must use the DEM grid. The LR grid must have the same origin and
projection and be an exact integer aggregation of that grid. The workflow checks
these conditions before processing. When several HR observations occur on the
same date, valid pixels are combined; conflicting binary snow/no-snow values are
marked unavailable for that date. See `config_rofental_s3.json` for a complete
Rofental example using Sentinel-2, Landsat 8, Landsat 9, and Sentinel-3.
