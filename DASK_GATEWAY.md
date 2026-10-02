# Running on Dask Gateway

The workflow can send its existing Joblib parallel sections to an internal
Dask Gateway. Gateway connection and authentication settings use the site's
normal Dask configuration.

All workers must have:

- this project and its Python dependencies available;
- access to the configured raster and output paths at the same mount points;
- compatible GDAL and native-library versions.

Run with four workers:

```bash
python main.py --config config/config_rofental.json --dask-gateway --dask-workers 4
```

Alternatively, put the following optional block in a run configuration:

```json
"dask_gateway": {
  "enabled": true,
  "address": "http://10.8.244.185:30080",
  "workers": 4,
  "cluster_options": {}
},
"parallel_jobs": -1
```

The Rofental configuration already contains the internal Gateway address and
requests two workers. Enable it with the `--dask-gateway` flag shown above.

`cluster_options` is passed to `Gateway.new_cluster` and may contain only the
options exposed by the internal Gateway administrator, such as an environment
or worker-memory setting. Command-line arguments override `enabled`, `address`,
and `workers`. The temporary cluster is shut down when the workflow finishes
or raises an exception. An address can be overridden without editing JSON via
`--dask-gateway-address`.

Start with a small worker count and inspect the Dask dashboard. More workers
can reduce performance if concurrent GeoTIFF reads saturate shared storage.
