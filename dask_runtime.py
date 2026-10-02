"""Optional Dask Gateway integration for Joblib-based workloads."""

from contextlib import contextmanager


@contextmanager
def gateway_joblib_backend(enabled=False, workers=4, address=None,
                           cluster_options=None):
    """Run Joblib calls on a temporary Dask Gateway cluster.

    If ``address`` is omitted, connection and authentication details are read
    from the site's standard Dask configuration. ``cluster_options`` contains
    only deployment-specific options exposed by the Gateway administrator.
    """
    if not enabled:
        yield None
        return

    if not isinstance(workers, int) or workers <= 0:
        raise ValueError("Dask Gateway workers must be a positive integer")

    try:
        from dask_gateway import Gateway
        from joblib import parallel_config
    except ImportError as exc:
        raise RuntimeError(
            "Dask Gateway execution requires the 'dask-gateway', 'dask', "
            "and 'distributed' packages"
        ) from exc

    gateway = Gateway(address) if address else Gateway()
    cluster = None
    client = None
    try:
        cluster = gateway.new_cluster(**(cluster_options or {}))
        cluster.scale(workers)
        client = cluster.get_client()
        print(
            f"Dask Gateway cluster {cluster.name} requested with "
            f"{workers} workers"
        )
        if client.dashboard_link:
            print(f"Dask dashboard: {client.dashboard_link}")
        with parallel_config(backend="dask", n_jobs=-1):
            yield client
    finally:
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.shutdown()
        gateway.close()
