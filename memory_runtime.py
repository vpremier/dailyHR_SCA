"""Collect parallel results incrementally instead of retaining whole archives."""

from itertools import islice

from joblib import Parallel, delayed, effective_n_jobs
from joblib.parallel import get_active_backend


def _indexed_call(index, task):
    function, args, kwargs = task
    return index, function(*args, **kwargs)


def iter_parallel_results(tasks, n_jobs):
    """Yield (input index, result), without requiring completion in input order.

    Local Joblib streams completed tasks. Backends without generator support
    (including Dask) use bounded waves while keeping the worker pool alive.
    """
    indexed = (delayed(_indexed_call)(i, task) for i, task in enumerate(tasks))
    backend, _ = get_active_backend()
    if backend.supports_return_generator:
        with Parallel(n_jobs=n_jobs, return_as="generator_unordered",
                      batch_size=1, pre_dispatch="n_jobs") as parallel:
            yield from parallel(indexed)
    else:
        wave_size = max(1, effective_n_jobs(n_jobs))
        with Parallel(n_jobs=n_jobs, batch_size=1) as parallel:
            while wave := list(islice(indexed, wave_size)):
                results = parallel(wave)
                yield from results
                del results
