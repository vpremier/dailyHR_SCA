"""Load MOD10A1 snow-cover fraction from Microsoft Planetary Computer.

The data are returned as a lazy, Dask-backed xarray DataArray. No files are
written to disk.
"""

from __future__ import annotations

import odc.stac
from odc.geo.geobox import GeoBox
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from pyproj import CRS


MPC_STAC_API = "https://planetarycomputer.microsoft.com/api/stac/v1"
MOD10A1_COLLECTION = "modis-10A1-061"


def _target_grid(
    img4ext=None,
    extent_target=None,
    epsg_target=None,
    res=500,
):
    """Create the exact output grid requested by the caller."""
    if img4ext is not None:
        with rasterio.open(img4ext) as src:
            extent_target = tuple(src.bounds)
            target_crs = src.crs
    elif extent_target is not None and epsg_target is not None:
        extent_target = tuple(extent_target)
        target_crs = CRS.from_user_input(epsg_target)
    else:
        raise ValueError(
            "Provide either img4ext or both extent_target and epsg_target."
        )

    return GeoBox.from_bbox(
        extent_target,
        crs=target_crs,
        resolution=res,
    )


def get_scf_mod10a1(
    date_start,
    date_end,
    res=500,
    img4ext=None,
    extent_target=None,
    epsg_target=None,
    platform_filter=("terra",),
    chunks=None,
):
    """Load MOD10A1 and convert its NDSI band to snow-cover fraction.

    Parameters
    ----------
    date_start, date_end : str
        Inclusive date range in ``YYYY-MM-DD`` format.
    res : float, default 500
        Output pixel size in the target CRS units.
    img4ext : path-like, optional
        Reference raster whose bounds and CRS define the output grid.
    extent_target : sequence of float, optional
        Output bounds ``(xmin, ymin, xmax, ymax)``. Used with epsg_target.
    epsg_target : int or str, optional
        CRS of extent_target, for example ``32632`` or ``"EPSG:32632"``.
    platform_filter : sequence of str or None, default ("terra",)
        MODIS platforms to retain. Pass None to retain every platform.
    chunks : dict, optional
        Dask chunk sizes. Defaults to one acquisition per chunk.

    Returns
    -------
    xarray.DataArray
        Lazy SCF cube with dimensions ``(time, y, x)`` and values in percent.
        Valid values range from 0 to 100; invalid/cloudy pixels use code 205.
    """
    start = pd.to_datetime(date_start, format="%Y-%m-%d", errors="raise")
    end = pd.to_datetime(date_end, format="%Y-%m-%d", errors="raise")
    if start > end:
        raise ValueError("date_start must be earlier than or equal to date_end")

    geobox = _target_grid(
        img4ext=img4ext,
        extent_target=extent_target,
        epsg_target=epsg_target,
        res=res,
    )

    catalog = pystac_client.Client.open(
        MPC_STAC_API,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[MOD10A1_COLLECTION],
        bbox=geobox.geographic_extent.boundingbox,
        datetime=f"{start.date()}/{end.date()}",
    )
    items = search.item_collection()

    if platform_filter:
        allowed_platforms = set(platform_filter)
        items = [
            item
            for item in items
            if item.properties.get("platform") in allowed_platforms
        ]

    if not items:
        raise ValueError(
            "The STAC search returned no MOD10A1 items for the requested "
            "area, dates, and platform filter."
        )

    if chunks is None:
        chunks = {"time": 1, "y": 512, "x": 512}

    data = odc.stac.load(
        items,
        bands=["NDSI_Snow_Cover", "NDSI"],
        geobox=geobox,
        groupby="solar_day",
        resampling={
            "NDSI_Snow_Cover": "nearest",
            "NDSI": "cubic",
        },
        chunks=chunks,
    )

    # MOD10A1 stores NDSI with a scale factor of 0.0001.
    ndsi = data["NDSI"].astype("float32") * 1e-4
    snow_cover = data["NDSI_Snow_Cover"]

    high_ndsi = ndsi > 0.6
    scf = ((-0.01 + 1.45 * ndsi) * 100).clip(min=0, max=100)
    scf = scf.where((snow_cover <= 100) | high_ndsi, 205)

    scf = scf.rename("scf").transpose("time", "y", "x")
    scf.attrs.update(
        {
            "long_name": "MOD10A1 snow-cover fraction",
            "units": "%",
            "valid_range": [0, 100],
            "invalid_code": 205,
            "source_collection": MOD10A1_COLLECTION,
        }
    )
    return scf


if __name__ == "__main__":
    raise SystemExit(
        "Import get_scf_mod10a1 from this module and call it from a notebook."
    )
