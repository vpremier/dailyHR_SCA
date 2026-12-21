import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
import xarray as xr

from loading import dem_lr_read_windows, lr_grid_hr_window
from main import _run_scf_interpolation
from scf_interpolation import interpolate_lr_scf


class NativeLRGridTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.hr_transform = from_origin(766000, 200000, 20, 20)
        self.lr_transform = from_origin(766020, 199960, 40, 40)
        self.dem_path = self.write_raster("DEM.tif", np.full((7, 9), 1000), self.hr_transform)
        self.lr_path = self.write_raster(
            "lr/VNP10A1_20200101.tif", np.full((2, 3), 50), self.lr_transform
        )

    def write_raster(self, name, data, transform):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0],
            count=1, dtype="int16", crs="EPSG:21781", transform=transform,
        ) as raster:
            raster.write(data.astype(np.int16), 1)
        return str(path)

    def test_scf_and_sca_outputs_share_native_lr_footprint(self):
        # A snow observation on the west edge of the crop must stay in the
        # first LR column. Snow outside the crop must have no effect.
        hr = np.zeros((7, 9), dtype=np.int16)
        hr[:, 0] = 100
        hr[2:4, 1] = 100
        self.write_raster("hr/SnowFLAKES_20200101.tif", hr, self.hr_transform)
        for name in ("Water_Mask.tif", "glacier_mask.tif"):
            self.write_raster(name, np.zeros_like(hr), self.hr_transform)
        config = {
            "catchment": "test", "date_start": "2020-01-01", "date_end": "2020-01-02",
            "HR_directories": {"HR": str(self.root / "hr")}, "HR_pattern": "*.tif",
            "LR_directory": str(self.root / "lr"), "LR_pattern": "VNP10A1_*.tif",
            "DEM_path": self.dem_path, "outfld": str(self.root / "results"),
            "use_lr_grid": True, "pixel_ratio": 2, "parallel_jobs": 1,
        }

        def finish_gam(*args, **kwargs):
            self.assertEqual(args[12], (1, 6, 2, 5))
            self.assertEqual(args[7].shape, (4, 6, 2))
            self.assertEqual(args[8].shape, (4, 6, 1))
            for cp_map in kwargs["CP_sca_dic"].values():
                self.assertEqual(cp_map.shape, (4, 6))
            return args[7], None, args[4]

        with patch("main.run_gam", side_effect=finish_gam), patch("main._save_sca_comparison_plot"):
            _run_scf_interpolation(config)

        output = self.root / "results" / "test_2020-01-01_2020-01-02"
        with xr.open_dataset(f"{output}_SCF_interp.nc", decode_coords="all") as scf:
            self.assertEqual(scf.rio.transform(), self.lr_transform)
            self.assertEqual(scf.rio.crs.to_epsg(), 21781)
            self.assertEqual(scf.SCF.shape, (2, 2, 3))
            np.testing.assert_array_equal(scf.SCF.isel(time=0), [[50, 0, 0], [0, 0, 0]])
        with xr.open_dataset(f"{output}_SCA_GAM.nc", decode_coords="all") as sca:
            self.assertEqual(sca.rio.transform(), from_origin(766020, 199960, 20, 20))
            self.assertEqual(sca.rio.crs.to_epsg(), 21781)
            self.assertEqual(sca.SCA.shape, (2, 4, 6))
            np.testing.assert_array_equal(sca.SCA.isel(time=0), hr[2:6, 1:7])

    def test_rejects_subpixel_offsets_and_changing_daily_grids(self):
        data = np.full((2, 3), 50)
        shifted = self.write_raster("lr/shifted.tif", data, from_origin(766010, 199960, 40, 40))
        with self.assertRaisesRegex(ValueError, "DEM pixel edge"):
            lr_grid_hr_window([shifted], self.dem_path, 2)

        shifted = self.write_raster("lr/shifted.tif", data, from_origin(766040, 199960, 40, 40))
        with self.assertRaisesRegex(ValueError, "different grid"):
            lr_grid_hr_window([self.lr_path, shifted], self.dem_path, 2)

    def test_dem_extent_crops_larger_lr_rasters_with_different_origins(self):
        hr = np.zeros((20, 30), dtype=np.int16)
        hr_transform = from_origin(766000, 200000, 4, 4)
        dem_path = self.write_raster("DEM.tif", np.full_like(hr, 1000), hr_transform)
        self.write_raster("hr/SnowFLAKES_20200101.tif", hr, hr_transform)
        water = hr.copy()
        water[:10, :10] = 1
        self.write_raster("Water_Mask.tif", water, hr_transform)
        self.write_raster("glacier_mask.tif", hr, hr_transform)

        # A nonzero border and different source offsets expose off-by-one reads.
        lr_first = np.full((5, 6), 90, dtype=np.int16)
        lr_first[2:4, 1:4] = [[10, 20, 30], [40, 50, 60]]
        first = self.write_raster(
            "large/MOD10A1_20200101.tif", lr_first, from_origin(765960, 200080, 40, 40),
        )
        lr_second = np.full((4, 7), 90, dtype=np.int16)
        lr_second[1:3, 3:6] = [[15, 25, 35], [45, 55, 65]]
        second = self.write_raster(
            "large/MOD10A1_20200102.tif", lr_second, from_origin(765880, 200040, 40, 40),
        )
        self.assertEqual(
            dem_lr_read_windows([first, second], dem_path, 10),
            {first: (1, 3, 2, 3), second: (3, 5, 1, 2)},
        )
        config = {
            "catchment": "test", "date_start": "2020-01-01", "date_end": "2020-01-02",
            "HR_directories": {"HR": str(self.root / "hr")}, "HR_pattern": "*.tif",
            "LR_directory": str(self.root / "large"), "DEM_path": dem_path,
            "outfld": str(self.root / "results"), "pixel_ratio": 10, "parallel_jobs": 1,
            "max_invalid_hr_percent": 12.5,
        }

        def finish_gam(*args, **kwargs):
            self.assertEqual(kwargs["nv_thres"], 13)
            self.assertEqual(kwargs["mask_nv_thres"], 40)
            return args[7], None, args[4]

        with (
            patch("main.run_gam", side_effect=finish_gam),
            patch("main._save_sca_comparison_plot"),
            patch("main.interpolate_lr_scf", wraps=interpolate_lr_scf) as interpolate,
        ):
            _run_scf_interpolation(config)

        lr_stack = interpolate.call_args.args[0]
        self.assertEqual(interpolate.call_args.kwargs["nv_thres"], 13)
        np.testing.assert_array_equal(lr_stack[:, :, 0], [[255, 20, 30], [40, 50, 60]])
        np.testing.assert_array_equal(lr_stack[:, :, 1], [[255, 25, 35], [45, 55, 65]])
        output = self.root / "results" / "test_2020-01-01_2020-01-02"
        with xr.open_dataset(f"{output}_SCF_interp.nc", decode_coords="all") as scf:
            self.assertEqual(scf.rio.transform(), from_origin(766000, 200000, 40, 40))
            self.assertEqual(scf.SCF.shape, (2, 2, 3))
            self.assertTrue(np.all(np.isnan(scf.SCF.values[:, 0, 0])))

    def test_dem_extent_requires_lr_coverage_and_aligned_edges(self):
        dem_path = self.write_raster("DEM.tif", np.full((4, 6), 1000), self.hr_transform)
        data = np.full((2, 3), 50)
        shifted = self.write_raster("lr/shifted.tif", data, from_origin(765980, 200000, 40, 40))
        with self.assertRaisesRegex(ValueError, "LR pixel edges"):
            dem_lr_read_windows([shifted], dem_path, 2)

        shifted = self.write_raster("lr/shifted.tif", data, from_origin(765960, 200000, 40, 40))
        with self.assertRaisesRegex(ValueError, "fit inside the LR raster"):
            dem_lr_read_windows([shifted], dem_path, 2)
