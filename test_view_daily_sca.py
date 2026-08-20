import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from view_daily_sca import (
    NO_SNOW_COLOR,
    SNOW_CMAP,
    SPECIAL_COLORS,
    colorize,
    configured_directory,
    configured_output_path,
    describe_pixel_value,
    discover_dataset_choices,
    pixel_at_coordinate,
)


def test_configured_directory_supports_both_config_styles():
    assert configured_directory("/data/Sentinel2") == Path("/data/Sentinel2")
    assert configured_directory(
        {"directory": "/data/Landsat8", "pattern": "*.tif"}
    ) == Path("/data/Landsat8")
    assert configured_directory(None) is None


def test_configured_output_path_prefers_project_relative_path(tmp_path):
    config_dir = tmp_path / "experiment"
    config_dir.mkdir()
    output = tmp_path / "experiment" / "output.nc"
    output.touch()

    assert configured_output_path(
        "experiment/output.nc", config_dir / "config.json", tmp_path
    ) == output


def test_dataset_discovery_links_outputs_to_lr_and_multiple_hr_inputs(tmp_path):
    lr = tmp_path / "MOD10A1"
    sentinel = tmp_path / "Sentinel2"
    landsat = tmp_path / "Landsat8"
    output_dir = tmp_path / "daily"
    for directory in (lr, sentinel, landsat, output_dir):
        directory.mkdir()
    output = output_dir / "catchment_hy2021.nc"
    output.touch()

    config = {
        "LR_directory": str(lr),
        "HR_directories": {
            "Sentinel2": str(sentinel),
            "Landsat8": {"directory": str(landsat), "pattern": "*.tif"},
            "Landsat9": None,
        },
        "outfld": str(output_dir),
    }
    (tmp_path / "config_test.json").write_text(json.dumps(config))

    reconstructions, lr_choices, hr_choices, related = discover_dataset_choices(
        tmp_path
    )

    resolved_output = output.resolve()
    assert reconstructions == [resolved_output]
    assert lr_choices == [lr.resolve()]
    assert hr_choices == sorted(
        [sentinel.resolve(), landsat.resolve()],
        key=lambda path: str(path).lower(),
    )
    assert related[resolved_output] == (
        lr.resolve(),
        [sentinel.resolve(), landsat.resolve()],
    )


def test_scf_colormap_uses_brown_zero_blue_gradient_and_special_colors():
    values = np.array([[0.0, 1.0, 50.0, 100.0, 205.0, 210.0]])
    colors = colorize(values)[0]

    assert np.allclose(colors[0], plt.matplotlib.colors.to_rgba(NO_SNOW_COLOR))
    assert np.allclose(colors[1], SNOW_CMAP(0.01))
    assert np.allclose(colors[2], SNOW_CMAP(0.50))
    assert np.allclose(colors[3], SNOW_CMAP(1.00))
    assert np.allclose(
        colors[4], plt.matplotlib.colors.to_rgba(SPECIAL_COLORS[205])
    )
    assert np.allclose(
        colors[5], plt.matplotlib.colors.to_rgba(SPECIAL_COLORS[210])
    )
    assert colors[1, 2] < colors[3, 2]


def test_pixel_at_coordinate_accounts_for_upper_image_origin():
    extent = (100.0, 140.0, 200.0, 220.0)
    assert pixel_at_coordinate(105.0, 219.0, (2, 4), extent) == (0, 0)
    assert pixel_at_coordinate(139.0, 201.0, (2, 4), extent) == (1, 3)
    assert pixel_at_coordinate(99.0, 210.0, (2, 4), extent) is None


def test_pixel_value_description_handles_scf_masks_and_methods():
    assert describe_pixel_value(42.125, 0) == "42.12% SCF"
    assert describe_pixel_value(210.0, 1) == "210: Water"
    assert describe_pixel_value(3.0, 3) == "3: Interpolated low-resolution SCA"
    assert describe_pixel_value(float("nan"), 0) == "No data"
