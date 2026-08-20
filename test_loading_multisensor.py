from pathlib import Path

import pandas as pd

from loading import discover_files, load_df


def test_discover_files_supports_sensor_specific_layouts(tmp_path):
    s2 = tmp_path / "S2_scene" / "SCF"
    landsat = tmp_path / "LC08_scene"
    s2.mkdir(parents=True)
    landsat.mkdir()
    (s2 / "S2_20230101_SnowFLAKES.tif").touch()
    (landsat / "LC08_20230102_SnowFLAKES.tif").touch()

    assert discover_files(tmp_path, "*/SCF/*_SnowFLAKES.tif") == [
        str(s2 / "S2_20230101_SnowFLAKES.tif")
    ]
    assert discover_files(tmp_path, "*/*_SnowFLAKES.tif") == [
        str(landsat / "LC08_20230102_SnowFLAKES.tif")
    ]


def test_load_df_combines_sensors_and_preserves_same_day_acquisitions():
    hr_paths = {
        "Sentinel2": [
            "/data/S2A_20230101_tile1.tif",
            "/data/S2B_20230101_tile2.tif",
        ],
        "Landsat8": ["/data/LC08_20230101_processed_20240101.tif"],
        "Landsat9": ["/data/LC09_20230102_processed_20240102.tif"],
    }
    lr_paths = [
        "/data/SCF_S3_20230101090000.tif",
        "/data/SCF_S3_20230102090000.tif",
    ]

    daily, complete, _ = load_df(
        hr_paths,
        lr_paths,
        "2023-01-01",
        "2023-01-02",
        validation_dates=[],
    )

    assert complete.index.is_unique
    assert set(daily.filter(like="HR_fileName").columns) == {
        "HR_fileName_Sentinel2_1",
        "HR_fileName_Sentinel2_2",
        "HR_fileName_Landsat8_1",
        "HR_fileName_Landsat9_1",
    }
    assert daily.loc[pd.Timestamp("2023-01-01"), "HR_fileName_Sentinel2_2"].endswith(
        "tile2.tif"
    )
    assert daily.loc[pd.Timestamp("2023-01-02"), "LR_fileName1"].startswith(
        "/data/SCF_S3_"
    )


def test_load_df_keeps_legacy_list_input():
    daily, _, _ = load_df(
        [["/data/S2_20230101.tif"]],
        ["/data/MOD10_20230101.tif"],
        "2023-01-01",
        "2023-01-01",
        validation_dates=[],
    )

    assert "HR_fileName_1_1" in daily
    assert "LR_fileName1" in daily
