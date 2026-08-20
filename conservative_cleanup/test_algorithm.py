import numpy as np

from conservative_cleanup.algorithm import (
    cleanup_map,
    coarse_snow_counts,
    detect_boundary_artifacts,
)


def example() -> tuple[np.ndarray, np.ndarray]:
    snow = np.zeros((4, 8), dtype=np.int16)
    snow[:, :2] = 100
    snow[:, 4:7] = 100
    probability = np.where(snow == 100, 0.8, 0.2).astype(np.float32)
    # Make the left cell's boundary bare pixels preferable to its first-column snow.
    probability[:, 0] = 0.25
    probability[:, 3] = 0.75
    return snow, probability


def test_detects_deliberate_modis_boundary() -> None:
    snow, _ = example()
    artifacts = detect_boundary_artifacts(
        snow,
        (4, 4),
        min_boundary_rate=0.75,
        min_boundary_excess=0.5,
        min_valid_pairs=4,
    )
    assert any(item.orientation == "vertical" for item in artifacts)


def test_cleanup_preserves_counts_and_reduces_artifact() -> None:
    snow, probability = example()
    options = {
        "min_boundary_rate": 0.75,
        "min_boundary_excess": 0.5,
        "min_valid_pairs": 4,
    }
    artifacts = detect_boundary_artifacts(snow, (4, 4), **options)
    before = coarse_snow_counts(snow, (4, 4))
    cleaned, changed, diagnostics = cleanup_map(
        snow,
        probability,
        np.ones_like(snow, dtype=bool),
        (4, 4),
        artifacts=artifacts,
        max_changed_fraction_per_cell=0.5,
        boundary_weight=3,
    )
    after = coarse_snow_counts(cleaned, (4, 4))
    np.testing.assert_array_equal(before, after)
    assert changed.any()
    assert diagnostics["swaps_accepted"] > 0
    assert len(detect_boundary_artifacts(cleaned, (4, 4), **options)) < len(artifacts)


def test_observed_pixels_are_locked() -> None:
    snow, probability = example()
    mutable = np.ones_like(snow, dtype=bool)
    mutable[:, 3] = False
    artifacts = detect_boundary_artifacts(
        snow,
        (4, 4),
        min_boundary_rate=0.75,
        min_boundary_excess=0.5,
        min_valid_pairs=4,
    )
    cleaned, changed, _ = cleanup_map(
        snow,
        probability,
        mutable,
        (4, 4),
        artifacts=artifacts,
        max_changed_fraction_per_cell=0.5,
        boundary_weight=3,
    )
    np.testing.assert_array_equal(cleaned[:, 3], snow[:, 3])
    assert not changed[:, 3].any()

