"""Detect MODIS-aligned edges and conservatively rearrange binary snow pixels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundaryArtifact:
    """One suspicious fine-pixel edge segment on the coarse MODIS grid."""

    orientation: str
    coarse_row: int
    coarse_col: int
    boundary_rate: float
    control_rate: float
    excess: float


def _disagreement(values_a: np.ndarray, values_b: np.ndarray) -> tuple[float, int]:
    valid = np.isin(values_a, (0, 100)) & np.isin(values_b, (0, 100))
    if not valid.any():
        return np.nan, 0
    return float(np.mean(values_a[valid] != values_b[valid])), int(valid.sum())


def detect_boundary_artifacts(
    snow: np.ndarray,
    ratio: tuple[int, int],
    min_boundary_rate: float = 0.4,
    min_boundary_excess: float = 0.2,
    min_valid_pairs: int = 4,
) -> list[BoundaryArtifact]:
    """Find coarse-grid segments with more class changes than parallel controls."""
    rows, cols = snow.shape
    ratio_y, ratio_x = ratio
    if rows % ratio_y or cols % ratio_x:
        raise ValueError("Fine-grid shape must be exactly divisible by the MODIS ratio")

    artifacts: list[BoundaryArtifact] = []
    coarse_rows, coarse_cols = rows // ratio_y, cols // ratio_x

    # Vertical boundaries: compare the boundary edge with one parallel edge
    # immediately inside each neighbouring MODIS cell.
    for coarse_row in range(coarse_rows):
        r = slice(coarse_row * ratio_y, (coarse_row + 1) * ratio_y)
        for coarse_col in range(1, coarse_cols):
            col = coarse_col * ratio_x
            rate, count = _disagreement(snow[r, col - 1], snow[r, col])
            controls = []
            if col >= 2:
                controls.append((snow[r, col - 2], snow[r, col - 1]))
            if col + 1 < cols:
                controls.append((snow[r, col], snow[r, col + 1]))
            control_values = [
                _disagreement(first, second)[0] for first, second in controls
            ]
            control_values = [value for value in control_values if np.isfinite(value)]
            control = float(np.mean(control_values)) if control_values else np.nan
            excess = rate - control if np.isfinite(rate) and np.isfinite(control) else np.nan
            if (
                count >= min_valid_pairs
                and np.isfinite(excess)
                and rate >= min_boundary_rate
                and excess >= min_boundary_excess
            ):
                artifacts.append(
                    BoundaryArtifact(
                        "vertical", coarse_row, coarse_col, rate, control, excess
                    )
                )

    # Horizontal boundaries use the same definition with rows and columns swapped.
    for coarse_row in range(1, coarse_rows):
        row = coarse_row * ratio_y
        for coarse_col in range(coarse_cols):
            c = slice(coarse_col * ratio_x, (coarse_col + 1) * ratio_x)
            rate, count = _disagreement(snow[row - 1, c], snow[row, c])
            controls = []
            if row >= 2:
                controls.append((snow[row - 2, c], snow[row - 1, c]))
            if row + 1 < rows:
                controls.append((snow[row, c], snow[row + 1, c]))
            control_values = [
                _disagreement(first, second)[0] for first, second in controls
            ]
            control_values = [value for value in control_values if np.isfinite(value)]
            control = float(np.mean(control_values)) if control_values else np.nan
            excess = rate - control if np.isfinite(rate) and np.isfinite(control) else np.nan
            if (
                count >= min_valid_pairs
                and np.isfinite(excess)
                and rate >= min_boundary_rate
                and excess >= min_boundary_excess
            ):
                artifacts.append(
                    BoundaryArtifact(
                        "horizontal", coarse_row, coarse_col, rate, control, excess
                    )
                )
    return artifacts


def _artifact_masks_and_weights(
    shape: tuple[int, int],
    ratio: tuple[int, int],
    artifacts: list[BoundaryArtifact],
    band_width: int,
    spatial_weight: float,
    boundary_weight: float,
) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray, np.ndarray]:
    """Return per-cell candidate bands and pairwise edge weights."""
    rows, cols = shape
    ratio_y, ratio_x = ratio
    horizontal_edges = np.full((rows, cols - 1), spatial_weight, dtype=np.float32)
    vertical_edges = np.full((rows - 1, cols), spatial_weight, dtype=np.float32)
    cell_bands: dict[tuple[int, int], np.ndarray] = {}

    def band_for(cell: tuple[int, int]) -> np.ndarray:
        if cell not in cell_bands:
            cell_bands[cell] = np.zeros(shape, dtype=bool)
        return cell_bands[cell]

    for artifact in artifacts:
        if artifact.orientation == "vertical":
            r0 = artifact.coarse_row * ratio_y
            r1 = r0 + ratio_y
            col = artifact.coarse_col * ratio_x
            horizontal_edges[r0:r1, col - 1] += boundary_weight
            left = (artifact.coarse_row, artifact.coarse_col - 1)
            right = (artifact.coarse_row, artifact.coarse_col)
            band_for(left)[r0:r1, max(0, col - band_width):col] = True
            band_for(right)[r0:r1, col:min(cols, col + band_width)] = True
        else:
            row = artifact.coarse_row * ratio_y
            c0 = artifact.coarse_col * ratio_x
            c1 = c0 + ratio_x
            vertical_edges[row - 1, c0:c1] += boundary_weight
            upper = (artifact.coarse_row - 1, artifact.coarse_col)
            lower = (artifact.coarse_row, artifact.coarse_col)
            band_for(upper)[max(0, row - band_width):row, c0:c1] = True
            band_for(lower)[row:min(rows, row + band_width), c0:c1] = True
    return cell_bands, horizontal_edges, vertical_edges


def _pair_delta(
    state: np.ndarray,
    probability: np.ndarray,
    first: tuple[int, int],
    second: tuple[int, int],
    horizontal_edges: np.ndarray,
    vertical_edges: np.ndarray,
) -> float:
    """Exact energy change caused by exchanging one snow and one bare pixel."""
    pixels = {first, second}
    new_values = {first: state[second], second: state[first]}
    epsilon = 1e-4

    def unary(value: int, point: tuple[int, int]) -> float:
        p = float(np.clip(probability[point], epsilon, 1 - epsilon))
        return -np.log(p if value == 100 else 1 - p)

    before = sum(unary(int(state[point]), point) for point in pixels)
    after = sum(unary(int(new_values[point]), point) for point in pixels)

    edges: set[tuple[tuple[int, int], tuple[int, int], float]] = set()
    rows, cols = state.shape
    for row, col in pixels:
        if col > 0:
            edges.add(((row, col - 1), (row, col), float(horizontal_edges[row, col - 1])))
        if col + 1 < cols:
            edges.add(((row, col), (row, col + 1), float(horizontal_edges[row, col])))
        if row > 0:
            edges.add(((row - 1, col), (row, col), float(vertical_edges[row - 1, col])))
        if row + 1 < rows:
            edges.add(((row, col), (row + 1, col), float(vertical_edges[row, col])))

    for point_a, point_b, weight in edges:
        old_a, old_b = int(state[point_a]), int(state[point_b])
        current_a = int(new_values.get(point_a, old_a))
        current_b = int(new_values.get(point_b, old_b))
        before += weight * (old_a != old_b)
        after += weight * (current_a != current_b)
    return float(after - before)


def cleanup_map(
    snow: np.ndarray,
    probability: np.ndarray,
    mutable: np.ndarray,
    ratio: tuple[int, int],
    artifacts: list[BoundaryArtifact] | None = None,
    band_width: int = 2,
    max_changed_fraction_per_cell: float = 0.1,
    max_candidates_per_class: int = 16,
    spatial_weight: float = 0.35,
    boundary_weight: float = 1.5,
    min_improvement: float = 1e-6,
    detector_options: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Swap uncertain classes within cells while preserving every cell's snow count."""
    state = snow.copy()
    valid = np.isin(state, (0, 100)) & np.isfinite(probability)
    mutable = np.asarray(mutable, dtype=bool) & valid
    if artifacts is None:
        artifacts = detect_boundary_artifacts(
            state, ratio, **(detector_options or {})
        )
    cell_bands, horizontal_edges, vertical_edges = _artifact_masks_and_weights(
        state.shape,
        ratio,
        artifacts,
        band_width,
        spatial_weight,
        boundary_weight,
    )

    changed = np.zeros(state.shape, dtype=bool)
    accepted = 0
    ratio_y, ratio_x = ratio
    for (coarse_row, coarse_col), global_band in sorted(cell_bands.items()):
        r = slice(coarse_row * ratio_y, (coarse_row + 1) * ratio_y)
        c = slice(coarse_col * ratio_x, (coarse_col + 1) * ratio_x)
        cell_mutable = mutable[r, c]
        # One accepted swap changes two pixels. Rounding down keeps the configured
        # changed-pixel fraction a strict upper bound, including partly masked cells.
        maximum = int(np.floor(cell_mutable.sum() * max_changed_fraction_per_cell / 2))

        for _ in range(maximum):
            available = cell_mutable & ~changed[r, c]
            band = global_band[r, c] & available
            if not band.any():
                break
            cell_state = state[r, c]
            cell_probability = probability[r, c]
            best: tuple[float, tuple[int, int], tuple[int, int]] | None = None

            # At least one member of every pair lies in the suspicious boundary band.
            for boundary_value in (0, 100):
                boundary_points = np.argwhere(band & (cell_state == boundary_value))
                partner_points = np.argwhere(available & (cell_state == 100 - boundary_value))
                if not boundary_points.size or not partner_points.size:
                    continue
                desirability = (
                    cell_probability[tuple(boundary_points.T)]
                    if boundary_value == 0
                    else 1 - cell_probability[tuple(boundary_points.T)]
                )
                boundary_points = boundary_points[
                    np.argsort(desirability)[-max_candidates_per_class:]
                ]
                partner_desirability = (
                    1 - cell_probability[tuple(partner_points.T)]
                    if boundary_value == 0
                    else cell_probability[tuple(partner_points.T)]
                )
                partner_points = partner_points[
                    np.argsort(partner_desirability)[-max_candidates_per_class:]
                ]
                for local_first in boundary_points:
                    for local_second in partner_points:
                        first = (r.start + int(local_first[0]), c.start + int(local_first[1]))
                        second = (r.start + int(local_second[0]), c.start + int(local_second[1]))
                        delta = _pair_delta(
                            state,
                            probability,
                            first,
                            second,
                            horizontal_edges,
                            vertical_edges,
                        )
                        if best is None or delta < best[0]:
                            best = (delta, first, second)
            if best is None or best[0] >= -min_improvement:
                break
            _, first, second = best
            state[first], state[second] = state[second], state[first]
            changed[first] = True
            changed[second] = True
            accepted += 1

    diagnostics = {
        "artifacts_detected": len(artifacts),
        "swaps_accepted": accepted,
        "pixels_changed": int(changed.sum()),
    }
    return state, changed, diagnostics


def coarse_snow_counts(snow: np.ndarray, ratio: tuple[int, int]) -> np.ndarray:
    """Count binary snow pixels in every complete coarse cell."""
    ratio_y, ratio_x = ratio
    rows, cols = snow.shape
    return (snow == 100).reshape(
        rows // ratio_y, ratio_y, cols // ratio_x, ratio_x
    ).sum(axis=(1, 3))
