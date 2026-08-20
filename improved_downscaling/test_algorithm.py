"""Small deterministic tests for the fraction constraints."""

import numpy as np

from improved_downscaling.algorithm import (
    aggregate_binary,
    calibrate_probabilities,
    constrained_binary,
)


def test_probability_and_binary_conservation() -> None:
    logits = np.linspace(-2, 2, 16).reshape(4, 4)
    target = np.array([[25.0, 50.0], [75.0, 100.0]])
    valid = np.ones((4, 4), dtype=bool)
    probability, conflicts = calibrate_probabilities(
        logits, target, valid, ratio=(2, 2)
    )
    binary = constrained_binary(probability, target, valid, ratio=(2, 2))

    assert not conflicts.any()
    np.testing.assert_allclose(
        probability.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).mean((2, 3)) * 100,
        target,
        atol=1e-3,
    )
    np.testing.assert_allclose(aggregate_binary(binary, valid, (2, 2)), target)


def test_fixed_observation_conflict_is_reported() -> None:
    logits = np.zeros((2, 2))
    target = np.array([[0.0]])
    valid = np.ones((2, 2), dtype=bool)
    fixed = np.full((2, 2), np.nan)
    fixed[0, 0] = 1

    _, conflicts = calibrate_probabilities(
        logits, target, valid, ratio=(2, 2), fixed=fixed
    )
    assert conflicts[0, 0]
