from __future__ import annotations

from collections import deque

import numpy as np

from mono.core.metrics import torus_difference


def profile_value(profile: str, complet, smoke):
    if profile == "these":
        return complet
    if profile == "smoke":
        return smoke
    raise ValueError("profile must be 'these' or 'smoke'")


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Four-connected component labeling without an extra image dependency."""
    binary = np.asarray(mask, dtype=bool)
    labels = np.zeros(binary.shape, dtype=np.int32)
    current = 0
    rows, columns = binary.shape
    for row in range(rows):
        for column in range(columns):
            if not binary[row, column] or labels[row, column] != 0:
                continue
            current += 1
            labels[row, column] = current
            queue = deque([(row, column)])
            while queue:
                i, j = queue.popleft()
                for ii, jj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if (
                        0 <= ii < rows
                        and 0 <= jj < columns
                        and binary[ii, jj]
                        and labels[ii, jj] == 0
                    ):
                        labels[ii, jj] = current
                        queue.append((ii, jj))
    return labels, current


def pad_last(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values)
    if values.size >= length:
        return values[:length]
    if values.size == 0:
        return np.zeros(length)
    return np.pad(values, (0, length - values.size), constant_values=values[-1])


def sample_far_locations(
    rng: np.random.Generator,
    count: int,
    truth: np.ndarray,
    T: float,
    minimum_from_truth: float,
    minimum_between_false: float,
    *,
    max_attempts: int = 4000,
    grid_size: int = 4096,
) -> np.ndarray:
    extras: list[float] = []

    def minimum_distance(candidates: np.ndarray, references: np.ndarray) -> np.ndarray:
        if references.size == 0:
            return np.full(candidates.shape, np.inf)
        distances = np.abs(
            torus_difference(candidates[:, None] - references[None, :], T)
        )
        return np.min(distances, axis=1)

    for _ in range(count):
        new_location: float | None = None
        for _ in range(max_attempts):
            candidate = float(rng.uniform(0.0, T))
            if (
                minimum_distance(np.asarray([candidate]), truth)[0] >= minimum_from_truth
                and minimum_distance(np.asarray([candidate]), np.asarray(extras))[0]
                >= minimum_between_false
            ):
                new_location = candidate
                break
        if new_location is None:
            grid = np.linspace(0.0, T, grid_size, endpoint=False)
            d_truth = minimum_distance(grid, truth)
            d_extra = minimum_distance(grid, np.asarray(extras))
            feasible = (d_truth >= minimum_from_truth) & (
                d_extra >= minimum_between_false
            )
            score = np.minimum(d_truth, d_extra)
            if np.any(feasible):
                score = feasible.astype(float) * score
            new_location = float(grid[np.argmax(score)])
        extras.append(new_location)
    return np.asarray(extras)
