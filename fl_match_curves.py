import numpy as np


_RESAMPLED_POINT_COUNT = 100
_MAX_ROTATION_RADIANS = np.pi / 4


def _resample_curve(points):
    """Sample a polyline uniformly by arc length."""
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.concatenate(([True], segment_lengths > 0))]

    if len(points) == 1:
        return np.repeat(points, _RESAMPLED_POINT_COUNT, axis=0)

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    sample_distances = np.linspace(
        0.0, cumulative_lengths[-1], _RESAMPLED_POINT_COUNT
    )

    return np.column_stack(
        (
            np.interp(sample_distances, cumulative_lengths, points[:, 0]),
            np.interp(sample_distances, cumulative_lengths, points[:, 1]),
        )
    )


def _aligned_rmse(reference, candidate):
    """Return the pointwise RMSE after best-fit translation and bounded rotation."""
    reference_centered = reference - np.mean(reference, axis=0)
    candidate_centered = candidate - np.mean(candidate, axis=0)

    dot = np.sum(candidate_centered * reference_centered)
    cross = np.sum(
        candidate_centered[:, 0] * reference_centered[:, 1]
        - candidate_centered[:, 1] * reference_centered[:, 0]
    )
    angle = np.clip(
        np.arctan2(cross, dot),
        -_MAX_ROTATION_RADIANS,
        _MAX_ROTATION_RADIANS,
    )

    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    candidate_rotated = candidate_centered @ rotation.T
    differences = reference_centered - candidate_rotated
    return float(np.sqrt(np.mean(np.sum(differences**2, axis=1))))


def match_two_curves(curve1, curve2):
    """Measure the difference between two same-scale curves.

    Curves are translated to their best alignment, resampled uniformly by arc
    length, and compared in either point order. Rotation is limited to 45
    degrees in either direction. The result is the RMS point distance, so
    identical curves return zero and larger values indicate greater difference.

    Each curve must be a non-empty sequence of (x, y) points.
    """
    try:
        points1 = np.asarray(curve1, dtype=float)
        points2 = np.asarray(curve2, dtype=float)
    except (TypeError, ValueError) as error:
        message = "Curves must be sequences of numeric (x, y) points"
        raise ValueError(message) from error

    for points in (points1, points2):
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            raise ValueError("Each curve must contain at least one (x, y) point")
        if not np.all(np.isfinite(points)):
            raise ValueError("Curve coordinates must be finite")

    sampled1 = _resample_curve(points1)
    sampled2 = _resample_curve(points2)

    score = min(
        _aligned_rmse(sampled1, sampled2),
        _aligned_rmse(sampled1, sampled2[::-1]),
    )
    scale = max(
        1.0,
        float(np.ptp(sampled1, axis=0).max()),
        float(np.ptp(sampled2, axis=0).max()),
    )
    if score <= np.finfo(float).eps * scale * 32:
        return 0.0
    return score
