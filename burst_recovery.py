"""Experimental CPU translation registration for cropped plate bursts."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Burst:
    best: np.ndarray
    mean: np.ndarray
    best_index: int
    sharpness: float
    accepted: int
    registrations: int


def recover(crops, *, offline=False, align=None):
    """Combine same-sized uint8 grayscale crops from one tracked object."""
    limit = 36 if offline else 12
    if not 2 <= len(crops) <= limit:
        raise ValueError(f"Provide 2–{limit} crops from one track.")
    shape = crops[0].shape
    if (len(shape) != 2 or min(shape) < 16
            or any(crop.shape != shape or crop.dtype != np.uint8 for crop in crops)):
        raise ValueError("Provide equal-sized grayscale byte crops, at least 16 pixels per side.")

    # Normalize exposure for registration and blending. Preserve the raw best crop.
    normalized = []
    for crop in crops:
        lo, hi = np.percentile(crop, [5, 95])
        normalized.append(np.clip((crop.astype(np.float32) - lo) / max(hi - lo, 20), 0, 1)
                          .astype(np.float32))
    sharpness = [float(cv2.Laplacian(cv2.GaussianBlur(img, (5, 5), 0), cv2.CV_32F).var())
                 for img in normalized]
    ranked = sorted(range(len(crops)), key=sharpness.__getitem__, reverse=True)
    align = aligned_mean if align is None else align
    best = ranked[0]
    best_mean, best_count = align(normalized, best)
    guides = ranked[1:3] if offline else ranked[1:]
    registrations = len(crops) - 1
    for index in guides:
        if best_count > len(crops) // 2:
            break
        mean, count = align(normalized, index)
        registrations += len(crops) - 1
        if count > best_count:
            best, best_mean, best_count = index, mean, count
    return Burst(crops[best].copy(), best_mean, best, sharpness[best], best_count, registrations)


def aligned_mean(normalized, best, *, refine=None, residuals=None, accepted_indices=None):
    shape = normalized[best].shape
    guide = normalized[best]
    total = guide.copy()
    coverage = np.ones(shape, np.float32)
    accepted = 1
    ones = coverage.copy()
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 0.0001)
    for index, crop in enumerate(normalized):
        if index == best:
            continue
        try:
            score, warp = cv2.findTransformECC(
                guide, crop, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, criteria)
        except cv2.error:
            continue
        if (not np.isfinite(score) or not np.isfinite(warp).all()):
            continue
        candidates = [(score, warp)]
        if refine is not None:
            refined = refine(guide, crop, warp)
            if refined is not None:
                candidates.insert(0, refined)
        for candidate_score, candidate_warp in candidates:
            contribution = registered_sample(guide, crop, ones, candidate_score, candidate_warp)
            if contribution is not None:
                aligned, weight, residual = contribution
                break
        else:
            continue
        if residuals is not None:
            residuals.append(float(residual))
        total += aligned * weight
        coverage += weight
        if accepted_indices is not None:
            accepted_indices.append(index)
        accepted += 1

    return np.uint8(np.rint(255 * total / coverage)), accepted


def registered_sample(guide, crop, ones, score, warp):
    height, width = guide.shape
    center = np.array([width / 2, height / 2])
    shift = warp[:, :2] @ center + warp[:, 2] - center
    if (not np.isfinite(score) or score < 0.88 or not np.isfinite(warp).all()
            or abs(shift[0]) > 0.10 * width or abs(shift[1]) > 0.15 * height):
        return None
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(crop, warp, (width, height), flags=flags)
    valid = cv2.warpAffine(ones, warp, (width, height), flags=flags) > 0.99
    residual = np.mean(np.abs(aligned[valid] - guide[valid]))
    if residual > 0.16:
        return None
    return aligned, valid * np.float32(score ** 2), residual


def deblur_horizontal(mean, smear_pixels, regularization=0.012):
    """Regularized inverse for an independently known horizontal box exposure."""
    if not 3 <= smear_pixels < mean.shape[1] or smear_pixels % 2 == 0:
        raise ValueError("Use an odd blur length smaller than the crop width.")
    if regularization <= 0:
        raise ValueError("Use positive regularization.")
    radius = smear_pixels // 2
    padded = np.pad(mean.astype(np.float32), ((0, 0), (radius, radius)), mode="reflect")
    kernel = np.zeros(padded.shape[1])
    kernel[:radius + 1] = 1 / smear_pixels
    kernel[-radius:] = 1 / smear_pixels
    transfer = np.fft.rfft(kernel)
    inverse = np.conjugate(transfer) / (np.abs(transfer) ** 2 + regularization)
    recovered = np.fft.irfft(np.fft.rfft(padded, axis=1) * inverse, n=padded.shape[1], axis=1)
    return np.uint8(np.clip(np.rint(recovered[:, radius:-radius]), 0, 255))


def estimate_smear(track, exposure_seconds, crop_pixels_per_source_pixel, frame_exposures):
    """Return an odd horizontal kernel width or a reason to abstain.

    Track rows are (exposure midpoint seconds, source center x, source center y).
    The exposure calibration and per-frame exposure metadata must be in seconds.
    """
    if exposure_seconds is None or frame_exposures is None:
        return None, "missing exposure"
    points = np.asarray(track, dtype=float)
    recorded = np.asarray(frame_exposures, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 6 <= len(points) <= 12
            or not np.isfinite(points).all()):
        return None, "sparse or invalid track"
    t = points[:, 0] - points[0, 0]
    gaps = np.diff(t)
    if (np.any(gaps <= 0) or not np.isfinite(exposure_seconds)
            or not 0 < exposure_seconds <= min(gaps)
            or not np.isfinite(crop_pixels_per_source_pixel) or crop_pixels_per_source_pixel <= 0
            or recorded.shape != t.shape or not np.isfinite(recorded).all()
            or not np.allclose(recorded, exposure_seconds, rtol=0.10, atol=0)):
        return None, "exposure or timing mismatch"

    left, right = np.triu_indices(len(t), k=2)
    centers = points[:, 1:]
    slopes = (centers[right] - centers[left]) / (t[right] - t[left])[:, None]
    speed = np.median(slopes, axis=0)
    intercept = np.median(centers - t[:, None] * speed, axis=0)
    residual = np.linalg.norm(centers - (intercept + t[:, None] * speed), axis=1)
    good = residual <= 2.0
    if np.count_nonzero(good) < len(t) - 1:
        return None, "unstable or accelerating track"
    if abs(speed[1]) > 0.12 * abs(speed[0]):
        return None, "unsupported direction"
    # Reject appreciable acceleration even when a roughly linear fit is possible.
    split = len(t) // 2
    first = np.polyfit(t[:split], centers[:split, 0], 1)[0]
    last = np.polyfit(t[split:], centers[split:, 0], 1)[0]
    if abs(first - last) > max(0.25 * abs(speed[0]), 40):
        return None, "unstable or accelerating track"

    smear = abs(speed[0]) * exposure_seconds * crop_pixels_per_source_pixel
    if smear < 3:
        return None, "too little smear"
    if smear > 17:
        return None, "severe smear outside supported range"
    return 2 * round((smear - 1) / 2) + 1, None
