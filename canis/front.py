"""Optional front correction: turn the result about the up axis to agree with the predicted front."""
import numpy as np

from .selector import BIN_SIZE, NUM_BINS

FRONT, UP = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


def correct_front(rotation, world_to_view, front_probs, threshold):
    """Return `rotation` turned by the multiple of 90 degrees that agrees best with the front predictions.

    `front_probs` (V, 72) is the predicted distribution of the front direction in each view. The turn is
    applied only if it raises the log agreement by more than `threshold`.
    """
    current = _agreement(rotation, world_to_view, front_probs)
    if current is None:
        return rotation
    best, best_gain = rotation, threshold
    for angle in (90, 180, 270):
        candidate = _rotate_y(angle) @ rotation
        agreement = _agreement(candidate, world_to_view, front_probs)
        gain = np.log(max(agreement, 1e-9)) - np.log(max(current, 1e-9))
        if gain > best_gain:
            best, best_gain = candidate, gain
    return best


def _rotate_y(angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _agreement(rotation, world_to_view, front_probs):
    """Mean probability of the front direction given by `rotation`, or None if no view shows it.

    The front is measured about the up axis, starting from the camera axis. Views along the up axis are
    skipped, the others are weighted by the sine of their angle to it.
    """
    total = total_weight = 0.0
    for view, probs in zip(world_to_view, front_probs):
        up, front = view @ rotation.T @ UP, view @ rotation.T @ FRONT
        up = up / np.linalg.norm(up)
        cosine = up[2]   # angle between the camera axis (+Z) and up
        if abs(cosine) > 0.95:
            continue
        axis = np.array([0.0, 0.0, 1.0]) - cosine * up
        axis /= np.linalg.norm(axis)
        angle = np.degrees(np.arctan2(front @ np.cross(up, axis), front @ axis))
        k = int(np.round(angle / BIN_SIZE)) % NUM_BINS
        weight = np.sqrt(1 - cosine ** 2)
        total += weight * (probs[k - 1] + probs[k] + probs[(k + 1) % NUM_BINS])
        total_weight += weight
    return total / total_weight if total_weight > 0 else None
