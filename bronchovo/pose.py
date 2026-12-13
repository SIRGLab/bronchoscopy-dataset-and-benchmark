"""Two-view relative pose and the JMRR failure taxonomy."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import angle_between_deg, rotation_error_deg

MIN_KEYPOINTS = 10
MIN_MATCHES = 10
MIN_INLIERS = 5

# outcome codes
OK, DETECTION_FAIL, MATCHING_FAIL, RANSAC_FAIL = 0, 1, 2, 3
OUTCOME_NAMES = {OK: "estimated", DETECTION_FAIL: "detection failure",
                 MATCHING_FAIL: "matching failure", RANSAC_FAIL: "pose failure"}


@dataclass
class PoseResult:
    status: int
    R: np.ndarray
    t: np.ndarray
    n_matches: int
    n_inliers: int
    hom_rot_err: float = np.nan
    hom_trans_err: float = np.nan


def undistort(pts: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    if len(pts) == 0 or not np.any(dist):
        return pts.astype(np.float64)
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K).reshape(-1, 2)


def homography_errors(p0, p1, K, R_true, t_true):
    """Best (rotation, translation) angular error among homography decompositions.

    A pair is 'degenerate' in the JMRR sense when this succeeds while the
    essential-matrix pose fails: the scene is close to planar.
    """
    if len(p0) < 4:
        return np.nan, np.nan
    H, _ = cv2.findHomography(p0, p1, method=0)
    if H is None:
        return np.nan, np.nan
    _, Rs, Ts, _ = cv2.decomposeHomographyMat(H, K)
    best = (180.0, 180.0)
    for R, t in zip(Rs, Ts):
        a = float(rotation_error_deg(R, R_true))
        b = float(angle_between_deg(t.ravel(), t_true))
        if max(a, b) < max(best):
            best = (a, b)
    return best


def estimate_pose(n_kp0, n_kp1, p0, p1, K, dist, gt_rel=None, ransac_thresh: float = 0.5) -> PoseResult:
    """5-point essential matrix in RANSAC + cheirality (recoverPose).

    Returns R, t with x1 = R x0 + t and |t| = 1.
    """
    eye, zero = np.eye(3), np.zeros(3)
    if min(n_kp0, n_kp1) < MIN_KEYPOINTS:
        return PoseResult(DETECTION_FAIL, eye, zero, len(p0), 0)
    if len(p0) < MIN_MATCHES:
        return PoseResult(MATCHING_FAIL, eye, zero, len(p0), 0)
    p0 = undistort(p0, K, dist)
    p1 = undistort(p1, K, dist)
    E, mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=0.9999, threshold=ransac_thresh)
    if E is None or mask is None or int(mask.sum()) < MIN_INLIERS:
        return PoseResult(RANSAC_FAIL, eye, zero, len(p0), 0 if mask is None else int(mask.sum()))
    if E.shape[0] > 3:
        E = E[:3]
    inl = mask.ravel().astype(bool)
    n_good, R, t, _ = cv2.recoverPose(E, p0[inl], p1[inl], K)
    res = PoseResult(OK, R, t.ravel(), len(p0), int(inl.sum()))
    if gt_rel is not None:
        res.hom_rot_err, res.hom_trans_err = homography_errors(p0[inl], p1[inl], K, gt_rel[:3, :3], gt_rel[:3, 3])
    return res
