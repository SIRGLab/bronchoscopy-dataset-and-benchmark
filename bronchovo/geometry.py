"""Rigid-body helpers shared by both benchmarks.

Poses are 4x4 homogeneous matrices T_wc that map camera coordinates to world
coordinates. The relative motion between frames i and j in the convention
returned by ``cv2.recoverPose`` (x_j = R x_i + t) is ``inv(T_j) @ T_i``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def quat_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    """Quaternion(s) in (qx, qy, qz, qw) order to rotation matrices."""
    return Rotation.from_quat(np.asarray(q_xyzw, dtype=float)).as_matrix()


def euler_xyz_deg_to_rot(rpy_deg: np.ndarray) -> np.ndarray:
    """Roll/pitch/yaw in degrees (scipy 'xyz' convention, as in the lung CSVs)."""
    return Rotation.from_euler("xyz", np.asarray(rpy_deg, dtype=float), degrees=True).as_matrix()


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    if R.ndim == 2:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T
    T = np.tile(np.eye(4), (R.shape[0], 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T


def inv_pose(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Ti = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    Ti[..., 3, 3] = 1.0
    return Ti


def relative_motion(T_i: np.ndarray, T_j: np.ndarray) -> np.ndarray:
    """[R|t] such that x_j = R x_i + t (camera-i to camera-j coordinates)."""
    return inv_pose(T_j) @ T_i


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Geodesic angle of rotation matrix R, eq. (3) of the JMRR paper."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def rotation_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """theta_rot = acos((trace(R_est R_true^T) - 1) / 2)."""
    return rotation_angle_deg(R_est @ np.swapaxes(R_true, -1, -2))


def angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """theta_trans = acos(v1 . v2 / (|v1| |v2|)), eq. (4) of the JMRR paper."""
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    c = np.sum(v1 * v2, axis=-1) / np.maximum(n, 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity dst ~ s R src + t (Kabsch-Umeyama).

    Used for the EM-to-camera calibration of eq. (1) in the IROS paper and for
    trajectory alignment in the ATE of eq. (4).
    Returns (s, R, t).
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = xd.T @ xs / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = (xs ** 2).sum() / src.shape[0]
        s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def procrustes_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum ||R a_k - b_k||^2 (orthogonal Procrustes).

    Used for the EMT-to-camera rotation in the JMRR calibration.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    U, _, Vt = np.linalg.svd(B.T @ A)
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt)) or 1.0
    return U @ S @ Vt
