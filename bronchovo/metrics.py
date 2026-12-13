"""Evaluation metrics of both papers.

IROS 2023 (trajectory level)
    RPE, eq. (2)-(3):  E_t = (Q_t^-1 Q_{t+1})^-1 (P_t^-1 P_{t+1}),
                       RMSE of trans(E_t); rotation error as mean +- std (deg).
    ATE, eq. (4)-(5):  F_t = Q_t^-1 S P_t with S the least-squares similarity,
                       RMSE of trans(F_t).
JMRR 2024 (pair level)
    theta_rot, eq. (3), theta_trans, eq. (4); a pair is accurate at threshold
    tau when max(theta_rot, theta_trans) < tau.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .geometry import inv_pose, make_pose, rotation_angle_deg, umeyama
from .pose import DETECTION_FAIL, MATCHING_FAIL, OK, RANSAC_FAIL


def rpe(Q: np.ndarray, P: np.ndarray, delta: int = 1) -> Dict[str, float]:
    dQ = inv_pose(Q[:-delta]) @ Q[delta:]
    dP = inv_pose(P[:-delta]) @ P[delta:]
    E = inv_pose(dQ) @ dP
    te = np.linalg.norm(E[:, :3, 3], axis=1)
    re = rotation_angle_deg(E[:, :3, :3])
    return {"rpe_trans_rmse": float(np.sqrt(np.mean(te ** 2))),
            "rpe_rot_mean": float(np.mean(re)), "rpe_rot_std": float(np.std(re))}


def align_sim3(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Return S P with S the similarity aligning the positions of P to Q."""
    s, R, t = umeyama(P[:, :3, 3], Q[:, :3, 3], with_scale=True)
    out = P.copy()
    out[:, :3, 3] = (s * (R @ P[:, :3, 3].T)).T + t
    out[:, :3, :3] = R @ P[:, :3, :3]
    return out


def ate(Q: np.ndarray, P: np.ndarray) -> Dict[str, float]:
    SP = align_sim3(Q, P)
    F = inv_pose(Q) @ SP
    e = np.linalg.norm(F[:, :3, 3], axis=1)
    return {"ate_rmse": float(np.sqrt(np.mean(e ** 2)))}


def compose_trajectory(R_est, t_est, ok, gt_steps: np.ndarray, T0: np.ndarray) -> np.ndarray:
    """Chain frame-to-frame estimates into camera poses.

    (R, t) maps camera-i into camera-(i+1) coordinates with |t| = 1; the metric
    step length is taken from the ground truth, as in the IROS benchmark.
    Frames whose pose could not be estimated keep the previous pose.
    """
    P = [T0]
    for R, t, k, s in zip(R_est, t_est, ok, gt_steps):
        if k:
            rel = inv_pose(make_pose(R, t * s))
        else:
            rel = np.eye(4)
        P.append(P[-1] @ rel)
    return np.stack(P)


THRESHOLDS = np.arange(5, 31, 1)


def success_curve(err_max: np.ndarray, thresholds=THRESHOLDS) -> np.ndarray:
    e = np.nan_to_num(err_max, nan=1e9)
    return np.array([(e < th).mean() * 100.0 for th in thresholds])


def failure_categories(status, rot_err, trans_err, hom_rot, hom_trans, tau: float = 20.0) -> Dict[str, float]:
    status = np.asarray(status)
    emax = np.nan_to_num(np.maximum(rot_err, trans_err), nan=1e9)
    hmax = np.nan_to_num(np.maximum(hom_rot, hom_trans), nan=1e9)
    acc = (status == OK) & (emax < tau)
    deg = (status == OK) & ~acc & (hmax < tau)
    pose = ((status == OK) & ~acc & ~deg) | (status == RANSAC_FAIL)
    n = max(len(status), 1)
    return {"accurate": acc.sum() / n * 100, "degeneracy": deg.sum() / n * 100,
            "pose failure": pose.sum() / n * 100,
            "matching failure": (status == MATCHING_FAIL).sum() / n * 100,
            "detection failure": (status == DETECTION_FAIL).sum() / n * 100}
