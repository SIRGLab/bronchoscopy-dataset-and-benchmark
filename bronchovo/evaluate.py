"""Run a matcher over all frame pairs (i, i+step) of a sequence."""
from __future__ import annotations

import time
from typing import Dict

import numpy as np

from .datasets import Sequence
from .geometry import angle_between_deg, relative_motion, rotation_error_deg
from .metrics import ate, compose_trajectory, rpe
from .pose import OK, estimate_pose


def evaluate_pairs(seq: Sequence, frames: np.ndarray, matcher, step: int = 1, stride: int = 1,
                   chunk: int = 32) -> Dict[str, np.ndarray]:
    n = min(len(frames), len(seq))
    idx = np.arange(0, n - step, stride)
    rec = {k: [] for k in ("i", "status", "n_matches", "n_inliers", "rot_err", "trans_err",
                           "hom_rot", "hom_trans", "R", "t")}
    match_time = 0.0
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        a = [frames[i] for i in ii]
        b = [frames[i + step] for i in ii]
        t0 = time.perf_counter()
        ms = matcher.match_pairs(a, b)
        match_time += time.perf_counter() - t0
        for i, m in zip(ii, ms):
            gt = relative_motion(seq.poses[i], seq.poses[i + step])
            r = estimate_pose(m.n_kp0, m.n_kp1, m.pts0, m.pts1, seq.K, seq.dist, gt_rel=gt)
            rec["i"].append(i)
            rec["status"].append(r.status)
            rec["n_matches"].append(r.n_matches)
            rec["n_inliers"].append(r.n_inliers)
            if r.status == OK:
                rec["rot_err"].append(float(rotation_error_deg(r.R, gt[:3, :3])))
                rec["trans_err"].append(float(angle_between_deg(r.t, gt[:3, 3])))
            else:
                rec["rot_err"].append(np.nan)
                rec["trans_err"].append(np.nan)
            rec["hom_rot"].append(r.hom_rot_err)
            rec["hom_trans"].append(r.hom_trans_err)
            rec["R"].append(r.R)
            rec["t"].append(r.t)
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["match_fps"] = np.array(len(idx) / max(match_time, 1e-9))
    out["step"] = np.array(step)
    return out


def trajectory_metrics(seq: Sequence, pairs: Dict[str, np.ndarray]):
    """IROS VO protocol from step-1 pair results: trajectory, ATE, RPE, tracked %."""
    assert int(pairs["step"]) == 1
    n = len(pairs["i"]) + 1
    Q = seq.poses[:n]
    steps = np.linalg.norm(Q[1:, :3, 3] - Q[:-1, :3, 3], axis=1)
    ok = pairs["status"] == OK
    P = compose_trajectory(pairs["R"], pairs["t"], ok, steps, Q[0])
    m = {"tracked": float(ok.mean() * 100)}
    m.update(ate(Q, P))
    m.update(rpe(Q, P))
    return m, Q, P
