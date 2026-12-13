import json
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bronchovo as bv  # noqa: E402
from bronchovo.geometry import inv_pose, make_pose, quat_to_rot  # noqa: E402
from bronchovo.pose import OK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)


def random_rot(n=None):
    q = rng.normal(size=(4,) if n is None else (n, 4))
    return quat_to_rot(q)


def random_walk(n=120):
    T = [np.eye(4)]
    for _ in range(n - 1):
        R = bv.euler_xyz_deg_to_rot(rng.uniform(-2, 2, 3))
        T.append(T[-1] @ make_pose(R, rng.uniform(-0.5, 0.5, 3) + [0, 0, 1]))
    return np.stack(T)


def test_umeyama_recovers_similarity():
    R, s, t = random_rot(), 1.7, np.array([3.0, -2.0, 5.0])
    X = rng.normal(size=(40, 3)) * 10
    Y = s * X @ R.T + t
    s2, R2, t2 = bv.umeyama(X, Y)
    assert abs(s2 - s) < 1e-9
    assert bv.rotation_error_deg(R2, R) < 1e-6
    assert np.allclose(t2, t)


def test_procrustes_rotation():
    R = random_rot()
    A = rng.normal(size=(7, 3))
    assert bv.rotation_error_deg(bv.procrustes_rotation(A, A @ R.T), R) < 1e-4


def test_ate_rpe_zero_for_similar_trajectory():
    Q = random_walk()
    S = make_pose(random_rot(), [1, 2, 3])
    P = S @ Q
    P[:, :3, 3] *= 0.3
    assert bv.ate(Q, P)["ate_rmse"] < 1e-8
    r = bv.rpe(Q, Q)
    assert r["rpe_trans_rmse"] < 1e-12 and r["rpe_rot_mean"] < 1e-5


def test_compose_trajectory_from_exact_motions():
    Q = random_walk(60)
    rel = np.stack([bv.relative_motion(Q[i], Q[i + 1]) for i in range(len(Q) - 1)])
    steps = np.linalg.norm(rel[:, :3, 3], axis=1)
    t_unit = rel[:, :3, 3] / steps[:, None]
    P = bv.compose_trajectory(rel[:, :3, :3], t_unit, np.ones(len(rel), bool), steps, Q[0])
    assert np.allclose(P, Q, atol=1e-9)


def test_two_view_pose_on_synthetic_scene():
    K = bv.K_LUNG
    X = rng.uniform([-30, -30, 40], [30, 30, 90], size=(300, 3))
    R = bv.euler_xyz_deg_to_rot([3, -4, 6])
    t = np.array([2.0, -1.0, 4.0])
    X1 = X @ R.T + t

    def proj(P):
        p = P @ K.T
        return (p[:, :2] / p[:, 2:]).astype(np.float32)

    gt = make_pose(R, t)
    r = bv.estimate_pose(300, 300, proj(X), proj(X1), K, np.zeros(5), gt_rel=gt)
    assert r.status == OK
    assert bv.rotation_error_deg(r.R, R) < 0.2
    assert bv.angle_between_deg(r.t, t) < 1.0


def test_failure_categories_sum_to_100():
    n = 200
    status = rng.integers(0, 4, n)
    e = rng.uniform(0, 60, (4, n))
    c = bv.failure_categories(status, *e)
    assert abs(sum(c.values()) - 100) < 1e-9


def test_success_curve_monotone():
    e = rng.uniform(0, 40, 500)
    e[::7] = np.nan
    c = bv.success_curve(e)
    assert np.all(np.diff(c) >= 0) and c[-1] <= 100


def _write_traj(path, T):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    np.savetxt(path, np.column_stack([np.arange(len(T)), T[:, :3, 3], q]))


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "cpp", "build", "bronchovo_eval")),
                    reason="C++ CLI not built (cpp/build.sh)")
def test_cpp_cli_matches_python(tmp_path):
    Q = random_walk(150)
    noise = np.stack([make_pose(bv.euler_xyz_deg_to_rot(rng.normal(0, 1, 3)), rng.normal(0, 0.3, 3))
                      for _ in range(len(Q))])
    P = make_pose(random_rot(), [4, 5, 6]) @ Q @ noise
    _write_traj(tmp_path / "gt.txt", Q)
    _write_traj(tmp_path / "est.txt", P)
    out = subprocess.run([os.path.join(ROOT, "cpp", "build", "bronchovo_eval"), str(tmp_path / "gt.txt"),
                          str(tmp_path / "est.txt")], capture_output=True, text=True, check=True).stdout
    c = json.loads(out)
    Q2 = make_pose(quat_to_rot(np.loadtxt(tmp_path / "gt.txt")[:, 4:]), np.loadtxt(tmp_path / "gt.txt")[:, 1:4])
    P2 = make_pose(quat_to_rot(np.loadtxt(tmp_path / "est.txt")[:, 4:]), np.loadtxt(tmp_path / "est.txt")[:, 1:4])
    py = {**bv.ate(Q2, P2), **bv.rpe(Q2, P2)}
    for k in ("ate_rmse", "rpe_trans_rmse", "rpe_rot_mean", "rpe_rot_std"):
        assert abs(c[k] - py[k]) < 1e-6 * max(1.0, abs(py[k])), k
