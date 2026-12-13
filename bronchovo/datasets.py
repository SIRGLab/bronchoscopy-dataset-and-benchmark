"""Loaders for the two bronchoscopy datasets.

* IROS 2023 dataset (``dataset/``): 34 videos ``<name>.mp4`` with ground truth
  ``<name>.txt``; each row is ``frame x y z qx qy qz qw`` (mm), camera pose in
  the EM-tracker frame after hand-eye calibration.
* JMRR 2024 lung dataset (``data/{1,2,3}/``): ``imgs/<k>.jpg`` with
  ``emt_transformed.csv`` (``X Y Z`` in mm, ``Roll Pitch Yaw`` in degrees,
  already expressed for the camera and starting at the origin).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from glob import glob
from typing import Iterator, List, Optional

import cv2
import numpy as np

from .geometry import euler_xyz_deg_to_rot, make_pose, quat_to_rot

# Intrinsics: Ambu aScope 4, 480x480 @ 15 Hz.
K_IROS = np.array([[447.679, 0.0, 252.560], [0.0, 448.768, 233.659], [0.0, 0.0, 1.0]])
DIST_IROS = np.array([0.02373, -0.32043, 0.0, 0.0, 0.0])
K_LUNG = np.array([[456.558777441547, 0.0, 257.333104219938],
                   [0.0, 452.348350048387, 256.926917124585],
                   [0.0, 0.0, 1.0]])
DIST_LUNG = np.array([-0.0033, -0.2590, 0.0, 0.0, 0.0])

FPS = 15.0


@dataclass
class Sequence:
    name: str
    group: str                 # phantom-easy, phantom-difficult, ex-vivo, dynamic, lung
    poses: np.ndarray          # (N, 4, 4) T_wc in mm
    K: np.ndarray
    dist: np.ndarray
    video: Optional[str] = None
    images: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.poses)

    def frames(self, gray: bool = True) -> Iterator[np.ndarray]:
        if self.video is not None:
            cap = cv2.VideoCapture(self.video)
            n = 0
            while n < len(self.poses):
                ok, img = cap.read()
                if not ok:
                    break
                n += 1
                yield cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray else img
            cap.release()
        else:
            for p in self.images:
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
                yield img

    def load_frames(self, gray: bool = True) -> np.ndarray:
        return np.stack(list(self.frames(gray)))


def _iros_group(name: str) -> str:
    if name.startswith("stable"):
        return "phantom-difficult" if name.endswith("dif_1") else "phantom-easy"
    if name.startswith("real"):
        return "ex-vivo"
    return "dynamic"


def load_iros_sequence(root: str, name: str) -> Sequence:
    gt = np.loadtxt(os.path.join(root, name + ".txt"))
    poses = make_pose(quat_to_rot(gt[:, 4:8]), gt[:, 1:4])
    return Sequence(name=name, group=_iros_group(name), poses=poses, K=K_IROS, dist=DIST_IROS,
                    video=os.path.join(root, name + ".mp4"))


def list_iros_sequences(root: str) -> List[str]:
    return sorted(os.path.basename(p)[:-4] for p in glob(os.path.join(root, "*.mp4")))


def load_lung_sequence(root: str, name: str) -> Sequence:
    import pandas as pd

    folder = os.path.join(root, str(name))
    df = pd.read_csv(os.path.join(folder, "emt_transformed.csv"), index_col=0)
    imgs = {int(re.sub(r"\D", "", os.path.basename(p))): p
            for p in glob(os.path.join(folder, "imgs", "*.jpg"))}
    idx = [i for i in df.index if i in imgs]
    df = df.loc[idx]
    R = euler_xyz_deg_to_rot(df[["Roll", "Pitch", "Yaw"]].to_numpy())
    poses = make_pose(R, df[["X", "Y", "Z"]].to_numpy())
    return Sequence(name=f"lung_{name}", group="lung", poses=poses, K=K_LUNG, dist=DIST_LUNG,
                    images=[imgs[i] for i in idx])


def list_lung_sequences(root: str) -> List[str]:
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "imgs")))
