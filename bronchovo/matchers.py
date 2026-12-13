"""Feature detectors and matchers evaluated in both papers.

Every matcher exposes ``match_pairs(imgs0, imgs1) -> list[PairMatch]`` on
grayscale uint8 images. Handcrafted descriptors use brute-force KNN (k=2)
with Lowe's ratio test (0.75), as in the papers; Shi-Tomasi corners are
tracked with pyramidal Lucas-Kanade (the pySLAM Shi-Tomasi tracker); LoFTR
and SuperPoint+SuperGlue are dense/learned matchers running on the GPU.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence

import cv2
import numpy as np

RATIO = 0.75


@dataclass
class PairMatch:
    pts0: np.ndarray      # (M, 2) pixel coordinates in image 0
    pts1: np.ndarray      # (M, 2) pixel coordinates in image 1
    n_kp0: int
    n_kp1: int


class DescriptorMatcher:
    """OpenCV detector/descriptor + BF-KNN + ratio test.

    Detector thresholds are lowered from the OpenCV defaults (SIFT contrast
    0.01, FAST 5, AKAZE 1e-4, BRISK 10) so that the low-texture airway images
    still yield keypoints, similar to the adaptive FAST threshold of ORB-SLAM2.
    """

    def __init__(self, method: str, n_features: int = 2000):
        self.method = method
        self.extractor = None
        if method == "orb":
            self.detector = cv2.ORB_create(nfeatures=n_features, fastThreshold=5, edgeThreshold=15)
            norm = cv2.NORM_HAMMING
        elif method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.01)
            norm = cv2.NORM_L2
        elif method == "akaze":
            self.detector = cv2.AKAZE_create(threshold=1e-4)
            norm = cv2.NORM_HAMMING
        elif method == "brisk":
            self.detector = cv2.BRISK_create(thresh=10)
            norm = cv2.NORM_HAMMING
        elif method == "freak":
            self.detector = cv2.BRISK_create(thresh=10)
            self.extractor = cv2.xfeatures2d.FREAK_create()
            norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"unknown descriptor method {method!r}")
        self.bf = cv2.BFMatcher(norm)
        self._cache: Dict[int, tuple] = {}

    def features(self, img: np.ndarray):
        key = id(img)
        if key in self._cache and self._cache[key][0] is img:
            return self._cache[key][1]
        if self.extractor is None:
            kps, des = self.detector.detectAndCompute(img, None)
        else:
            kps = self.detector.detect(img, None)
            kps, des = self.extractor.compute(img, kps)
        pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (img, (pts, des))
        return pts, des

    def match_pairs(self, imgs0: Sequence[np.ndarray], imgs1: Sequence[np.ndarray]) -> List[PairMatch]:
        out = []
        for a, b in zip(imgs0, imgs1):
            p0, d0 = self.features(a)
            p1, d1 = self.features(b)
            if d0 is None or d1 is None or len(p0) < 2 or len(p1) < 2:
                out.append(PairMatch(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), len(p0), len(p1)))
                continue
            knn = self.bf.knnMatch(d0, d1, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
            i0 = np.array([m.queryIdx for m in good], dtype=int)
            i1 = np.array([m.trainIdx for m in good], dtype=int)
            out.append(PairMatch(p0[i0].reshape(-1, 2), p1[i1].reshape(-1, 2), len(p0), len(p1)))
        return out


class ShiTomasiKLT:
    """Shi-Tomasi corners tracked with pyramidal LK and a forward-backward check."""

    method = "shitomasi"

    def __init__(self, n_features: int = 1000):
        self.n = n_features
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def match_pairs(self, imgs0, imgs1) -> List[PairMatch]:
        out = []
        for a, b in zip(imgs0, imgs1):
            c = cv2.goodFeaturesToTrack(a, maxCorners=self.n, qualityLevel=0.01, minDistance=7, blockSize=7)
            if c is None:
                out.append(PairMatch(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), 0, 0))
                continue
            p0 = c.reshape(-1, 1, 2).astype(np.float32)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **self.lk)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **self.lk)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            out.append(PairMatch(p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok], len(p0), len(p0)))
        return out


class LoFTRMatcher:
    """Detector-free dense matcher (kornia LoFTR, outdoor weights as in the JMRR code)."""

    method = "loftr"

    def __init__(self, device: str = "cuda", batch: int = 8, conf: float = 0.0):
        import torch
        from kornia.feature import LoFTR

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.net = LoFTR(pretrained="outdoor").eval().to(self.device)
        self.batch = batch
        self.conf = conf

    def match_pairs(self, imgs0, imgs1) -> List[PairMatch]:
        torch = self.torch
        out: List[PairMatch] = []
        for s in range(0, len(imgs0), self.batch):
            a = np.stack(imgs0[s:s + self.batch])
            b = np.stack(imgs1[s:s + self.batch])
            with torch.inference_mode(), torch.autocast(self.device, enabled=self.device == "cuda"):
                ta = torch.from_numpy(a).to(self.device)[:, None].float() / 255.0
                tb = torch.from_numpy(b).to(self.device)[:, None].float() / 255.0
                r = self.net({"image0": ta, "image1": tb})
            k0 = r["keypoints0"].float().cpu().numpy()
            k1 = r["keypoints1"].float().cpu().numpy()
            bi = r["batch_indexes"].cpu().numpy()
            cf = r["confidence"].float().cpu().numpy()
            for j in range(len(a)):
                m = (bi == j) & (cf >= self.conf)
                out.append(PairMatch(k0[m], k1[m], int(m.sum()), int(m.sum())))
        return out


class SuperPointSuperGlue:
    """SuperPoint + SuperGlue (indoor weights, match threshold 0.2, as in the JMRR code).

    Needs the ``SuperGluePretrainedNetwork`` submodule (or ``SUPERGLUE_PATH``).
    """

    method = "superglue"

    def __init__(self, device: str = "cuda", path: str | None = None):
        import torch

        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = path or os.environ.get("SUPERGLUE_PATH",
                                      os.path.join(here, "jmrr2024_pose_estimation", "SuperGluePretrainedNetwork"))
        if path not in sys.path:
            sys.path.insert(0, path)
        from models.matching import Matching  # type: ignore

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        cfg = {"superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": -1},
               "superglue": {"weights": "indoor", "sinkhorn_iterations": 20, "match_threshold": 0.2}}
        self.net = Matching(cfg).eval().to(self.device)
        self._cache: Dict[int, tuple] = {}

    def _sp(self, img):
        key = id(img)
        if key in self._cache and self._cache[key][0] is img:
            return self._cache[key][1]
        t = self.torch.from_numpy(img).to(self.device)[None, None].float() / 255.0
        d = self.net.superpoint({"image": t})
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (img, (t, d))
        return t, d

    def match_pairs(self, imgs0, imgs1) -> List[PairMatch]:
        out = []
        with self.torch.inference_mode():
            for a, b in zip(imgs0, imgs1):
                ta, da = self._sp(a)
                tb, db = self._sp(b)
                data = {"image0": ta, "image1": tb}
                data.update({k + "0": v for k, v in da.items()})
                data.update({k + "1": v for k, v in db.items()})
                p = self.net(data)
                k0 = data["keypoints0"][0].cpu().numpy()
                k1 = data["keypoints1"][0].cpu().numpy()
                m = p["matches0"][0].cpu().numpy()
                v = m > -1
                out.append(PairMatch(k0[v].astype(np.float32), k1[m[v]].astype(np.float32), len(k0), len(k1)))
        return out


METHODS = ["orb", "sift", "akaze", "brisk", "freak", "shitomasi", "superglue", "loftr"]
LABELS = {"orb": "ORB", "sift": "SIFT", "akaze": "AKAZE", "brisk": "BRISK", "freak": "FREAK",
          "shitomasi": "Shi-Tomasi", "superglue": "SuperPoint+SuperGlue", "loftr": "LoFTR"}


def make_matcher(method: str, **kw):
    if method in ("orb", "sift", "akaze", "brisk", "freak"):
        return DescriptorMatcher(method)
    if method == "shitomasi":
        return ShiTomasiKLT()
    if method == "loftr":
        return LoFTRMatcher(**kw)
    if method == "superglue":
        return SuperPointSuperGlue(**kw)
    raise ValueError(method)
