# Bronchoscopy Visual Odometry: Datasets and Benchmark

![hero](figures/hero.png)

This repository holds the **datasets and code of two papers** from the
[SIRG Lab](https://github.com/SIRGLab), University of Edinburgh, on camera-based tracking of a
bronchoscope inside the lungs. It also contains a **unified benchmark** (Python package
`bronchovo` with a C++ metrics library) that runs the evaluation protocols of both papers on
both datasets.

| | Paper | Dataset | Original code |
|---|---|---|---|
| **IROS 2023** | J. Deng, P. Li, K. Dhaliwal, C. X. Lu\*, M. Khadem\*, **Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark**, IEEE/RSJ IROS 2023, pp. 6557–6564 · [DOI](https://doi.org/10.1109/IROS55552.2023.10342034) · [PDF](https://www.pure.ed.ac.uk/ws/files/368239029/Feature_based_Visual_Odometry_DENG_DOA21062023_AFV_CC_BY.pdf) | 34 videos, ~20k frames, lung phantom + ex-vivo human lung · [download (80 MB)](https://drive.google.com/file/d/14soSsB31I5waH1K0e7JrVidZ5pnFoUIs/view?usp=sharing) | [`iros2023_vo_benchmark/`](iros2023_vo_benchmark) |
| **JMRR 2024** | E. Mackutė, A. Abdalla, S. Dickson, K. Dhaliwal, M. Khadem, **On Challenges of Monocular Pose Estimation for Endoluminal Navigation**, *J. Medical Robotics Research* 9(3-4), 2440009, 2024 · [DOI](https://doi.org/10.1142/S2424905X24400099) · [PDF](https://www.pure.ed.ac.uk/ws/files/418123267/On_Challenges_MAKUTE_DOA20012024_AFV_CC_BY.pdf) | 3 ex-vivo human-lung videos, 5482 frames · [download (145 MB)](https://drive.google.com/file/d/1nO_iRYvd9C7bTg2nVNVcc7umLQi7nHYE/view?usp=sharing) | [`jmrr2024_pose_estimation/`](jmrr2024_pose_estimation) |

\* equal senior authorship. The JMRR code was previously published as
[SIRGLab/Lung-Odometry-Dataset](https://github.com/SIRGLab/Lung-Odometry-Dataset); its full
history is merged here.

---

## Contents

- [Datasets](#datasets)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Methods and metrics](#methods-and-metrics)
- [Results: unified benchmark](#results-unified-benchmark)
- [Results reported in the papers](#results-reported-in-the-papers)
- [C++ library](#c-library)
- [Citation](#citation)

---

## Datasets

| | IROS 2023 | JMRR 2024 |
|---|---|---|
| Scenes | Koken lung phantom (static and breathing motion) and mechanically ventilated ex-vivo human lungs | ex-vivo human lungs |
| Sequences / frames | 34 / 19,753 (with ground truth) | 3 / 5,482 (6.13 min) |
| Camera | Ambu aScope 4, 480×480 at 15 Hz | Ambu aScope 4, 480×480 at 15 Hz |
| Ground truth | NDI Aurora EM tracker (0.8 mm), hand-eye calibrated with an AprilTag tunnel (Kabsch–Umeyama) | NDI Aurora EM tracker, EM-to-camera rotation from an ArUco rig (Procrustes; 3.26 mm, 5.34°) |
| Format | `<seq>.mp4` + `<seq>.txt` rows `frame x y z qx qy qz qw` (mm) | `imgs/<k>.jpg` + `emt_transformed.csv` (`X Y Z` mm, `Roll Pitch Yaw` deg, camera frame) |
| Sequence groups | `stable_*_dif_0` phantom easy · `stable_*_dif_1` phantom difficult · `dynamic_*` phantom with breathing motion · `real_*` ex-vivo lung | `1`, `2`, `3` |

<p align="center">
  <img src="figures/paper/iros_setup.png" width="54%">
  <img src="figures/paper/jmrr_setup.png" width="44%">
</p>
<p align="center"><em>Left: data collection in the lung phantom and the ventilated ex-vivo human lung, with example
frames (IROS 2023, Fig. 1). Right: bronchoscope with EM sensor and the ArUco calibration rig (JMRR 2024, Fig. 2).
Both figures are reproduced from the CC BY open-access versions of the papers.</em></p>

Unpack both downloads into `datasets/`:

```
datasets/
├── iros2023/   stable_seq_000_part_0_dif_0.mp4, stable_seq_000_part_0_dif_0.txt, ...
└── jmrr2024/   1/imgs, 1/emt_transformed.csv, 2/..., 3/...
```

## Repository layout

```
bronchovo/                  unified Python package (both datasets, both protocols)
│   datasets.py             loaders and camera intrinsics for both datasets
│   matchers.py             ORB, SIFT, AKAZE, BRISK, FREAK, Shi-Tomasi/KLT, SuperPoint+SuperGlue, LoFTR
│   pose.py                 5-point essential matrix in RANSAC, recoverPose, homography degeneracy check
│   metrics.py              RPE / ATE (IROS), angular errors, success curves, failure taxonomy (JMRR)
│   geometry.py             SE(3), quaternions, Kabsch–Umeyama and Procrustes alignment
│   evaluate.py             pair evaluation and VO trajectory composition
cpp/                        C++17 metrics library, `bronchovo_eval` CLI and tests
scripts/                    run_benchmark.py, make_figures.py, make_hero.py
tests/                      pytest suite (includes C++/Python parity)
results/                    summary.json, ate_per_sequence.json
figures/                    benchmark figures
iros2023_vo_benchmark/      original IROS 2023 pipeline (pySLAM-based)
jmrr2024_pose_estimation/   original JMRR 2024 code and demo notebook
```

## Quick start

```bash
pip install -r requirements.txt            # or: pip install -e .[learned,test]
git submodule update --init jmrr2024_pose_estimation/SuperGluePretrainedNetwork   # SuperPoint+SuperGlue weights

# run every method on both datasets (raw per-pair results -> results/raw)
python scripts/run_benchmark.py --iros datasets/iros2023 --lung datasets/jmrr2024 --stride-long 2

# tables and figures
python scripts/make_figures.py --iros datasets/iros2023 --lung datasets/jmrr2024
python scripts/make_hero.py    --iros datasets/iros2023 --lung datasets/jmrr2024

pytest -q tests
```

Python API:

```python
import bronchovo as bv

seq = bv.load_lung_sequence("datasets/jmrr2024", "1")          # or bv.load_iros_sequence(...)
frames = seq.load_frames()
pairs = bv.evaluate_pairs(seq, frames, bv.make_matcher("loftr"), step=1)
metrics, gt_traj, vo_traj = bv.trajectory_metrics(seq, pairs)   # tracked %, ATE, RPE
print(metrics)
```

## Methods and metrics

**Front-ends.** ORB, SIFT, AKAZE, BRISK and BRISK+FREAK with brute-force KNN matching and Lowe's
ratio test (0.75); Shi-Tomasi corners tracked with pyramidal Lucas–Kanade (the pySLAM Shi-Tomasi
tracker); SuperPoint + SuperGlue (indoor weights, threshold 0.2); LoFTR (outdoor weights).
Detector thresholds of the handcrafted methods are lowered from the OpenCV defaults (SIFT contrast
0.01, FAST 5, AKAZE 1e-4, BRISK 10) for the low-texture airway walls.

**Two-view geometry.** Matches are undistorted, the essential matrix is estimated with the
5-point algorithm in RANSAC (threshold 0.5 px, confidence 0.9999) and decomposed with the
cheirality check. A pair fails at *detection* (<10 keypoints), *matching* (<10 matches) or
*pose* (<5 RANSAC inliers).

**IROS 2023 protocol (trajectory).** Frame-to-frame motions are chained into a trajectory with the
metric step length taken from the EM ground truth. With ground-truth poses $Q_t$ and estimates $P_t$:

$$E_t = (Q_t^{-1}Q_{t+1})^{-1}(P_t^{-1}P_{t+1}),\qquad
\mathrm{RPE}_{trans} = \Big(\tfrac{1}{m}\textstyle\sum_t \lVert \mathrm{trans}(E_t)\rVert^2\Big)^{1/2}$$

$$F_t = Q_t^{-1} S P_t,\qquad \mathrm{ATE} = \Big(\tfrac{1}{n}\textstyle\sum_t \lVert \mathrm{trans}(F_t)\rVert^2\Big)^{1/2}$$

with $S$ the least-squares similarity (Umeyama). The rotational RPE is reported as mean ± std in degrees.

**JMRR 2024 protocol (pairs).** For frame pairs one frame apart and one second (15 frames) apart:

$$\theta_{rot} = \arccos\frac{\mathrm{tr}(R_{est}R_{true}^\top)-1}{2},\qquad
\theta_{trans} = \arccos\frac{t_{est}\cdot t_{true}}{\lVert t_{est}\rVert\,\lVert t_{true}\rVert}$$

A pair is *accurate* at threshold $\tau$ when $\max(\theta_{rot},\theta_{trans})<\tau$. At
$\tau=20°$ every pair falls in one category: accurate, *degeneracy* (essential-matrix pose wrong
but a homography decomposition is accurate, i.e. near-planar scene), pose failure, matching
failure or detection failure.

## Results: unified benchmark

All eight front-ends on all 37 sequences of both datasets: 25,198 consecutive pairs and 12,353
pairs one second apart per method.

### Visual odometry (IROS 2023 protocol)

![vo](figures/vo_tracking_ate.png)

Tracked frames (%) / ATE (mm), frame-weighted over the sequences of each group
(ATE shown for methods tracking at least half of the frames):

| Method | Phantom easy | Phantom difficult | Ex-vivo human lung | Phantom breathing | Ex-vivo lung (JMRR) |
|---|---|---|---|---|---|
| ORB | 71 / 9.8 | 82 / 16.5 | 56 / 12.7 | 63 / 37.4 | 63 / 38.5 |
| SIFT | 84 / 7.6 | 87 / 14.6 | 71 / 13.4 | 74 / 39.7 | 75 / 36.6 |
| AKAZE | 47 / – | 61 / 17.2 | 49 / – | 51 / 39.6 | 71 / 39.0 |
| BRISK | 8 / – | 22 / – | 11 / – | 13 / – | 28 / – |
| FREAK | 1 / – | 3 / – | 1 / – | 2 / – | 5 / – |
| Shi-Tomasi | 99 / 7.3 | 99 / 15.4 | 95 / 12.2 | 94 / 36.9 | 94 / 37.4 |
| SuperPoint+SuperGlue | 68 / 6.2 | 75 / 13.5 | 47 / – | 52 / 33.7 | 88 / 35.9 |
| **LoFTR** | **100 / 4.9** | **100** / 13.7 | **100 / 9.5** | **100** / 37.0 | **100 / 32.5** |

LoFTR is the only front-end that tracks every frame of every sequence and gives the lowest ATE in
the phantom and both ex-vivo groups, matching the conclusion of the IROS paper. Shi-Tomasi/KLT
is the strongest classical tracker (94–99 % of frames). Per-sequence ATE values are in
[`results/ate_per_sequence.json`](results/ate_per_sequence.json).

![traj](figures/trajectories.png)

### Relative pose accuracy (JMRR 2024 protocol)

![curves](figures/pose_success_curves.png)

Pairs with a pose estimate / accurate at 20° (%):

| Method | IROS data, 1 frame | IROS data, 1 s | Lung data, 1 frame | Lung data, 1 s |
|---|---|---|---|---|
| ORB | 73.2 / 4.6 | 33.7 / 2.6 | 63.2 / 3.4 | 32.7 / 3.5 |
| SIFT | 82.0 / 5.2 | 35.4 / 3.5 | 74.9 / 4.1 | 28.4 / 3.6 |
| AKAZE | 55.6 / 4.1 | 23.7 / 3.3 | 71.0 / 4.5 | 27.5 / 4.1 |
| BRISK | 16.8 / 1.3 | 5.1 / 0.4 | 28.1 / 1.5 | 6.8 / 0.3 |
| FREAK | 2.3 / 0.1 | 0.3 / 0.0 | 5.2 / 0.2 | 1.4 / 0.0 |
| Shi-Tomasi | 97.4 / 5.0 | 73.5 / 4.8 | 94.5 / 4.4 | 45.1 / 4.0 |
| SuperPoint+SuperGlue | 65.9 / 3.5 | 25.0 / 3.4 | 87.9 / 3.9 | 38.1 / 4.9 |
| **LoFTR** | **100 / 6.1** | **100 / 10.8** | **100 / 7.5** | **100 / 18.5** |

On the JMRR lung data with frames one second apart, LoFTR gives an accurate pose for 18.5 % of
pairs, in line with the 19.3 % reported in the paper, while every other method stays at or below
5 %. The median rotation error of LoFTR on these pairs is 9.8°, and the translation direction is
the dominant error source (median 51°): the narrow, smooth airway gives weak parallax.

![failures](figures/failure_modes.png)

The failure taxonomy reproduces the JMRR analysis: handcrafted detectors and SuperPoint fail
mostly at detection or matching on the smooth airway walls, whereas LoFTR always finds matches;
its remaining errors are wrong poses from weak geometry, and about 10 % of pairs are near-planar
(degenerate) scenes.

![matches](figures/example_matches.png)

Matching throughput (480×480 frame pairs per second; ORB/BRISK/FREAK ~310–340, SIFT ~27, AKAZE ~41,
Shi-Tomasi ~77, SuperPoint+SuperGlue ~57 and LoFTR ~60 on an RTX 5090 with batch-8 inference):

![speed](figures/speed.png)

## Results reported in the papers

**IROS 2023, Table II – tracked frames (%)**

| Sequence | ORB | SIFT | Shi-Tomasi | SuperPoint | LoFTR |
|---|---|---|---|---|---|
| Colon | 99.79 | 98.64 | 100 | 98.11 | 100 |
| Stomach | 99.81 | 96.71 | 100 | 97.77 | 100 |
| Synthetic colon | 99.8 | 59.67 | 100 | 100 | 100 |
| Model lung easy | 21.75 | 0.75 | 100 | 91.50 | 100 |
| Model lung difficult | 25.00 | 6.78 | 100 | 75.57 | 100 |
| Real lung seq 1 | 22.97 | 14.86 | 100 | 69.23 | 100 |
| Real lung seq 2 | 19.23 | 5.77 | 100 | 69.23 | 100 |
| Real lung seq 3 | 0 | 0 | 100 | 55.22 | 100 |

**IROS 2023, Table III – ATE (mm) / RPE translation (mm) / RPE rotation (deg)**

| Sequence | Shi-Tomasi | LoFTR |
|---|---|---|
| Colon | 167.78 / 2.44 / 25.23±61.49 | 159.66 / 2.15 / 18.16±52.89 |
| Stomach | 105.86 / 1.66 / 22.30±58.23 | 77.94 / 1.65 / 15.15±48.2 |
| Synthetic colon | 114.06 / 0.47 / 0.84±1.23 | 24.03 / 0.13 / 0.24±0.18 |
| Model lung easy 1 | 18.94 / 0.44 / 2.06±6.19 | 20.46 / 0.45 / 2.14±12.68 |
| Model lung difficult 1 | 118.12 / 1.71 / 8.78±18.56 | 97.64 / 1.70 / 4.82±10.47 |
| Real lung 1 | 14.64 / 0.64 / 4.48±16.01 | 5.16 / 0.56 / 2.35±2.38 |
| Real lung 2 | 5.34 / 0.93 / 5.17±8.37 | 11.72 / 0.95 / 3.46±3.38 |
| Real lung 3 | 49.77 / 2.46 / 8.44±10.91 | 15.24 / 2.29 / 4.47±3.04 |

SuperPoint on the synthetic colon: 170.63 / 0.62 / 1.31±1.43. Speed (FPS, Table IV): ORB 167.70,
SIFT 27.11, Shi-Tomasi 69.07, SuperPoint 34.49, LoFTR 5.72.

**JMRR 2024, Tables 1–2 – pairs with a pose estimate (%)** (KITTI / HyperKvasir / bronchoscopy)

| Method | 1 frame apart | 1 s apart |
|---|---|---|
| SIFT | 100 / 92.6 / 10.1 | 100 / 58.5 / 1.8 |
| ORB | 100 / 86.4 / 11.3 | 97.5 / 28.2 / 2.0 |
| AKAZE | 100 / 74.9 / 7.3 | 99.3 / 9.6 / 1.0 |
| BRISK | 100 / 81.8 / 2.2 | 100 / 21.7 / 0.9 |
| FREAK | 100 / 77.4 / 0.4 | 100 / 25.7 / 0.0 |
| SuperPoint+SuperGlue | 100 / 90.6 / 95.9 | 99.5 / 76.0 / 54.4 |
| LoFTR | 100 / 100 / 100 | 100 / 99.9 / 100 |

Accurate poses on bronchoscopy: LoFTR 19.3 %, SuperPoint+SuperGlue 6.2 %, handcrafted < 0.1 %.
Planar degeneracy: SuperPoint 13.6 %, LoFTR 17.8 %.

## C++ library

`cpp/` implements the evaluation core in dependency-free C++17: SE(3) algebra, quaternion and
Euler conversions, a closed-form 3×3 SVD (Jacobi), Kabsch–Umeyama alignment, RPE, ATE,
angular errors and success curves, plus a command-line evaluator.

```bash
cd cpp && ./build.sh                        # or: cmake -B build && cmake --build build
./build/bronchovo_eval gt.txt estimate.txt  # rows: frame x y z qx qy qz qw
# {"frames": 540, "ate_rmse": ..., "rpe_trans_rmse": ..., "rpe_rot_mean": ..., "rpe_rot_std": ...}
```

The unit tests check the SVD on 500 random (including rank-deficient) matrices, similarity
recovery and zero-error trajectories; `tests/test_bronchovo.py` checks that the C++ CLI matches
the Python metrics.

## Citation

If you use the datasets or code, please cite both papers:

```bibtex
@inproceedings{deng2023feature,
  title     = {Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark},
  author    = {Deng, Jianning and Li, Peize and Dhaliwal, Kevin and Lu, Chris Xiaoxuan and Khadem, Mohsen},
  booktitle = {2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {6557--6564},
  year      = {2023},
  doi       = {10.1109/IROS55552.2023.10342034}
}

@article{mackute2024challenges,
  title   = {On Challenges of Monocular Pose Estimation for Endoluminal Navigation},
  author  = {Mackut{\.e}, Emil{\.e} and Abdalla, Ahad and Dickson, Stuart and Dhaliwal, Kevin and Khadem, Mohsen},
  journal = {Journal of Medical Robotics Research},
  volume  = {9},
  number  = {03n04},
  pages   = {2440009},
  year    = {2024},
  doi     = {10.1142/S2424905X24400099}
}
```

## Acknowledgements

The IROS 2023 work was supported by the Medical Research Council [MR/T023252/1]. The VO pipeline
in `iros2023_vo_benchmark/` builds on [pySLAM](https://github.com/luigifreda/pyslam); learned
matchers use [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) and
[kornia LoFTR](https://kornia.readthedocs.io).

## License

GPL-3.0 (see [LICENSE](LICENSE)), inherited from pySLAM.
