# JMRR 2024: Monocular pose estimation for endoluminal navigation

Original code of

> E. Mackutė, A. Abdalla, S. Dickson, K. Dhaliwal, M. Khadem,
> **On Challenges of Monocular Pose Estimation for Endoluminal Navigation**,
> *Journal of Medical Robotics Research*, 9(3-4), 2440009, 2024.
> [DOI 10.1142/S2424905X24400099](https://doi.org/10.1142/S2424905X24400099) ·
> [open-access PDF](https://www.pure.ed.ac.uk/ws/files/418123267/On_Challenges_MAKUTE_DOA20012024_AFV_CC_BY.pdf)

Part of the combined repository [bronchoscopy-dataset-and-benchmark](../README.md), which also
holds the IROS 2023 VO dataset and benchmark and the unified `bronchovo` package that runs
both evaluation protocols on both datasets.

| File | Content |
|---|---|
| `opencv_detectors.py` | SIFT, ORB, AKAZE, BRISK, BRISK+FREAK with BF-KNN and ratio test 0.75 |
| `superpoint.py` | SuperPoint + SuperGlue (indoor weights, match threshold 0.2) |
| `loftr.py` | LoFTR (kornia, outdoor weights) |
| `detector.py` | 5-point essential matrix in RANSAC, `recoverPose`, homography check for planar degeneracy |
| `eval_pose.py` | rotation error eq. (3) and translation-direction error eq. (4) |
| `load_data.py` | frame / ground-truth pairs from `emt_transformed.csv` |
| `demo.ipynb` | walk-through on the example frames in `data/lung_example` |

```bash
git submodule update --init jmrr2024_pose_estimation/SuperGluePretrainedNetwork
pip install -r requirements.txt
jupyter notebook demo.ipynb
```

**Dataset:** three ex-vivo human-lung bronchoscopy videos (5482 frames, 480×480 at 15 Hz) with
NDI Aurora EM pose ground truth calibrated to the camera:
[download (Google Drive, 145 MB)](https://drive.google.com/file/d/1nO_iRYvd9C7bTg2nVNVcc7umLQi7nHYE/view?usp=sharing).

```bibtex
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
