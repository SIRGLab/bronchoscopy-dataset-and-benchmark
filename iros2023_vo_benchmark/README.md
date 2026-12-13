# IROS 2023: Feature-based visual odometry for bronchoscopy

Original benchmark code of

> J. Deng, P. Li, K. Dhaliwal, C. X. Lu\*, M. Khadem\*,
> **Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark**,
> IEEE/RSJ IROS 2023, pp. 6557–6564.
> [DOI 10.1109/IROS55552.2023.10342034](https://doi.org/10.1109/IROS55552.2023.10342034) ·
> [open-access PDF](https://www.pure.ed.ac.uk/ws/files/368239029/Feature_based_Visual_Odometry_DENG_DOA21062023_AFV_CC_BY.pdf)

Part of the combined repository [bronchoscopy-dataset-and-benchmark](../README.md). The
pipeline is built on [pySLAM](https://github.com/luigifreda/pyslam) (installation:
[README_pyslam.md](README_pyslam.md)) and runs ORB, SIFT, Shi-Tomasi, SuperPoint and LoFTR
front-ends through monocular frame-to-frame VO (KNN matching, 5-point essential matrix in
RANSAC, scale from the EM ground truth).

## Running on the bronchoscopy dataset

1. Download the [dataset (Google Drive, 80 MB)](https://drive.google.com/file/d/14soSsB31I5waH1K0e7JrVidZ5pnFoUIs/view?usp=sharing)
   and unpack it so that the videos sit in `../datasets/iros2023/`:

   ```
   bronchoscopy-dataset-and-benchmark/
   ├── datasets/iros2023/
   │   ├── stable_seq_000_part_0_dif_0.mp4
   │   ├── stable_seq_000_part_0_dif_0.txt
   │   └── ...
   └── iros2023_vo_benchmark/
       ├── main_vo.py
       └── config.ini
   ```

2. In `config.ini`, section `[FINAL_DATASET]`, pick the sequence with `fname=` (for example
   `real_seq_000_part_0_dif_1`); the camera file is `settings/bronchoscopy.yaml`.
3. Pick the front-end in `main_vo.py` (`feature_tracker_configs.py` holds ORB, SIFT,
   Shi-Tomasi, SuperPoint and LoFTR configurations) and run

   ```bash
   python main_vo.py
   ```

   Press `q` on the image window to close the live figures; the trajectory error (APE) is
   reported with [evo](https://github.com/MichaelGrupp/evo) afterwards.

| Folder | Content |
|---|---|
| `settings/bronchoscopy.yaml` | Ambu aScope 4 intrinsics and distortion (480×480) |
| `calibration/` | camera calibration tools |
| `data_prepare/` | EM-tracker to camera conversion of raw recordings (`load_emt.py`, `prepare_lung.py`) |
| `eval_utils/` | APE / RPE evaluation with evo, LoFTR helpers |
| `vis_utils/` | trajectory animations and match visualisations |

## Citation

```bibtex
@inproceedings{deng2023feature,
  title     = {Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark},
  author    = {Deng, Jianning and Li, Peize and Dhaliwal, Kevin and Lu, Chris Xiaoxuan and Khadem, Mohsen},
  booktitle = {2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {6557--6564},
  year      = {2023},
  doi       = {10.1109/IROS55552.2023.10342034}
}
```
