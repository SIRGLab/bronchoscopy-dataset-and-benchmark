"""From iros2023_vo_benchmark, run:

python -m unittest discover -s test/cv -p test_loftr_recovery.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from feature_types import FeatureDetectorTypes
from visual_odometry import VisualOdometry


class LoFTRRecoveryTest(unittest.TestCase):
    def test_failed_pairs_do_not_use_single_image_detection(self):
        tracker = Mock(detector_type=FeatureDetectorTypes.LOFTR)
        tracker.feature_manager.detector_type = FeatureDetectorTypes.LOFTR
        tracker.detectAndCompute.return_value = None
        points = np.zeros((3, 2), dtype=np.float32)
        tracker.track_LoFTR.side_effect = [
            SimpleNamespace(
                kps_ref_matched=points, kps_cur_matched=points, kps_cur=points
            ),
            RuntimeError("matching failed"),
        ]
        vo = VisualOdometry(SimpleNamespace(width=16, height=16), None, tracker)
        vo.estimatePose = Mock(side_effect=ValueError("too few matches"))
        vo.save_matches = Mock()
        frames = [np.full((16, 16), i, dtype=np.uint8) for i in range(3)]

        for i, frame in enumerate(frames):
            vo.track(frame, i)

        tracker.detectAndCompute.assert_not_called()
        self.assertEqual(tracker.track_LoFTR.call_count, 2)
        self.assertIs(tracker.track_LoFTR.call_args[0][0], frames[1])
        self.assertIs(tracker.track_LoFTR.call_args[0][1], frames[2])
        self.assertIs(vo.prev_image, frames[2])
        self.assertEqual(vo.num_process_frames, 0)
        self.assertEqual(vo.num_inliers_list, [0, 0])
        self.assertEqual(len(vo.abs_poses), 2)
        self.assertEqual(vo.kps_list, [3, 0])
        self.assertIsNone(vo.track_result)
        self.assertEqual(vo.num_inliers, 0)
        self.assertEqual(vo.num_matched_kps, 0)
        self.assertEqual(vo.draw_img.shape, (16, 16, 3))
        self.assertTrue(np.all(vo.draw_img == 2))
        vo.save_matches.assert_not_called()
        np.testing.assert_array_equal(vo.cur_t, np.zeros((3, 1)))
        np.testing.assert_array_equal(vo.cur_R, np.eye(3))
