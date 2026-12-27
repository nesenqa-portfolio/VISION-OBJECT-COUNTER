"""Exercise the template tracker with synthetic pixels when OpenCV is installed."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import cv2
    import numpy as np
    from capture import TemplateFollow
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "Install OpenCV to run this synthetic image test")
class TemplateFollowTests(unittest.TestCase):
    def test_template_follows_a_shifted_pattern(self):
        rng = np.random.default_rng(42)
        patch = rng.integers(30, 230, size=(30, 24, 3), dtype=np.uint8)
        initial = np.zeros((120, 140, 3), dtype=np.uint8)
        initial[30:60, 40:64] = patch
        shifted = np.zeros_like(initial)
        shifted[38:68, 52:76] = patch
        tracker = TemplateFollow(initial, (40, 30, 64, 60))
        box, score = tracker.update(shifted)
        self.assertEqual(box, (52, 38, 76, 68))
        self.assertGreater(score, .95)
        self.assertIsNone(tracker.update(np.zeros_like(initial)))
