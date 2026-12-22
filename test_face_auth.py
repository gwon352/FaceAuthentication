"""Camera-free tests with synthetic vectors. The user's local profile is never used."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import face_auth as app


class FaceTests(unittest.TestCase):
    frame = np.zeros((320, 320, 3), np.uint8)

    def test_single_face_filter(self):
        detector = MagicMock()
        for faces, reason in [(None, 'NO FACE'), (np.zeros((2, 4)), 'MULTIPLE FACES - DENIED'),
                              (np.zeros((1, 4)), 'MOVE CLOSER')]:
            detector.detect.return_value = (None, faces)
            self.assertEqual(app.find_single_face(detector, self.frame), (None, reason))

    def test_normalize_features(self):
        model = MagicMock()
        model.feature.return_value = np.array([[3, 4]])
        np.testing.assert_allclose(app.make_embedding(model, self.frame, None), [0.6, 0.8])

    def test_invalid_features(self):
        for data in [[0, 0], [np.nan, 0]]:
            model = MagicMock()
            model.feature.return_value = np.array(data)
            with self.assertRaises(RuntimeError):
                app.make_embedding(model, self.frame, None)

    def test_consecutive_matches_and_reset(self):
        camera = MagicMock()
        camera.read.return_value = (True, self.frame)
        good = (np.array([0, 0, 110, 110]), None)
        missing = (None, 'NO FACE')
        with tempfile.TemporaryDirectory() as folder:
            dummy = Path(folder) / 'fixture.npz'
            np.savez(dummy, centroid=np.array([1., 0.]))
            with patch.object(app, 'PROFILE_FILE', dummy), \
                    patch.object(app, 'find_single_face', side_effect=[good, missing, good, good, good]), \
                    patch.object(app, 'make_embedding', side_effect=[[1, 0], [1, 0], [1, 0], [0, 1]]), \
                    patch.object(app.cv2, 'waitKey', side_effect=[-1, -1, -1, -1, 27]), \
                    patch.object(app, 'display') as display:
                app.verify(None, None, camera, threshold=0.5, frames=2)
                self.assertEqual([c.args[2] for c in display.call_args_list],
                                 ['VERIFYING', 'NO FACE', 'VERIFYING', 'ACCESS GRANTED', 'ACCESS DENIED'])

    def test_missing_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(app, 'PROFILE_FILE', Path(folder) / 'missing.npz'):
                with self.assertRaises(FileNotFoundError):
                    app.verify(None, None, None, 0.5, 5)


if __name__ == '__main__':
    unittest.main()
