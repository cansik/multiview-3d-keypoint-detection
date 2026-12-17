from unittest import TestCase
from unittest.mock import Mock, patch

import open3d as o3d

from muke.Muke import Muke
from muke.detector.KeyPoint2 import KeyPoint2
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3


class MukeTest(TestCase):
    def test_infinite_ray_skips_preview_geometry_without_debug(self):
        detector = Mock()
        detector.detect.return_value = [KeyPoint2(0, 0.5, 0.5, 1)]
        renderer = Mock()
        renderer.cast_ray.return_value = KeyPoint3(0, 0.3, 0.4, 0.9)
        mesh = o3d.geometry.TriangleMesh.create_box()
        view = DetectionView("Front", rotation=0, infinite_ray=True)

        with patch("muke.Muke.Lines") as lines, patch("muke.Muke.o3d.geometry.LineSet") as line_set:
            points = Muke(detector)._detect_view(renderer, mesh, view)

        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].z, 0.45)
        lines.assert_not_called()
        line_set.create_from_triangle_mesh.assert_not_called()
