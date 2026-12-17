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

        with (
            patch("muke.Muke.GfxRenderer", return_value=renderer),
            patch("muke.Muke.Lines") as lines,
            patch("muke.Muke.o3d.geometry.LineSet") as line_set,
        ):
            points = Muke(detector).detect(mesh, [view])

        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].predicted_position[2], 0.45)
        lines.assert_not_called()
        line_set.create_from_triangle_mesh.assert_not_called()

    def test_raycasting_scene_is_shared_across_views(self):
        detector = Mock()
        detector.detect.return_value = [KeyPoint2(0, 0.5, 0.5, 1)]
        mesh = o3d.geometry.TriangleMesh.create_box()
        views = [DetectionView("Front", 0, infinite_ray=True), DetectionView("Back", 180, infinite_ray=True)]
        scene = o3d.t.geometry.RaycastingScene()
        with (
            patch("muke.Muke.GfxRenderer") as renderer,
            patch("muke.Muke.o3d.t.geometry.RaycastingScene", return_value=scene) as create,
        ):
            renderer.return_value.cast_ray.return_value = KeyPoint3(0, 0.3, 0.4, 0.9)
            points, result = Muke(detector).detect_with_scene(mesh, views)

        create.assert_called_once()
        self.assertIs(result, scene)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].predicted_position[2], 0.45)
