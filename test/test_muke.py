from unittest import TestCase
from unittest.mock import Mock, patch

import open3d as o3d

from muke.Muke import Muke
from muke.detector.KeyPoint2 import KeyPoint2
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3
from muke.model.Vertex import Vertex
from muke.rendering.GfxRenderer import GfxRenderer


class MukeTest(TestCase):
    def test_only_pick_the_rendered_mesh(self):
        renderer = GfxRenderer.__new__(GfxRenderer)
        renderer.width = renderer.height = 1024
        renderer._gfx_mesh = Mock()
        renderer.renderer = Mock()
        for obj in (None, Mock()):
            renderer.renderer.get_pick_info.return_value = {"world_object": obj}
            self.assertIsNone(renderer.cast_ray(0.5, 0.5))

    def test_nearest_pick_is_bounded_by_resolution(self):
        renderer = Mock()
        renderer.cast_ray.side_effect = lambda x, y: Vertex(1, x, y, 0) if x >= 0.5 + 4 / 1024 else None
        detector = Mock()
        detector.detect.return_value = [KeyPoint2(9, 0.5, 0.5, 1)]
        mesh = o3d.geometry.TriangleMesh.create_box()
        with patch("muke.Muke.GfxRenderer", return_value=renderer):
            for size in (512, 1024):
                muke = Muke(detector, resolution=size)
                points = muke.detect(mesh, [DetectionView("Front", 0)])
                self.assertEqual([p.index for p in points], [9])
                self.assertEqual(points[0].predicted_position[0], 0.5 + 4 / 1024)
                muke.ray_size = 3
                self.assertEqual(muke.detect(mesh, [DetectionView("Front", 0, infinite_ray=True)]), [])

    def test_invalid_back_ray_retries_only_the_failed_keypoint(self):
        detector = Mock()
        detector.detect.return_value = [KeyPoint2(9, 0.25, 0.5, 1), KeyPoint2(10, 0.75, 0.5, 1)]
        renderer = Mock()
        # The first two pixels at the left wrist pick the same vertex outside the box.
        missed = Vertex(1, -0.1, 0.5, 1)
        renderer.cast_ray.side_effect = [missed, Vertex(2, 0.75, 0.5, 1), missed, Vertex(3, 0.25, 0.5, 1)]
        mesh = o3d.geometry.TriangleMesh.create_box()
        with patch("muke.Muke.GfxRenderer", return_value=renderer):
            points = Muke(detector).detect(mesh, [DetectionView("Front", 0, infinite_ray=True)])
        self.assertEqual([p.index for p in points], [9, 10])
        self.assertEqual(renderer.cast_ray.call_count, 4)
        self.assertGreater(points[0].predicted_position[0], 0)

    def test_empty_picks_skip_back_rays(self):
        detector = Mock()
        detector.detect.return_value = [KeyPoint2(9, 0.5, 0.5, 1)]
        renderer = Mock()
        renderer.cast_ray.return_value = None
        muke = Muke(detector)
        muke.ray_size = 0
        mesh = o3d.geometry.TriangleMesh.create_box()
        with patch("muke.Muke.GfxRenderer", return_value=renderer):
            self.assertEqual(muke.detect(mesh, [DetectionView("Front", 0, infinite_ray=True)]), [])
        renderer.cast_ray.assert_called_once_with(0.5, 0.5)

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
        renderer.cast_ray.assert_called_once_with(0.5, 0.5)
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
