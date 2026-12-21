import logging
from pathlib import Path
from typing import Iterator, List, Sequence, Optional

import cv2
import numpy as np
import open3d as o3d
from open3d.visualization import rendering
from scipy.spatial import distance

from muke.Lines import Lines
from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3
from muke.rendering.BaseRenderer import BaseRenderer
from muke.rendering.GfxRenderer import GfxRenderer


class Muke:
    def __init__(self, detector: BaseDetector, resolution: int = 512, display=False, debug=False):
        self.detector: BaseDetector = detector

        self.display: bool = display
        self.debug: bool = debug

        self.width: int = resolution
        self.height: int = resolution
        self.pixel_density: float = 1.0

        self.ray_size: float = 5  # Search radius in pixels at 1024 resolution. Zero disables retries.

        self.camera_zoom: float = 0.55
        self.camera_fov: float = -90  # by default orthographic

        # background color r, g, b [0-1]
        self.background_color: Sequence[float] = [1, 1, 1]

        self.mesh_shade_option: Optional[o3d.visualization.MeshShadeOption] = None
        self.mesh_color_option: Optional[o3d.visualization.MeshColorOption] = None
        self.light_on: bool = True

    def __enter__(self):
        self.detector.setup()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detector.release()

    def detect_file(self, mesh_path: str, views: List[DetectionView], post_processing: bool = True) -> List[KeyPoint3]:
        if Path(mesh_path).suffix.lower() == ".ply":
            # Open3D's model importer does not include a PLY reader on all platforms.
            mesh = o3d.io.read_triangle_mesh(mesh_path)
            material = None
        else:
            model = o3d.io.read_triangle_model(mesh_path)
            if not model.meshes:
                raise ValueError(f"No mesh found in {mesh_path}")
            mesh_info = model.meshes[0]
            mesh = mesh_info.mesh
            material = model.materials[mesh_info.material_idx] if model.materials else None

        if mesh.is_empty() or not mesh.has_triangles():
            raise ValueError(f"No triangle mesh found in {mesh_path}")

        if post_processing:
            # check if mesh has colors or triangle normals -> otherwise calculate them
            if not mesh.has_triangle_normals() and not mesh.has_vertex_colors() and not mesh.has_textures():
                mesh.compute_triangle_normals()

        return self.detect(mesh, views, material=material)

    def detect(
        self,
        mesh: o3d.geometry.TriangleMesh,
        views: List[DetectionView],
        material: Optional[rendering.MaterialRecord] = None,
    ) -> List[KeyPoint3]:
        points, _ = self.detect_with_scene(mesh, views, material)
        return points

    def detect_with_scene(
        self,
        mesh: o3d.geometry.TriangleMesh,
        views: List[DetectionView],
        material: Optional[rendering.MaterialRecord] = None,
    ) -> tuple[List[KeyPoint3], o3d.t.geometry.RaycastingScene]:
        """Return the detections and their raycasting scene for further queries on the unchanged mesh."""
        # setup renderer
        # todo: make this configurable
        renderer: BaseRenderer = GfxRenderer(self.width, self.height, self.light_on, self.background_color)
        renderer.add_geometry(mesh, material)

        # Build one spatial index for all views and the final closest-point queries.
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor.from_numpy(np.asarray(mesh.triangles, dtype=np.uint32)),
        )

        detections = {}

        # render
        for view in views:
            keypoints = self._detect_view(renderer, mesh, view, scene)

            # add keypoints to dictionary
            for kp in keypoints:
                if kp.index not in detections:
                    detections[kp.index] = []
                detections[kp.index].append(kp)

        # combine detections and select closest vertex
        keypoints = []
        summed_error = 0.0
        for index in sorted(detections.keys()):
            positions = np.array([[i.x, i.y, i.z] for i in detections[index]])
            mean_position = np.mean(positions, axis=0)

            # find corresponding vertex (and calculate the delta to it)
            query_point = o3d.core.Tensor([mean_position], dtype=o3d.core.Dtype.Float32)
            result = scene.compute_closest_points(query_point)

            # get first point of results
            position = result["points"].numpy()[0]
            vertex_index = result["primitive_ids"].numpy()[0]
            delta = distance.euclidean(mean_position, position)

            # todo: find uv coordinate
            keypoints.append(
                KeyPoint3(
                    index,
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    vertex_index,
                    delta,
                    mean_position,
                )
            )
            summed_error += delta

            if self.debug:
                logging.info("[%02d]:\t%d\t(error: %.4f)" % (index, vertex_index, delta))

        logging.debug(
            "estimated %d key-points (error total: %.4f avg: %.4f)"
            % (len(keypoints), summed_error, summed_error / max(1.0, len(keypoints)))
        )

        if self.display:
            self._annotate_keypoints_3d("Result", mesh, keypoints)

        return keypoints, scene

    def _pick_candidates(self, renderer: BaseRenderer, kp: KeyPoint2) -> Iterator[KeyPoint3]:
        if not (0 <= kp.x <= 1 and 0 <= kp.y <= 1):
            return

        hit = renderer.cast_ray(kp.x, kp.y)
        if hit is not None:
            yield KeyPoint3(kp.index, hit.x, hit.y, hit.z, vertex_index=hit.index)

        # Only search when the exact pick or its back ray missed the mesh.
        radius = self.ray_size * min(self.width, self.height) / 1024
        offsets = range(-int(radius), int(radius) + 1)
        nearby = sorted(
            (dx * dx + dy * dy, dy, dx) for dy in offsets for dx in offsets if 0 < dx * dx + dy * dy <= radius * radius
        )
        seen = set() if hit is None else {hit.index}
        for _, dy, dx in nearby:
            x, y = kp.x + dx / self.width, kp.y + dy / self.height
            if not (0 <= x < 1 and 0 <= y < 1):
                continue
            hit = renderer.cast_ray(x, y)
            if hit is not None and hit.index not in seen:
                seen.add(hit.index)
                yield KeyPoint3(kp.index, hit.x, hit.y, hit.z, vertex_index=hit.index)

    def _detect_view(
        self,
        renderer: BaseRenderer,
        mesh: o3d.geometry.TriangleMesh,
        view: DetectionView,
        scene: o3d.t.geometry.RaycastingScene,
    ) -> List[KeyPoint3]:
        # apply view state
        renderer.rotate_scene(0, view.rotation, 0)

        # render
        image_np = renderer.render()

        if self.debug:
            preview_image = image_np.copy()
            preview_image = cv2.cvtColor(preview_image, cv2.COLOR_RGB2BGR)
            cv2.imshow(f"{view.name}: Rendering", preview_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # detect keypoints
        keypoints = self.detector.detect(image_np)

        # filter keypoints
        if view.keypoints is not None:
            keypoints = list(filter(lambda kp: kp.index in view.keypoints, keypoints))

        # annotate if debug is on
        if self.debug:
            preview_image = image_np.copy()
            preview_image = cv2.cvtColor(preview_image, cv2.COLOR_RGB2BGR)
            clean_image = preview_image.copy()
            self._annotate_keypoints_2d(preview_image, keypoints, weight=2, color=(0, 0, 255))
            combined = np.hstack((clean_image, preview_image))
            cv2.imshow(f"{view.name}: 2D Key Points", combined)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # raycast from camera
        vertices = np.asarray(mesh.vertices)
        result = []
        retries = []

        for kp in keypoints:
            candidates = self._pick_candidates(renderer, kp)
            point = next(candidates, None)
            if point is not None:
                result.append(point)
                retries.append(candidates)

        # render picked points
        if self.debug:
            meshes = []
            for p in result:
                sphere: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.01)
                sphere.paint_uniform_color((0, 1, 0))
                sphere.translate((p.x, p.y, p.z))
                meshes.append(sphere)
            o3d.visualization.draw_geometries([mesh, *meshes], window_name="Picked Points")

        # raycast scene from backside if infinity ray is activated
        if view.infinite_ray and result:
            mesh_dimensions = mesh.get_max_bound() - mesh.get_min_bound()
            max_z = mesh_dimensions[2]

            # create rays (from back to front)
            def back_ray(kp):
                return [kp.x, kp.y, kp.z - max_z, 0.0, 0.0, max_z]

            rays = [back_ray(kp) for kp in result]

            # render test rays
            def render_rays():
                lines = Lines()
                for i, ray in enumerate(rays):
                    lines.add_line(ray[:3], [ray[0] + ray[3], ray[1] + ray[4], ray[2] + ray[5]])
                o3d.visualization.draw_geometries([mesh, lines.create_line_set()], window_name="Rays")

            if self.debug:
                render_rays()

            # shoot rays
            ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))

            hit_triangles = ans["primitive_ids"].numpy()
            triangles = np.asarray(mesh.triangles)

            valid = []
            back_positions = []
            for point, triangle_index, candidates in zip(result, hit_triangles, retries):
                # Keep the first pass batched. Retry only vertices missed by the reverse ray.
                while triangle_index == scene.INVALID_ID:
                    point = next(candidates, None)
                    if point is None:
                        break
                    ray = o3d.core.Tensor([back_ray(point)], dtype=o3d.core.Dtype.Float32)
                    triangle_index = scene.cast_rays(ray)["primitive_ids"].item()
                if point is None:
                    continue

                valid.append(point)
                triangle = triangles[triangle_index]
                barycenter = np.average(np.take(vertices, triangle, axis=0), axis=0)
                # todo: add hit uv's (but how is it rotated?)
                back_positions.append(barycenter)

            result = valid

            # calculate new mean positions
            if self.debug:
                lines = Lines()
                markers = []

            for kp, back_position in zip(result, back_positions):
                front_position = np.array([kp.x, kp.y, kp.z], dtype=float)
                if self.debug:
                    markers.append((front_position, back_position))
                    lines.add_line(front_position, back_position)

                average_position = np.average(np.stack([front_position, back_position]), axis=0)

                kp.x = float(average_position[0])
                kp.y = float(average_position[1])
                kp.z = float(average_position[2])

            if self.debug:
                meshes = [o3d.geometry.LineSet.create_from_triangle_mesh(mesh), lines.create_line_set()]
                for pair in markers:
                    for position, color in zip(pair, ([1, 0, 0], [0, 0, 1])):
                        marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.01, resolution=5)
                        marker.translate(position)
                        marker.paint_uniform_color(color)
                        meshes.append(marker)

                o3d.visualization.draw_geometries(meshes, window_name="Point Pairs")

        # All picks, including retries, must use the same view.
        renderer.rotate_scene(0, -view.rotation, 0)

        # annotate 3d keypoints
        if self.debug:
            pass
            # key-point annotation has to be done in a separate glwindow
            # self._annotate_keypoints_3d(f"{view.name}: 3D Key Points", mesh, result, color=(255, 0, 0))

        return result

    @staticmethod
    def _set_scene_rotation(vis: o3d.visualization.VisualizerWithVertexSelection, angle_x: float):
        ctr: o3d.visualization.ViewControl = vis.get_view_control()
        ctr.rotate(2000.0 / 360.0 * angle_x, 0)
        vis.poll_events()
        vis.update_renderer()

    def _get_pixel_index(self, x: int, y: int) -> int:
        return round(self._get_render_height() * x + y)

    def _get_transformed_coordinates(self, keypoint: [KeyPoint2]) -> (int, int):
        return round(keypoint.x * self._get_render_width()), round(keypoint.y * self._get_render_height())

    def _get_render_width(self):
        return self.width * self.pixel_density

    def _get_render_height(self):
        return self.width * self.pixel_density

    def _annotate_keypoints_3d(
        self,
        title: str,
        mesh: o3d.geometry.TriangleMesh,
        keypoints: [KeyPoint3],
        size: float = 0.005,
        color=(0, 255, 0),
    ):
        # calculate size
        bb: o3d.geometry.AxisAlignedBoundingBox = mesh.get_axis_aligned_bounding_box()
        bb_size = bb.get_max_bound() - bb.get_min_bound()
        box_size = max(bb_size) * size

        meshes = [mesh]
        for kp in keypoints:
            marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(radius=box_size, resolution=5)
            marker.translate(np.array([kp.x, kp.y, kp.z]))
            marker.paint_uniform_color(np.array(list(color)) / 255.0)
            meshes.append(marker)

        o3d.visualization.draw_geometries(meshes, title, width=self.width, height=self.height)

    def _annotate_keypoints_2d(
        self, image: np.ndarray, keypoints: [KeyPoint2], size: int = 15, color=(20, 255, 255), weight: int = 1
    ):

        hs = int(round(size * 0.5))
        for kp in keypoints:
            x, y = self._get_transformed_coordinates(kp)
            cv2.drawMarker(image, (x, y), color, cv2.MARKER_TILTED_CROSS, size, weight)
            cv2.putText(image, f"{kp.index}", (x + hs, y + hs), cv2.FONT_HERSHEY_PLAIN, 1, color, weight, cv2.LINE_AA)
