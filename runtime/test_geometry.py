"""Analytic regression checks for RGB-D projection, volume containment, and reset layout.

Run from the project root with python -m unittest runtime.test_geometry -v.
Test images are calibrated patches for checking algebra. They are never exported
as demonstrations, simulation frames, or evaluation results.
"""
from itertools import combinations
import json
from pathlib import Path
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import station


class ProjectionTest(unittest.TestCase):
    def test_calibrated_camera(self):
        # Different aspect ratio and orientation to catch image-axis mixups.
        height, width = 260, 350
        camera = np.array([-.035, .03, 1.72])
        rotation = Rotation.from_euler('zyx', [12, -6, 4], degrees=True).as_matrix()
        fovy = 54
        focal = (height / 2) / math.tan(math.radians(fovy / 2))
        frame = np.full((height, width, 3), 120, np.uint8)
        depth = np.full((height, width), np.nan)
        # Known upper surface centres (world metres) and actual RGB values.
        fixtures = {
            'red': ([.16, .12, .85], [210, 12, 8]),
            'blue': ([-.08, .21, .95], [16, 22, 215]),
            'green': ([.10, -.18, .83], [12, 208, 8]),
            'left_handle': ([-.14, -.15, 1.035], [185, 10, 184]),
            'right_handle': ([-.12, .04, 1.035], [13, 200, 203]),
        }
        for name, (position, rgb) in fixtures.items():
            x, y, z = rotation.T @ (position - camera)
            u = round((x / -z)*focal + width/2 - .5)
            v = round(height/2 - .5 - (y / -z)*focal)
            indices = np.s_[v-2:v+3, u-2:u+3]
            frame[indices] = rgb
            depth[indices] = -z
        result = station.localize(frame, depth, camera, rotation, fovy)
        for name, (surface, _) in fixtures.items():
            with self.subTest(name=name):
                center = np.array(surface) - [0, 0, .014 if name in station.COLORS else .010]
                self.assertLess(np.linalg.norm(result[name] - center), .003)
        # Empty frame or invalid depth suppresses every estimate including handles.
        for image, distance in [(np.zeros_like(frame), depth), (frame, np.full_like(depth, np.nan))]:
            self.assertTrue(all(v is None for v in station.localize(
                image, distance, camera, rotation, fovy).values()))


class ContainerTest(unittest.TestCase):
    def test_full_volume_and_moving_frame(self):
        center = np.array([-.08, .05, .945])
        rot = Rotation.from_euler('xyz', [22, -16, 135], degrees=True).as_matrix()
        fixtures = [
            ([0, 0, -.046], 0, True),  # rests on top of the 10 mm floor
            ([.040, .041, 0], 45, True),
            ([.044, 0, 0], 45, False),  # centre is inside, rotated corner cuts wall
            ([0, .051, 0], 0, False),
            ([0, 0, -.052], 0, False),  # bottom penetrates floor
            ([0, 0, .064], 0, False),   # protrudes through rim
        ]
        for local, yaw, expected in fixtures:
            with self.subTest(local=local, yaw=yaw):
                cargo_rotation = rot @ Rotation.from_euler('z', yaw, degrees=True).as_matrix()
                world = center + rot @ local
                self.assertEqual(station.contained(world, cargo_rotation, center, rot,
                                                   np.array([.07]*3), .01), expected)


class ResetLayoutTest(unittest.TestCase):
    def test_seeded_spawn_clearances(self):
        # The pot including both outer handles fits in a single .14 x .34 m
        # oriented rectangle. A disk containing each square block gives a
        # conservative separation test for randomized cube yaw.
        tableside = .4
        cube_radius = math.sqrt(2) * station.HALF
        pot_half = np.array([.07, .17])
        buttons = np.array([[-.18, -.245], [-.18, .245]])
        configs = Path(__file__).resolve().parents[1] / 'configs'
        fixed = [seed for file in ('test.json', 'validation.json')
                 for seed, _ in json.loads((configs / file).read_text())]
        for seed in [*fixed, *range(1000)]:
            layout = station.sample_layout(np.random.default_rng(seed))
            pot = layout['pot']
            pxy = pot[:2]
            rot = Rotation.from_quat(pot[[4, 5, 6, 3]]).as_matrix()[:2,:2]
            # World axes bounding box of the conservative pot envelope.
            self.assertLess(np.max(np.abs(pxy) + np.abs(rot) @ pot_half), tableside)
            self.assertAlmostEqual(pot[2] - .07, station.TABLE + .001)
            cubes = np.array([layout[color][:2] for color in station.COLORS])
            for color, xy in zip(station.COLORS, cubes):
                cube = layout[color]
                self.assertAlmostEqual(cube[2] - station.HALF, station.TABLE + .001)
                self.assertAlmostEqual(np.linalg.norm(cube[3:]), 1.)
                self.assertLess(np.max(np.abs(xy)) + cube_radius, tableside)
                self.assertGreater(np.linalg.norm(buttons - xy, axis=1).min(),
                                   cube_radius + .043)
                pot_local = rot.T @ (xy - pxy)
                self.assertGreater(np.linalg.norm(np.maximum(np.abs(pot_local)-pot_half, 0)),
                                   cube_radius)
            for a,b in combinations(cubes, 2):
                self.assertGreater(np.linalg.norm(a-b), 2*cube_radius)
            # The handles are above the switch housings. Check the lower pot
            # walls and base against those housings in the plane of overlap.
            for xy in buttons:
                pot_local = rot.T @ (xy - pxy)
                self.assertGreater(np.linalg.norm(np.maximum(np.abs(pot_local)-.07, 0)), .043)
            self.assertGreater(pot[2] + .06 - .01, .841)


if __name__ == "__main__":
    unittest.main()
