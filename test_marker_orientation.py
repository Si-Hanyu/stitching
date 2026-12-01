import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from image_simulation import (
    CODEBOOK_VERSION, Imaging, Marker, VisionError, codebook, detect_markers,
    frame_mirrored, render_fixture, verify_marker_handedness, image_plane_map,
)
from main import Fixture, standard_points, tilt_camera
from orientation_experiment import angular_error, expected_angle
from ruler_experiment import trial


class MarkerOrientationTests(unittest.TestCase):
    def test_self_mirror_is_separated(self):
        self.assertIn("v2",CODEBOOK_VERSION)
        for word in codebook():
            self.assertGreaterEqual(
                min(np.count_nonzero(word!=np.roll(word[::-1],k)) for k in range(16)),4,
            )

    def test_rotation_and_all_flip_types_from_pixels(self):
        camera=tilt_camera(0)
        fixture=Fixture(6,.35,60)
        ids,points=standard_points(fixture)
        for angle in (0,37,179):
            image=render_fixture(camera,fixture,np.random.default_rng(42),Imaging(),rotation_deg=angle)
            for label,flip in (("normal",None),("horizontal",1),("vertical",0),("180",-1)):
                with self.subTest(angle=angle,transform=label):
                    transformed=image if flip is None else cv2.flip(image,flip)
                    markers,rejected=detect_markers(transformed)
                    self.assertFalse(rejected)
                    self.assertEqual(len(markers),6)
                    mirrored=flip in (0,1)
                    self.assertEqual(frame_mirrored(markers),mirrored)
                    for marker in markers:
                        expected=expected_angle(camera,points[marker.identifier-1],
                                                marker.identifier,angle,60,flip)
                        self.assertLess(angular_error(marker.orientation_deg,expected),1)
                        self.assertGreaterEqual(marker.direction_margin_bits,2)
                    if mirrored:
                        with self.assertRaisesRegex(VisionError,"mirror state"):
                            verify_marker_handedness(markers)
                        if angle==37 and flip==1:
                            with self.assertRaisesRegex(VisionError,"mirror state"):
                                image_plane_map(camera,markers,dict(zip(ids.tolist(),points)),60)
                    else:
                        self.assertFalse(verify_marker_handedness(markers))

    def test_own_mirror_ambiguous_code_is_rejected(self):
        words=codebook().copy()
        words[0]=[1,1,1,0,1,0,0,0,0,0,0,1,0,1,1,1]
        with patch("image_simulation.codebook",return_value=words):
            image=render_fixture(tilt_camera(0),Fixture(6,.35,60),
                                 np.random.default_rng(42),Imaging(),
                                 missing=tuple(range(2,13)))
            with self.assertRaisesRegex(VisionError,"Ambiguous mirror direction"):
                detect_markers(image)

    def test_mixed_and_missing_states_rejected(self):
        original=Marker(1,np.zeros(2),np.empty((0,2)),0,4)
        with self.assertRaisesRegex(VisionError,"not decoded"):
            frame_mirrored([original])
        with self.assertRaises(VisionError):
            frame_mirrored([])
        with self.assertRaisesRegex(VisionError,"Inconsistent mirror"):
            frame_mirrored([replace(original,is_mirrored=False),
                            replace(original,identifier=2,is_mirrored=True)])

    def test_one_bit_error_does_not_destroy_direction(self):
        words=codebook().copy()
        words[0,2]=1-words[0,2]
        with patch("image_simulation.codebook",return_value=words):
            image=render_fixture(tilt_camera(0),Fixture(6,.35,60),
                                 np.random.default_rng(42),Imaging(),
                                 missing=tuple(range(2,13)),rotation_deg=37)
        markers,_=detect_markers(image)
        self.assertEqual(len(markers),1)
        self.assertEqual(markers[0].identifier,1)
        self.assertEqual(markers[0].bit_errors,1)
        self.assertFalse(markers[0].is_mirrored)
        self.assertLess(angular_error(markers[0].orientation_deg,54),1)

    def test_ruler_entry_verifies_code_not_just_mounting_assumption(self):
        from ruler_experiment import render_fixture as renderer
        def mirrored(*args,**kwargs):
            return cv2.flip(renderer(*args,**kwargs),1)
        with patch("ruler_experiment.render_fixture",side_effect=mirrored):
            with self.assertRaisesRegex(VisionError,"mirror state"):
                trial(110000,0,5)


if __name__=="__main__":
    unittest.main()
