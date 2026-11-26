"""Face landmarks from MediaPipe's face landmarker (Apache-2.0) only: the photo crop and the eye state.

The crop uses a 203-point landmark layout; MediaPipe's 478-point mesh is mapped onto it with a nearest-point index
(mp203_index.json, fit on 21 photos). Swap the crop landmarks with Avatar(photo, detector=fn): fn(img_rgb) returns
(203, 2) pixel coordinates in that layout for the face to animate, or None when there is no usable face.
"""
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import weights

MP203 = np.array(json.loads((Path(__file__).with_name("mp203_index.json")).read_text())["idx"])


class FaceLandmarks:
    def __init__(self):
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(weights.path("common/face_landmarker.task"))),
                                            output_face_blendshapes=True, output_facial_transformation_matrixes=True,
                                            num_faces=1)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        self.landmarker.close()

    def mesh(self, img_rgb):
        """(478, 3) normalised MediaPipe landmarks of one face, or None."""
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb)))
        if not res.face_landmarks:
            return None
        return np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)

    def crop_landmarks(self, img_rgb):
        """(203, 2) pixel landmarks for the crop, or None. MediaPipe's detector misses small faces in large images, so
        retry on overlapping windows (3/4 and 1/2 of the image) and at half scale (recovered 7 of 11 misses on 53
        eval photos; the rest were profiles, a glasses close-up and a woodblock print)."""
        H, W = img_rgb.shape[:2]
        windows = [(0, 0, W, H)]
        for frac in (0.75, 0.5):
            w, h = int(W * frac), int(H * frac)
            windows += [(x, y, w, h) for y in np.linspace(0, H - h, 3).astype(int) for x in np.linspace(0, W - w, 3).astype(int)]
        for x, y, w, h in windows:
            sub = np.ascontiguousarray(img_rgb[y:y + h, x:x + w])
            for s in (1.0, 0.5):
                im = sub if s == 1.0 else cv2.resize(sub, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                lm = self.mesh(im)
                if lm is None:
                    continue
                px = lm[:, :2] * np.array([im.shape[1], im.shape[0]])
                return (px / s + np.array([x, y]))[MP203].astype(np.float32)
        return None
