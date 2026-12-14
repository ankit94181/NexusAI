"""Compare isolated before/after frames to the same held-out source segment.

Pixel errors in a fixed crop are not perceptual quality or lip-sync metrics.
"""
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / 'external/MuseTalk'
OUT = ROOT / 'training/bias_comparison_short_20261214'
report = OUT / 'pixel_comparison.json'
if report.exists():
    raise RuntimeError('Report already exists')
with (MUSE / 'results/v15/avatars/track_a_candidate_20261212/coords.pkl').open('rb') as f:
    x1, y1, x2, y2 = pickle.load(f)[0]
mouth_y = (y1 + y2) // 2
source = cv2.VideoCapture(str(MUSE / 'data/video/ankit_face.mp4'))
before = cv2.VideoCapture(str(OUT / 'before_silent.mp4'))
after = cv2.VideoCapture(str(OUT / 'after_silent.mp4'))
if not all(c.isOpened() for c in (source, before, after)):
    raise RuntimeError('Could not open one or more videos')
scores = {'face_before': [], 'face_after': [], 'lower_face_before': [], 'lower_face_after': []}
try:
    for i in range(50):
        source.set(cv2.CAP_PROP_POS_MSEC, 16000 + i * 40)
        ok1, frame = source.read()
        ok2, pre = before.read()
        ok3, post = after.read()
        if not all((ok1, ok2, ok3)):
            raise RuntimeError(f'Could not read frame {i}')
        frame = cv2.resize(frame, (576, 1024), interpolation=cv2.INTER_LANCZOS4)
        for label, generated in [('before', pre), ('after', post)]:
            if generated.shape[:2] != frame.shape[:2]:
                raise RuntimeError('Unexpected output dimensions')
            diff = np.abs(generated.astype(np.float32) - frame.astype(np.float32)) / 255.0
            scores['face_' + label].append(float(diff[y1:y2, x1:x2].mean()))
            scores['lower_face_' + label].append(float(diff[mouth_y:y2, x1:x2].mean()))
finally:
    for c in (source, before, after):
        c.release()
result = {'sampled_frames': 50, 'source_interval_seconds': [16, 18],
          'mean_absolute_pixel_error': {k: float(np.mean(v)) for k, v in scores.items()},
          'caveat': 'Fixed crop versus the original video; source head motion, alignment and colors affect error. Not a perceptual, identity, or lip-sync measure.'}
report.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
