"""Local OpenCV SFace identity-cosine measurements on sampled avatar frames."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'opencv_models'
EXPECTED = {
    'yunet.onnx': '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
    'sface.onnx': '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79',
}
for name, expected in EXPECTED.items():
    digest = hashlib.sha256((MODEL_DIR / name).read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f'Checksum mismatch: {name}')

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference', type=Path, required=True)
parser.add_argument('--alternate-reference', type=Path, required=True)
parser.add_argument('--video', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise RuntimeError('Output exists; refusing to overwrite')

detector = cv2.FaceDetectorYN.create(str(MODEL_DIR / 'yunet.onnx'), '', (320, 320), 0.7, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(str(MODEL_DIR / 'sface.onnx'), '')

def feature(image):
    if image is None:
        raise ValueError('Could not read image')
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        raise ValueError(f'Expected one detected face, found {0 if faces is None else len(faces)}')
    return recognizer.feature(recognizer.alignCrop(image, faces[0]))

reference = feature(cv2.imread(str(args.reference)))
alternate = feature(cv2.imread(str(args.alternate_reference)))
cap = cv2.VideoCapture(str(args.video))
try:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError('Could not determine video frame count')
    indices = [round(i * (total - 1) / 9) for i in range(10)]
    scores, failed = [], []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        try:
            if not ok:
                raise ValueError('Frame read failed')
            embedding = feature(frame)
            scores.append({'frame': index,
                           'cosine': float(recognizer.match(reference, embedding, cv2.FaceRecognizerSF_FR_COSINE)),
                           'alternate_reference_cosine': float(recognizer.match(alternate, embedding, cv2.FaceRecognizerSF_FR_COSINE))})
        except ValueError as exc:
            failed.append({'frame': index, 'error': str(exc)})
finally:
    cap.release()
if not scores:
    raise RuntimeError('No valid avatar faces detected')
values = [s['cosine'] for s in scores]
result = {'method': 'OpenCV YuNet + aligned SFace cosine similarity',
          'reference_is_generation_source': True,
          'reference_vs_alternate_photo_cosine': float(recognizer.match(reference, alternate, cv2.FaceRecognizerSF_FR_COSINE)),
          'samples_requested': len(indices), 'samples_scored': len(scores),
          'mean_cosine': statistics.mean(values), 'min_cosine': min(values),
          'max_cosine': max(values), 'samples': scores, 'failed_samples': failed,
          'alternate_reference_mean_cosine': statistics.mean(s['alternate_reference_cosine'] for s in scores),
          'caveat': 'Reference is the same still used to generate the avatar, so scores can be inflated by unchanged facial regions; cosine is not percent accuracy or proof of identity.'}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
