"""Run original SyncNet scoring on a prepared 25 FPS face-crop video, on CPU."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SYNCNET = ROOT / 'syncnet_python'
sys.path.insert(0, str(SYNCNET))

import numpy as np
import torch
from SyncNetInstance import SyncNetInstance

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('video', type=Path)
parser.add_argument('--name', required=True)
args = parser.parse_args()
if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in args.name):
    raise ValueError('Name must contain only lowercase letters, digits, underscore or hyphen')
video = args.video.resolve(strict=True)
work = (ROOT / 'syncnet_runs' / 'scores').resolve()
result_path = work / (args.name + '.json')
if (work / args.name).exists() or result_path.exists():
    raise RuntimeError('Run already exists; refusing to overwrite')
work.mkdir(parents=True, exist_ok=True)
ffmpeg = Path(os.environ['NEXUS_FFMPEG']).resolve(strict=True)
os.environ['PATH'] = str(ffmpeg.parent) + os.pathsep + os.environ.get('PATH', '')
model_path = SYNCNET / 'data' / 'syncnet_v2.model'
options = SimpleNamespace(tmp_dir=str(work), reference=args.name, vshift=15, batch_size=8)
started = time.perf_counter()
model = SyncNetInstance(device='cpu')
model.loadParameters(str(model_path))
with torch.no_grad():
    offset, confidence, distances = model.evaluate(options, str(video))
mean_distances = np.asarray(distances).mean(axis=0)
best_index = options.vshift - int(offset)
result = {
    'video': str(video), 'offset_frames': int(offset),
    'lse_d_min_distance': float(mean_distances[best_index]),
    'lse_c_confidence': float(confidence), 'search_range_frames': options.vshift,
    'elapsed_seconds': time.perf_counter() - started,
    'scope': 'Original SyncNet v2 on a manually prepared, fixed 224x224 face crop; no face tracking or identity-similarity score.',
    'caveat': 'Interpret absolute scores cautiously; crop preparation, clip length, manual selection, and domain can affect results.',
}
result_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
print('NEXUS_SYNC_SCORE ' + json.dumps(result), flush=True)
