"""Tiny isolated UNet output-bias fit on time-separated frames of user video.

This is a latent reconstruction feasibility experiment, not a lip-sync quality
claim. It writes only a four-channel delta and metrics; no model is overwritten.
"""
import atexit
import hashlib
import json
import msvcrt
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / 'external' / 'MuseTalk'
OUT = ROOT / 'training' / 'bias_fit_20261214'
if OUT.exists():
    raise RuntimeError('Output exists; refusing to overwrite')
lock = open(MUSE / 'scripts' / 'nexus_benchmark.lock', 'a+b')
try:
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
except OSError:
    lock.close()
    raise RuntimeError('Another NexusAI GPU worker holds the lock')
def release():
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    lock.close()
atexit.register(release)
OUT.mkdir(parents=True)
os.chdir(MUSE)
sys.path.insert(0, str(MUSE))
print('GPU lock acquired; imports started', flush=True)
import cv2
import numpy as np
import torch
from diffusers import UNet2DConditionModel, AutoencoderKL
from transformers import WhisperModel
from musetalk.models.unet import PositionalEncoding
from musetalk.utils.audio_processor import AudioProcessor

device = torch.device('cuda:0')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable')
def guard(stage):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f'{stage}: free={free/2**20:.0f} MiB reserved={torch.cuda.memory_reserved()/2**20:.0f} MiB', flush=True)
    if free < 768 * 2**20:
        raise RuntimeError('Memory guard: less than 768 MiB free')

guard('before loading')
gpu_started = time.perf_counter()
weight_file = MUSE / 'models/musetalkV15/unet.pth'
hasher = hashlib.sha256()
with weight_file.open('rb') as source:
    for block in iter(lambda: source.read(1024 * 1024), b''):
        hasher.update(block)
source_hash = hasher.hexdigest()
with (MUSE / 'models/musetalkV15/musetalk.json').open() as source:
    net = UNet2DConditionModel(**json.load(source))
net.load_state_dict(torch.load(weight_file, map_location='cpu', weights_only=True))
net = net.half().to(device).eval().requires_grad_(False)
net.to(memory_format=torch.channels_last)
guard('UNet loaded')
vae = AutoencoderKL.from_pretrained('models/sd-vae').half().to(device).eval().requires_grad_(False)
vae.to(memory_format=torch.channels_last)
pe = PositionalEncoding(d_model=384).half().to(device)
whisper = WhisperModel.from_pretrained('models/whisper').half().to(device).eval().requires_grad_(False)
guard('VAE and Whisper loaded')
processor = AudioProcessor(feature_extractor_path='models/whisper')
audio = ROOT / 'outputs/track_a_candidate_20261212/candidate_30s_exact.wav'
with torch.no_grad():
    features, samples = processor.get_audio_feature(str(audio), weight_dtype=torch.float16)
    chunks = processor.get_whisper_chunk(features, device, torch.float16, whisper, samples, fps=25)
del whisper, features
guard('audio features ready')

avatar = MUSE / 'results/v15/avatars/track_a_candidate_20261212'
with (avatar / 'coords.pkl').open('rb') as source:
    x1, y1, x2, y2 = pickle.load(source)[0]
latents = torch.load(avatar / 'latents.pt', map_location='cpu', weights_only=True)
reference = latents[0][:, 4:, :, :].to(device=device, dtype=torch.float16)
del latents
train_indices = [50, 75, 100, 125, 150, 175, 200, 225]
heldout_indices = [375, 400, 425, 450, 475]
video = cv2.VideoCapture(str(MUSE / 'data/video/ankit_face.mp4'))
if not video.isOpened():
    raise RuntimeError('Cannot open source video')
predictions, targets = [], []
try:
    for index in train_indices + heldout_indices:
        video.set(cv2.CAP_PROP_POS_MSEC, index * 40)
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f'Cannot read source frame at {index / 25:.2f}s')
        frame = cv2.resize(frame, (576, 1024), interpolation=cv2.INTER_LANCZOS4)
        face = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        image = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float16)
        masked = image.clone()
        masked[:, :, 128:, :] = -1
        with torch.no_grad():
            target = vae.encode(image).latent_dist.mean * vae.config.scaling_factor
            masked_latent = vae.encode(masked).latent_dist.mean * vae.config.scaling_factor
            sample = torch.cat([masked_latent, reference], dim=1).contiguous(memory_format=torch.channels_last)
            encoded_audio = pe(chunks[index:index+1].to(device=device, dtype=torch.float16))
            prediction = net(sample, torch.tensor([0], device=device), encoder_hidden_states=encoded_audio).sample
        predictions.append(prediction.float().cpu())
        targets.append(target.float().cpu())
        guard(f'frame {index}')
finally:
    video.release()

pred = torch.cat(predictions)
target = torch.cat(targets)
n_train = len(train_indices)
# For squared latent error, the optimal four-channel additive output bias is the
# mean training residual. This fits four parameters and never updates the UNet.
delta = (target[:n_train] - pred[:n_train]).mean(dim=(0, 2, 3))
def mse(p, t):
    return float(torch.mean((p - t) ** 2))
adjusted = pred + delta.view(1, -1, 1, 1)
metrics = {
    'method': 'closed-form least-squares four-channel output bias; original UNet frozen',
    'training_frames': train_indices, 'heldout_frames': heldout_indices,
    'train_latent_mse_before': mse(pred[:n_train], target[:n_train]),
    'train_latent_mse_after': mse(adjusted[:n_train], target[:n_train]),
    'heldout_latent_mse_before': mse(pred[n_train:], target[n_train:]),
    'heldout_latent_mse_after': mse(adjusted[n_train:], target[n_train:]),
    'delta': delta.tolist(), 'source_checkpoint_sha256': source_hash,
    'elapsed_gpu_allocation_hours': (time.perf_counter() - gpu_started) / 3600,
    'caveat': 'Single 30-second recording; fixed face crop; time-held-out latent reconstruction only. No visual or lip-sync improvement has been demonstrated. This delta is not deployed.',
}
torch.save({'output_bias_delta': delta}, OUT / 'bias_delta.pt')
(OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
print(json.dumps(metrics, indent=2), flush=True)
