"""Offline Whisper-tiny transcription using the project's existing local assets."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

root = Path(__file__).resolve().parents[1]
model_dir = root / 'external/MuseTalk/models/whisper'
tokenizer_dir = root / 'external/MuseTalk/musetalk/whisper/whisper/assets/multilingual'
audio, rate = sf.read(sys.argv[1], dtype='float32')
if audio.ndim == 2:
    audio = audio.mean(axis=1)
if not len(audio) or len(audio) / rate > 30:
    raise ValueError('Audio must be between 0 and 30 seconds')
if rate != 16000:
    d = gcd(rate, 16000)
    audio = resample_poly(audio, 16000 // d, rate // d).astype(np.float32)
features = WhisperFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
tokenizer = WhisperTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
model = WhisperForConditionalGeneration.from_pretrained(model_dir, local_files_only=True).to('cpu').eval()
inputs = features(audio, sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
with torch.inference_mode():
    ids = model.generate(inputs.input_features, attention_mask=inputs.attention_mask, max_new_tokens=128)
text = tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
print('NEXUS_TRANSCRIPT ' + json.dumps({'text': text}), flush=True)
