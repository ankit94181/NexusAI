"""Local, turn-based NexusAI prototype; no external calls unless configured."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from backend.history import ConversationHistory

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / 'external' / 'MuseTalk'
OUTPUT = ROOT / 'outputs' / 'prototype'
FFMPEG_DEFAULT = Path(os.environ.get('LOCALAPPDATA', '')) / 'Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.1-full_build/bin/ffmpeg.exe'
FFMPEG = Path(os.environ.get('NEXUS_FFMPEG', str(FFMPEG_DEFAULT)))
LLM_PROVIDER = os.environ.get('NEXUS_LLM_PROVIDER', 'openai')
LLM_URL = os.environ.get('NEXUS_LLM_URL', 'http://127.0.0.1:11434/api/chat' if LLM_PROVIDER == 'ollama' else 'http://127.0.0.1:11434/v1/chat/completions')
LLM_MODEL = os.environ.get('NEXUS_LLM_MODEL', '')
app = FastAPI(title='NexusAI turn-based prototype')
app.mount('/ui', StaticFiles(directory=ROOT / 'frontend'), name='ui')
sessions: dict[str, list[dict[str, str]]] = {}
turns: dict[str, dict] = {}
turn_lock = asyncio.Lock()
avatar_worker = None

class TurnRequest(BaseModel):
    session_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    text: str = Field(min_length=1, max_length=2000)

def complete(messages: list[dict[str, str]]) -> str:
    if not LLM_MODEL:
        raise RuntimeError('Set NEXUS_LLM_MODEL and start a local OpenAI-compatible LLM server.')
    if LLM_PROVIDER == 'ollama':
        payload = {'model': LLM_MODEL, 'messages': messages, 'stream': False, 'think': False, 'options': {'temperature': 0.7, 'num_predict': 128, 'num_gpu': int(os.environ.get('NEXUS_OLLAMA_GPU_LAYERS', '0')), 'num_ctx': 2048}, 'keep_alive': '0'}
    elif LLM_PROVIDER == 'openai':
        payload = {'model': LLM_MODEL, 'messages': messages, 'temperature': 0.7}
    else:
        raise RuntimeError('NEXUS_LLM_PROVIDER must be ollama or openai')
    data = json.dumps(payload).encode()
    request = Request(LLM_URL, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        text = result['message']['content'] if LLM_PROVIDER == 'ollama' else result['choices'][0]['message']['content']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('empty response')
        return text.strip()[:2000]
    except (URLError, KeyError, ValueError, TimeoutError) as exc:
        raise RuntimeError(f'Local LLM request failed: {exc}') from exc

def synthesize(text: str, folder: Path) -> Path:
    text_file, audio = folder / 'reply.txt', folder / 'reply.wav'
    text_file.write_text(text, encoding='utf-8')
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-File', str(ROOT / 'backend' / 'speech.ps1'), '-TextFile', str(text_file), '-OutputFile', str(audio)], check=True, timeout=120, capture_output=True)
    return audio

def render(audio: Path, folder: Path) -> Path:
    global avatar_worker
    render_started = time.perf_counter()
    timings = {}
    if not FFMPEG.is_file():
        raise RuntimeError('FFmpeg not found; set NEXUS_FFMPEG to the existing executable.')
    config = folder / 'inference.json'
    capture = folder / 'frames.npz'
    silent, video = folder / 'silent.mp4', folder / 'avatar.mp4'
    direct_video = os.environ.get('NEXUS_AVATAR_WORKER') == '1' and os.environ.get('NEXUS_DIRECT_VIDEO') == '1'
    config.write_text(json.dumps({'nexus_avatar': {'preparation': False, 'bbox_shift': 0, 'video_path': 'data/video/nexus_test.mp4', 'audio_clips': {'audio_0': str(audio)}}}), encoding='utf-8')
    env = os.environ.copy()
    env['PATH'] = str(FFMPEG.parent) + os.pathsep + env.get('PATH', '')
    command = [sys.executable, '-u', '-m', 'scripts.nexus_benchmark_launcher', 'phase4', '--version', 'v15', '--inference_config', str(config), '--batch_size', '2', '--skip_save_images', '--unet_model_path', 'models/musetalkV15/unet.pth', '--unet_config', 'models/musetalkV15/musetalk.json', '--channels_last', '--cpu_fp16_load', '--timing_mode', 'total', '--capture_output', str(capture)]
    if os.environ.get('NEXUS_AVATAR_WORKER') == '1':
        if avatar_worker is None:
            from backend.avatar_worker import AvatarWorker
            avatar_worker = AvatarWorker(direct_video=direct_video)
        event = avatar_worker.render(audio, silent if direct_video else capture)
        timings['worker_request_seconds'] = event.get('elapsed')
        timings['generation_seconds'] = event.get('metrics', {}).get('total_time')
        timings['worker_start_and_protocol_seconds'] = max(0.0, time.perf_counter() - render_started - (event.get('elapsed') or 0.0))
    else:
        try:
            result = subprocess.run(command, cwd=MUSE, env=env, capture_output=True, text=True, errors='replace', timeout=900)
        except subprocess.TimeoutExpired as exc:
            def decode_output(value):
                return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else (value or '')
            log = decode_output(exc.stdout) + '\n' + decode_output(exc.stderr)
            (folder / 'renderer_timeout.log').write_text(log, encoding='utf-8')
            raise RuntimeError('Avatar generation timed out; diagnostic output saved in the turn folder.') from exc
        if result.returncode:
            raise RuntimeError('Avatar generation failed: ' + (result.stderr or result.stdout)[-1500:])
    if not direct_video:
        encode_started = time.perf_counter()
        subprocess.run([sys.executable, str(ROOT / 'backend' / 'frames_to_video.py'), str(capture), str(silent)], check=True, timeout=300, capture_output=True)
        timings['frame_encoding_seconds'] = time.perf_counter() - encode_started
    mux_started = time.perf_counter()
    subprocess.run([str(FFMPEG), '-nostdin', '-n', '-v', 'error', '-i', str(silent), '-i', str(audio), '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(video)], check=True, timeout=180, capture_output=True)
    timings['audio_mux_seconds'] = time.perf_counter() - mux_started
    timings['render_total_seconds'] = time.perf_counter() - render_started
    (folder / 'render_timings.json').write_text(json.dumps(timings, indent=2), encoding='utf-8')
    return video

async def execute(turn_id: str, session_id: str, text: str) -> None:
    state = turns[turn_id]
    total_started = time.perf_counter()
    timings = {}
    try:
        async with turn_lock:
            timings['queue_seconds'] = time.perf_counter() - total_started
            if session_id not in sessions:
                sessions[session_id] = await asyncio.to_thread(ConversationHistory(OUTPUT / 'conversations.sqlite3').load, session_id)
            history = sessions[session_id]
            messages = [{'role': 'system', 'content': 'You are NexusAI, a helpful conversational assistant. Keep spoken answers concise.'}] + history[-12:] + [{'role': 'user', 'content': text}]
            state['stage'] = 'thinking'
            started = time.perf_counter()
            answer = await asyncio.to_thread(complete, messages)
            timings['llm_seconds'] = time.perf_counter() - started
            state.update(stage='speaking', answer=answer)
            folder = OUTPUT / turn_id
            folder.mkdir(parents=True, exist_ok=False)
            started = time.perf_counter()
            audio = await asyncio.to_thread(synthesize, answer, folder)
            timings['tts_seconds'] = time.perf_counter() - started
            state.update(stage='rendering', audio=f'/media/{turn_id}/reply.wav')
            started = time.perf_counter()
            await asyncio.to_thread(render, audio, folder)
            timings['render_seconds'] = time.perf_counter() - started
            timing_file = folder / 'render_timings.json'
            if timing_file.exists():
                timings.update(json.loads(timing_file.read_text(encoding='utf-8')))
            await asyncio.to_thread(ConversationHistory(OUTPUT / 'conversations.sqlite3').append_turn, session_id, text, answer)
            history.extend([{'role': 'user', 'content': text}, {'role': 'assistant', 'content': answer}])
            timings['turn_seconds'] = time.perf_counter() - total_started
            (folder / 'turn_timings.json').write_text(json.dumps(timings, indent=2), encoding='utf-8')
            state.update(stage='complete', video=f'/media/{turn_id}/avatar.mp4', timings=timings)
    except Exception as exc:
        state.update(stage='error', error=str(exc))

@app.get('/')
def index():
    return FileResponse(ROOT / 'frontend' / 'index.html')

@app.get('/api/status')
def status():
    return {'llm_configured': bool(LLM_MODEL), 'llm_provider': LLM_PROVIDER, 'llm_url': LLM_URL, 'ffmpeg_available': FFMPEG.is_file(), 'speech_input': 'local Whisper or text', 'avatar': 'cached MuseTalk avatar; offline rendering'}

@app.post('/api/session')
def session():
    return {'session_id': uuid.uuid4().hex}

@app.get('/api/session/{session_id}/history')
async def get_history(session_id: str):
    if not re.fullmatch(r'[a-f0-9]{32}', session_id):
        raise HTTPException(400, 'Invalid session ID')
    async with turn_lock:
        return {'messages': await asyncio.to_thread(ConversationHistory(OUTPUT / 'conversations.sqlite3').load, session_id)}

@app.delete('/api/session/{session_id}/history')
async def clear_history(session_id: str):
    if not re.fullmatch(r'[a-f0-9]{32}', session_id):
        raise HTTPException(400, 'Invalid session ID')
    async with turn_lock:
        await asyncio.to_thread(ConversationHistory(OUTPUT / 'conversations.sqlite3').clear, session_id)
        sessions.pop(session_id, None)
    return {'cleared': True}

def transcribe_audio(data: bytes) -> str:
    if not FFMPEG.is_file():
        raise RuntimeError('FFmpeg not found; set NEXUS_FFMPEG to the existing executable.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stt_', dir=OUTPUT) as temporary:
        folder = Path(temporary)
        source, wav = folder / 'input.webm', folder / 'input.wav'
        source.write_bytes(data)
        subprocess.run([str(FFMPEG), '-nostdin', '-v', 'error', '-i', str(source), '-t', '30', '-ac', '1', '-ar', '16000', str(wav)], check=True, timeout=60, capture_output=True)
        result = subprocess.run([sys.executable, '-u', str(ROOT / 'backend' / 'transcribe.py'), str(wav)], check=True, timeout=int(os.environ.get('NEXUS_STT_TIMEOUT', '240')), capture_output=True, text=True, errors='replace')
        for line in result.stdout.splitlines():
            if line.startswith('NEXUS_TRANSCRIPT '):
                return json.loads(line[len('NEXUS_TRANSCRIPT '):])['text']
        raise RuntimeError('Transcription produced no result')

@app.post('/api/transcribe')
async def transcribe(file: UploadFile = File(...)):
    started = time.perf_counter()
    data = await file.read(12 * 1024 * 1024 + 1)
    if not data or len(data) > 12 * 1024 * 1024:
        raise HTTPException(413, 'Audio must be non-empty and at most 12 MiB')
    try:
        text = await asyncio.to_thread(transcribe_audio, data)
    except (RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        raise HTTPException(500, f'Local transcription failed: {exc}') from exc
    return {'text': text, 'transcription_seconds': time.perf_counter() - started}

@app.post('/api/turn')
async def turn(request: TurnRequest):
    if not request.text.strip():
        raise HTTPException(422, 'Text must not be empty')
    turn_id = uuid.uuid4().hex
    turns[turn_id] = {'stage': 'queued'}
    asyncio.create_task(execute(turn_id, request.session_id, request.text.strip()))
    return {'turn_id': turn_id}

@app.get('/api/turn/{turn_id}')
def turn_status(turn_id: str):
    if turn_id not in turns:
        raise HTTPException(404, 'Turn not found')
    return turns[turn_id]

@app.get('/media/{turn_id}/{name}')
def media(turn_id: str, name: str):
    if turn_id not in turns or name not in {'reply.wav', 'avatar.mp4'}:
        raise HTTPException(404, 'Media not found')
    path = OUTPUT / turn_id / name
    if not path.is_file():
        raise HTTPException(404, 'Media not ready')
    return FileResponse(path)
