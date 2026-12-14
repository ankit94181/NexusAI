"""Local experimental frame-stream demo using prerecorded two-second PCM audio."""
import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import uuid
import wave
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / 'external' / 'MuseTalk'
DEMO_AUDIO = ROOT / 'outputs' / 'track_a_candidate_20261212' / 'candidate_30s_exact.wav'
DEMO_CONFIG = 'configs/inference/nexus_photo_detail_cached_20261213.yaml'
app = FastAPI(title='NexusAI experimental streaming demo')
stream_lock = asyncio.Lock()


@app.get('/')
def index():
    return FileResponse(ROOT / 'frontend' / 'stream_demo.html')


def stop_child(process):
    if process.poll() is None:
        try:
            process.stdin.write('{"action":"shutdown"}\n')
            process.stdin.flush()
            process.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               capture_output=True, timeout=30, check=False,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            else:
                process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


@app.websocket('/stream')
async def stream(ws: WebSocket):
    origin = ws.headers.get('origin')
    if ws.client.host not in ('127.0.0.1', '::1', 'localhost') or (origin and urlparse(origin).hostname not in ('localhost', '127.0.0.1', '::1')):
        await ws.close(code=1008)
        return
    await ws.accept()
    if stream_lock.locked():
        await ws.send_json({'event': 'error', 'message': 'A stream demonstration is already running.'})
        await ws.close()
        return
    async with stream_lock:
        process = None
        sender = None
        started = None
        frames = 0
        try:
            with wave.open(str(DEMO_AUDIO), 'rb') as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise RuntimeError('Demo audio must be mono PCM16 at 16 kHz')
                pcm = wav.readframes(32000)
            if len(pcm) != 64000:
                raise RuntimeError('Demo audio must contain at least two seconds')
            directory = ROOT / 'outputs' / 'stream_ui' / uuid.uuid4().hex
            command = [sys.executable, '-u', '-m', 'scripts.nexus_stream_buffered_experiment',
                       '--version', 'v15', '--inference_config', DEMO_CONFIG,
                       '--batch_size', '2', '--skip_save_images', '--unet_model_path', 'models/musetalkV15/unet.pth',
                       '--unet_config', 'models/musetalkV15/musetalk.json', '--channels_last', '--cpu_fp16_load',
                       '--timing_mode', 'total', '--worker']
            process = subprocess.Popen(command, cwd=MUSE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                       bufsize=1, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            await ws.send_json({'event': 'loading', 'message': 'Loading models. This may take several minutes.'})
            def send(value):
                process.stdin.write(json.dumps(value) + '\n')
                process.stdin.flush()
            async def send_audio():
                start = time.monotonic()
                for index in range(4):
                    await asyncio.sleep(max(0, start + index * .5 - time.monotonic()))
                    payload = base64.b64encode(pcm[index*16000:(index+1)*16000]).decode('ascii')
                    await asyncio.to_thread(send, {'action': 'audio_chunk', 'sequence': index, 'pcm_base64': payload})
                await asyncio.to_thread(send, {'action': 'stream_end'})

            deadline = time.monotonic() + 600
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Worker timed out')
                line = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), timeout=remaining)
                if not line:
                    raise RuntimeError('Worker exited before completing the stream')
                if line.startswith('NEXUS_WORKER '):
                    event = json.loads(line[len('NEXUS_WORKER '):])
                    if event.get('event') == 'error':
                        raise RuntimeError(event.get('error', 'Worker error'))
                    if event.get('event') == 'ready':
                        await asyncio.to_thread(send, {'action': 'stream_start', 'output_dir': str(directory)})
                elif line.startswith('NEXUS_STREAM '):
                    event = json.loads(line[len('NEXUS_STREAM '):])
                    kind = event.get('event')
                    if kind == 'started':
                        started = time.monotonic()
                        deadline = started + 420
                        sender = asyncio.create_task(send_audio())
                        await ws.send_json({'event': 'started', 'message': 'Sending prerecorded audio in 500 ms chunks.'})
                    elif kind == 'frame':
                        expected = directory / f"frame_{frames:08d}.jpg"
                        if event.get('index') != frames or Path(event.get('path', '')).resolve() != expected.resolve():
                            raise RuntimeError('Unexpected frame index or path')
                        jpeg = await asyncio.to_thread(expected.read_bytes)
                        frames += 1
                        await ws.send_json({'event': 'frame', 'index': frames - 1,
                                            'elapsed': time.monotonic() - started,
                                            'jpeg': base64.b64encode(jpeg).decode('ascii')})
                    elif kind == 'complete':
                        if sender:
                            await sender
                        if frames != 50:
                            raise RuntimeError(f'Expected 50 frames, received {frames}')
                        await ws.send_json({'event': 'complete', 'frames': frames,
                                            'elapsed': time.monotonic() - started})
                        break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await ws.send_json({'event': 'error', 'message': str(exc)})
            except (WebSocketDisconnect, RuntimeError):
                pass
        finally:
            if sender and not sender.done():
                sender.cancel()
            if process:
                await asyncio.to_thread(stop_child, process)
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass
