"""Capture a real local browser pipeline using prerecorded simulated microphone input.

This is not a physical-microphone test. It uses an isolated headless Edge profile
and records screenshots and timings locally, without publishing any media.
"""
import asyncio
import base64
import json
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/browser_pipeline_evidence_20261214'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
AUDIO = ROOT / 'outputs/photo_avatar_20261213/speech_3s.wav'
if OUT.exists():
    raise RuntimeError('Output exists; refusing to overwrite')
if not EDGE.is_file() or not AUDIO.is_file():
    raise RuntimeError('Edge or prerecorded audio not available')
OUT.mkdir(parents=True)
args = [str(EDGE), '--headless=new', '--remote-debugging-port=9333',
        '--user-data-dir=' + str(OUT / 'edge_profile'), '--no-first-run', '--disable-extensions',
        '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
        '--use-file-for-fake-audio-capture=' + str(AUDIO), '--autoplay-policy=no-user-gesture-required',
        'http://127.0.0.1:8000/']
process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

async def main():
    end = time.monotonic() + 60
    target = None
    while time.monotonic() < end:
        try:
            with urlopen('http://127.0.0.1:9333/json', timeout=2) as response:
                pages = json.load(response)
            target = next((p for p in pages if p.get('type') == 'page' and '127.0.0.1:8000' in p.get('url', '')), None)
            if target:
                break
        except OSError:
            pass
        await asyncio.sleep(1)
    if not target:
        raise RuntimeError('Browser debugging endpoint did not expose the local page')
    started = time.monotonic()
    history = []
    async with websockets.connect(target['webSocketDebuggerUrl'], max_size=20_000_000) as ws:
        next_id = 0
        async def command(method, params=None):
            nonlocal next_id
            next_id += 1
            request_id = next_id
            await ws.send(json.dumps({'id': request_id, 'method': method, 'params': params or {}}))
            while True:
                response = json.loads(await ws.recv())
                if response.get('id') == request_id:
                    if 'error' in response:
                        raise RuntimeError(response['error'].get('message', 'Browser error'))
                    return response.get('result', {})
        async def evaluate(expression):
            response = await command('Runtime.evaluate', {'expression': expression, 'returnByValue': True, 'awaitPromise': True})
            if response.get('exceptionDetails'):
                raise RuntimeError('Browser JavaScript failed')
            return response.get('result', {}).get('value')
        async def capture(name):
            image = await command('Page.captureScreenshot', {'format': 'png'})
            (OUT / (name + '.png')).write_bytes(base64.b64decode(image['data']))
            history.append({'stage': name, 'seconds': round(time.monotonic() - started, 2)})
            print(name, flush=True)

        await command('Page.enable')
        await command('Runtime.enable')
        await command('Emulation.setDeviceMetricsOverride', {'width': 1280, 'height': 900, 'deviceScaleFactor': 1, 'mobile': False})
        await asyncio.sleep(3)
        await capture('01_ready')
        available = await evaluate("Boolean(navigator.mediaDevices && window.MediaRecorder && document.querySelector('#mic') && !document.querySelector('#mic').disabled)")
        if not available:
            raise RuntimeError('Browser microphone recording is unavailable')
        await evaluate("document.querySelector('#mic').click()")
        await asyncio.sleep(4)
        await capture('02_recording_simulated')
        await evaluate("document.querySelector('#mic').click()")
        deadline = time.monotonic() + 720
        while time.monotonic() < deadline:
            state = await evaluate("({text:document.querySelector('#text').value,status:document.querySelector('#status').textContent,error:document.querySelector('#error').textContent})")
            if state['error']:
                raise RuntimeError('Browser transcription failed: ' + state['error'])
            if state['text'].strip():
                break
            await asyncio.sleep(3)
        else:
            raise TimeoutError('Transcription did not complete')
        await capture('03_transcribed')
        await evaluate("document.querySelector('#form').requestSubmit()")
        seen = set()
        deadline = time.monotonic() + 1500
        while time.monotonic() < deadline:
            state = await evaluate("({status:document.querySelector('#status').textContent,error:document.querySelector('#error').textContent,video:document.querySelector('#avatar').getAttribute('src')})")
            if state['error']:
                raise RuntimeError('Browser turn failed: ' + state['error'])
            stage = state['status']
            if stage in ('thinking', 'speaking', 'rendering') and stage not in seen:
                seen.add(stage)
                await capture('04_' + stage)
            if state['video']:
                await asyncio.sleep(3)
                await capture('05_avatar_complete')
                result = {'stages': history, 'video_url': state['video'],
                          'total_seconds': round(time.monotonic()-started, 2),
                          'note': 'Headless browser with prerecorded simulated microphone input; not a physical microphone test.'}
                (OUT / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
                print(json.dumps(result, indent=2), flush=True)
                return
            await asyncio.sleep(3)
        raise TimeoutError('Avatar turn did not complete')

try:
    asyncio.run(asyncio.wait_for(main(), timeout=2400))
finally:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=30, check=False)
