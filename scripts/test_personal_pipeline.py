"""Exercise the running local API using the user's prerecorded three-second speech."""
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
BASE = 'http://127.0.0.1:8000'

def call(path, data=None, content_type=None, timeout=30):
    headers = {'Content-Type': content_type} if content_type else {}
    try:
        with urlopen(Request(BASE + path, data=data, headers=headers), timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'{path} returned HTTP {exc.code}: {exc.read().decode("utf-8", "replace")}') from exc

audio = (ROOT / 'outputs/photo_avatar_20261213/speech_3s.wav').read_bytes()
boundary = 'nexus-personal-audio-test-boundary'
body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n').encode() + audio + f'\r\n--{boundary}--\r\n'.encode()
started = time.monotonic()
transcript = call('/api/transcribe', body, f'multipart/form-data; boundary={boundary}', timeout=660)
if not transcript.get('text', '').strip():
    raise RuntimeError('Transcription was empty')
print(f'Transcription completed in {time.monotonic()-started:.2f}s', flush=True)
session = call('/api/session', b'')['session_id']
payload = json.dumps({'session_id': session, 'text': transcript['text']}).encode()
turn_id = call('/api/turn', payload, 'application/json')['turn_id']
last_stage = None
deadline = time.monotonic() + 1500
while time.monotonic() < deadline:
    state = call('/api/turn/' + turn_id)
    if state['stage'] != last_stage:
        last_stage = state['stage']
        print(f'{time.monotonic()-started:.2f}s: {last_stage}', flush=True)
    if state['stage'] == 'error':
        raise RuntimeError(state.get('error', 'Turn failed'))
    if state['stage'] == 'complete':
        with urlopen(BASE + state['video'], timeout=30) as response:
            if response.status != 200 or not response.read(1024):
                raise RuntimeError('Video endpoint did not return data')
        folder = ROOT / 'outputs' / 'prototype' / turn_id
        result = {'turn_id': turn_id, 'video': str(folder / 'avatar.mp4'),
                  'transcription_seconds': transcript.get('transcription_seconds'),
                  'total_with_transcription_seconds': time.monotonic()-started,
                  'timings': state.get('timings', {}),
                  'note': 'Prerecorded user audio through HTTP API; not a physical microphone or browser test.'}
        (folder / 'personal_api_test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        break
    time.sleep(5)
else:
    raise TimeoutError('Turn exceeded 1500 seconds')
