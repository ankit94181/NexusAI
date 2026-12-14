"""Smoke-test the local WebSocket demo against a running localhost server."""
import asyncio
import base64
import json
import time
from urllib.request import urlopen

import websockets


async def main():
    with urlopen('http://127.0.0.1:8765/', timeout=15) as response:
        if response.status != 200 or b'Experimental frame stream' not in response.read():
            raise RuntimeError('Demo page did not load')
    frames = []
    started = time.monotonic()
    async with websockets.connect('ws://127.0.0.1:8765/stream', max_size=4_000_000, open_timeout=15) as ws:
        async for raw in ws:
                event = json.loads(raw)
                kind = event.get('event')
                if kind in ('loading', 'started'):
                    print(kind, flush=True)
                elif kind == 'error':
                    raise RuntimeError(event['message'])
                elif kind == 'frame':
                    if event['index'] != len(frames):
                        raise RuntimeError('Frames were not delivered in order')
                    jpeg = base64.b64decode(event['jpeg'], validate=True)
                    if not jpeg.startswith(b'\xff\xd8'):
                        raise RuntimeError('Invalid JPEG frame')
                    frames.append(event['elapsed'])
                    if len(frames) in (1, 25, 50):
                        print(f'frame {len(frames)} at {event["elapsed"]:.2f}s', flush=True)
                elif kind == 'complete':
                    if len(frames) != 50 or event['frames'] != 50:
                        raise RuntimeError('Incorrect frame count')
                    print(json.dumps({'frames': len(frames), 'first_frame_seconds': frames[0],
                                      'completion_seconds': event['elapsed'],
                                      'total_with_startup_seconds': time.monotonic()-started}), flush=True)
                    return
    raise RuntimeError('WebSocket closed without completion')


if __name__ == '__main__':
    asyncio.run(asyncio.wait_for(main(), timeout=900))
