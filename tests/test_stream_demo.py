import unittest
from types import SimpleNamespace
from unittest.mock import patch

from starlette.websockets import WebSocketDisconnect

from backend import stream_demo


class FakeSocket:
    def __init__(self, host='127.0.0.1', origin='http://127.0.0.1:8765', disconnect=False):
        self.client = SimpleNamespace(host=host)
        self.headers = {'origin': origin}
        self.disconnect = disconnect
        self.accepted = False
        self.closed = False

    async def accept(self):
        self.accepted = True

    async def send_json(self, value):
        if self.disconnect:
            raise WebSocketDisconnect(code=1006)

    async def close(self, code=1000):
        self.closed = True
        if self.disconnect:
            raise WebSocketDisconnect(code=1006)


class FakeWave:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def getnchannels(self): return 1
    def getsampwidth(self): return 2
    def getframerate(self): return 16000
    def readframes(self, count): return b'\0' * (count * 2)


class StreamDemoTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_nonlocal_origin_before_accept(self):
        ws = FakeSocket(origin='https://example.com')
        await stream_demo.stream(ws)
        self.assertFalse(ws.accepted)
        self.assertTrue(ws.closed)

    async def test_disconnected_client_during_startup_is_cleaned_up(self):
        ws = FakeSocket(disconnect=True)
        process = SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0)
        with patch.object(stream_demo.subprocess, 'Popen', return_value=process), patch.object(stream_demo.wave, 'open', return_value=FakeWave()):
            await stream_demo.stream(ws)
        self.assertTrue(ws.accepted)
        self.assertTrue(ws.closed)


if __name__ == '__main__':
    unittest.main()
