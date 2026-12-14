import asyncio
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi.testclient import TestClient

import backend.app as backend
from backend.avatar_worker import AvatarWorker


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        backend.sessions.clear()
        backend.turns.clear()
        (backend.ROOT / 'outputs').mkdir(parents=True, exist_ok=True)
        self.temp_dir = TemporaryDirectory(dir=str(backend.ROOT / 'outputs'))
        self.output_patch = patch.object(backend, 'OUTPUT', Path(self.temp_dir.name))
        self.output_patch.start()
        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(self.output_patch.stop)

    def test_successful_turn_commits_history_after_render(self):
        with TemporaryDirectory(dir=str(backend.ROOT / 'outputs')) as directory:
            backend.turns['turn'] = {'stage': 'queued'}
            with patch.object(backend, 'OUTPUT', Path(directory)), patch.object(backend, 'complete', return_value='Hello'), patch.object(backend, 'synthesize', side_effect=lambda text, folder: folder / 'reply.wav'), patch.object(backend, 'render', side_effect=lambda audio, folder: folder / 'avatar.mp4'):
                asyncio.run(backend.execute('turn', 'session', 'Hi'))
            self.assertEqual(backend.turns['turn']['stage'], 'complete')
            self.assertEqual(backend.sessions['session'], [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello'}])

    def test_failed_turn_does_not_commit_history(self):
        backend.turns['turn'] = {'stage': 'queued'}
        with patch.object(backend, 'complete', side_effect=RuntimeError('server unavailable')):
            asyncio.run(backend.execute('turn', 'session', 'Hi'))
        self.assertEqual(backend.turns['turn']['stage'], 'error')
        self.assertIn('server unavailable', backend.turns['turn']['error'])
        self.assertEqual(backend.sessions['session'], [])

    def test_unconfigured_model_fails_explicitly(self):
        with patch.object(backend, 'LLM_MODEL', ''):
            with self.assertRaisesRegex(RuntimeError, 'NEXUS_LLM_MODEL'):
                backend.complete([])

    def test_ollama_disables_thinking_and_releases_model(self):
        response = io.BytesIO(b'{"message":{"content":"Hello"}}')
        with patch.object(backend, 'LLM_MODEL', 'qwen3:1.7b'), patch.object(backend, 'LLM_PROVIDER', 'ollama'), patch.object(backend, 'urlopen', return_value=response) as request:
            self.assertEqual(backend.complete([{'role': 'user', 'content': 'Hi'}]), 'Hello')
        payload = json.loads(request.call_args.args[0].data)
        self.assertFalse(payload['think'])
        self.assertEqual(payload['keep_alive'], '0')

    def test_worker_error_stops_worker(self):
        worker = AvatarWorker()
        worker.events.put({'event': 'error', 'error': 'bad input'})
        with patch.object(worker, '_stop') as stop:
            with self.assertRaisesRegex(RuntimeError, 'bad input'):
                worker._wait('result', 1, 'id')
            stop.assert_called_once()

    def test_worker_timeout_stops_worker(self):
        worker = AvatarWorker()
        with patch.object(worker, '_stop') as stop:
            with self.assertRaises(TimeoutError):
                worker._wait('ready', 0.01)
            stop.assert_called_once()

    def test_direct_renderer_skips_frame_archive_conversion(self):
        from unittest.mock import MagicMock
        folder = Path(self.temp_dir.name)
        worker = MagicMock()
        worker.render.return_value = {'elapsed': 1.0, 'metrics': {'total_time': 0.8}}
        with patch.dict('os.environ', {'NEXUS_AVATAR_WORKER': '1', 'NEXUS_DIRECT_VIDEO': '1'}), patch.object(backend, 'avatar_worker', worker), patch.object(backend, 'FFMPEG', folder / 'ffmpeg.exe'), patch('pathlib.Path.is_file', return_value=True), patch.object(backend.subprocess, 'run') as run:
            backend.render(folder / 'reply.wav', folder)
        self.assertEqual(worker.render.call_args.args[1], folder / 'silent.mp4')
        self.assertEqual(run.call_count, 1)

    def test_transcription_endpoint_returns_text(self):
        with patch.object(backend, 'transcribe_audio', return_value='hello'):
            response = TestClient(backend.app).post('/api/transcribe', files={'file': ('speech.webm', b'audio', 'audio/webm')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['text'], 'hello')
        self.assertGreaterEqual(response.json()['transcription_seconds'], 0)

    def test_transcription_rejects_empty_audio(self):
        response = TestClient(backend.app).post('/api/transcribe', files={'file': ('speech.webm', b'', 'audio/webm')})
        self.assertEqual(response.status_code, 413)

    def test_completed_turn_survives_cache_reset(self):
        backend.turns['first'] = {'stage': 'queued'}
        with patch.object(backend, 'complete', return_value='Hello'), patch.object(backend, 'synthesize', side_effect=lambda text, folder: folder / 'reply.wav'), patch.object(backend, 'render', side_effect=lambda audio, folder: folder / 'avatar.mp4'):
            asyncio.run(backend.execute('first', 'session', 'Hi'))
        backend.sessions.clear()
        backend.turns['second'] = {'stage': 'queued'}
        with patch.object(backend, 'complete', return_value='Welcome back') as complete, patch.object(backend, 'synthesize', side_effect=lambda text, folder: folder / 'reply.wav'), patch.object(backend, 'render', side_effect=lambda audio, folder: folder / 'avatar.mp4'):
            asyncio.run(backend.execute('second', 'session', 'Again'))
        self.assertIn({'role': 'user', 'content': 'Hi'}, complete.call_args.args[0])
        self.assertEqual(backend.turns['second']['stage'], 'complete')

    def test_history_view_and_clear_are_session_scoped(self):
        from backend.history import ConversationHistory
        store = ConversationHistory(backend.OUTPUT / 'conversations.sqlite3')
        first, second = 'a' * 32, 'b' * 32
        store.append_turn(first, 'one', 'reply one')
        store.append_turn(second, 'two', 'reply two')
        client = TestClient(backend.app)
        self.assertEqual(len(client.get(f'/api/session/{first}/history').json()['messages']), 2)
        self.assertEqual(client.delete(f'/api/session/{first}/history').status_code, 200)
        self.assertEqual(store.load(first), [])
        self.assertEqual(len(store.load(second)), 2)
        self.assertEqual(client.get('/api/session/invalid/history').status_code, 400)


if __name__ == '__main__':
    unittest.main()
