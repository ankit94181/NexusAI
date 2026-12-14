"""Opt-in persistent MuseTalk process with bounded startup and request waits."""
import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / 'external' / 'MuseTalk'
MARKER = 'NEXUS_WORKER '

class AvatarWorker:
    def __init__(self, direct_video=False):
        self.direct_video = direct_video
        self.process = None
        self.events = queue.Queue()
        self.logs = deque(maxlen=50)
        self.lock = threading.Lock()
        atexit.register(self.close)

    def _read_output(self, process, events):
        for line in process.stdout:
            self.logs.append(line.rstrip())
            if line.startswith(MARKER):
                try:
                    events.put(json.loads(line[len(MARKER):]))
                except json.JSONDecodeError:
                    events.put({'event': 'error', 'error': 'Invalid worker response'})
        events.put({'event': 'exit', 'error': 'Avatar worker exited'})

    def _wait(self, expected, timeout, request_id=None):
        deadline = time.monotonic() + timeout
        while True:
            try:
                event = self.events.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty as exc:
                self._stop()
                raise TimeoutError('Avatar worker timed out: ' + '\n'.join(self.logs)[-2000:]) from exc
            if event.get('event') in ('error', 'exit'):
                self._stop()
                raise RuntimeError(event.get('error', 'Avatar worker failed'))
            if event.get('event') == expected and (request_id is None or event.get('id') == request_id):
                return event
            if time.monotonic() >= deadline:
                self._stop()
                raise TimeoutError('Avatar worker response deadline exceeded')

    def start(self):
        if self.process and self.process.poll() is None:
            return
        self.events = queue.Queue()
        self.logs.clear()
        module = 'scripts.nexus_phase4_video_worker' if self.direct_video else 'scripts.nexus_phase4_worker'
        avatar_config = os.environ.get('NEXUS_AVATAR_CONFIG', 'configs/inference/nexus_profile.yaml')
        command = [sys.executable, '-u', '-m', module, '--version', 'v15', '--inference_config', avatar_config, '--batch_size', '2', '--skip_save_images', '--unet_model_path', 'models/musetalkV15/unet.pth', '--unet_config', 'models/musetalkV15/musetalk.json', '--channels_last', '--cpu_fp16_load', '--timing_mode', 'total', '--worker']
        self.process = subprocess.Popen(command, cwd=MUSE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        threading.Thread(target=self._read_output, args=(self.process, self.events), daemon=True).start()
        self._wait('ready', int(os.environ.get('NEXUS_WORKER_START_TIMEOUT', '300')))

    def render(self, audio: Path, capture: Path):
        with self.lock:
            self.start()
            request_id = uuid.uuid4().hex
            try:
                output_key = 'video_output' if self.direct_video else 'capture_output'
                self.process.stdin.write(json.dumps({'id': request_id, 'audio_path': str(audio), output_key: str(capture)}) + '\n')
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                self._stop()
                raise RuntimeError('Could not send request to avatar worker') from exc
            return self._wait('result', int(os.environ.get('NEXUS_WORKER_TURN_TIMEOUT', '600')), request_id)

    def _stop(self):
        process, self.process = self.process, None
        if process and process.poll() is None:
            # The venv launcher creates a Python child on Windows; stop only this
            # process tree so a timed-out renderer cannot retain the GPU lock.
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=15, check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            else:
                process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def close(self):
        with self.lock:
            process = self.process
            if process and process.poll() is None:
                try:
                    process.stdin.write('{"action":"shutdown"}\n')
                    process.stdin.flush()
                    process.wait(timeout=10)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self._stop()
            self.process = None
