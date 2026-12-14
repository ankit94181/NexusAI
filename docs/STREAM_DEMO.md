# Experimental local frame-stream demonstration

Run from the project root, after ensuring no other avatar inference job is using the shared GPU lock:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.stream_demo:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765 and select **Start experiment**. The page displays generated JPEG frames as they arrive and reports the time to first frame. The current experiment reads the first two seconds of the user's locally stored speech and uses the user's separately cached photo avatar. Audio is not played by this demonstration; it sends prerecorded audio in four 500 ms chunks and is not a live-microphone or synchronized audiovisual experience. It is local-only and restricted to localhost origins.

Each run starts a GPU worker and can take several minutes to load models. The worker processes one-second windows and places incoming commands in a bounded queue. Once full, the queue applies backpressure; the generator is substantially slower than incoming audio, so delays grow. Disconnect handling and multi-window WebSocket delivery were tested with the user's photo/audio configuration; actual browser interaction has not been verified. The cached avatar and audio file are private local assets and are not in the submission stage.

A local WebSocket test with the user's cached avatar and prerecorded speech delivered 50 ordered JPEG frames: first at 11.125 seconds and completion at 55.141 seconds after stream start, plus model startup; total including startup was 264.438 seconds. This is one short run, not a sustained speed measurement or proof of lip-sync quality.
