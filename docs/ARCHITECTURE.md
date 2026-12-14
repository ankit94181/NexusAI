# Architecture

Target: microphone → streaming speech recognition → conversation management and language model → streaming speech synthesis → audio features → avatar generation → synchronized live rendering. The current verified implementation is offline MuseTalk V1.5 video generation with cached avatars; streaming and conversational integration remain future work.

MuseTalk lives at `external/MuseTalk`. Preserve its working scripts and model weights. Experimental scripts in its `scripts` directory are separate from production inference.

The initial turn-based prototype uses `backend/app.py` (FastAPI), `frontend/index.html`, a configurable local language-model endpoint, Windows System.Speech synthesis, and the experimental MuseTalk renderer. Text input is available. One turn runs at a time and video is generated offline before playback. Completed conversation text is stored locally in SQLite, with a session ID retained by the browser; the UI can display and delete the current session's text after confirmation. Generated media files remain after deletion. No streaming, interruption, authentication, or production security is implemented.

The browser microphone path now records audio locally and sends it to `/api/transcribe`; existing FFmpeg and a CPU Whisper-tiny subprocess transcribe it without a cloud speech provider. The transcript is presented for user review before sending. The actual browser recording flow remains untested.

Reference review (2026-12-12): [LiveTalking](https://github.com/lipku/LiveTalking) separates session/API, TTS, inference and WebRTC output and supports interruption. Its documented test environment is Ubuntu, not this Windows/PyTorch configuration; its package requirements and model licenses require separate review before integration. Product reference patterns include session-based audio/video transport and interruptible turns: [Tavus](https://www.tavus.io/cvi), [HeyGen LiveAvatar](https://help.heygen.com/en/articles/12758866-liveavatar-faq), and [Beyond Presence](https://docs.bey.dev/api-reference/sessions/create-speech-to-video-session). These are experience references, not configured services.
