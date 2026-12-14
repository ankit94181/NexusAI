# Playback interruption experiment ? 2026-12-15

Open `http://127.0.0.1:8000/ui/interrupt_experiment.html` while the existing local prototype server is running. This separate page preserves the original UI and backend. Pressing **Stop playback**, starting microphone recording or sending text pauses the avatar video immediately. A headless Edge browser smoke test (`scripts/test_interrupt_experiment.py`) verified all three triggers with a simulated microphone, without GPU inference.

This is playback interruption only. The application remains turn-based: it does not cancel a render already running, interrupt model inference, continuously listen, or establish full-duplex conversation. A physical microphone, audible response, user interaction and interruption latency have not been evaluated in this experiment. The browser test replaces `video.pause` with a counter to test the UI event paths; it does not test real media playback.
