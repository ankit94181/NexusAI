# NexusAI: local conversational avatar prototype

NexusAI is an experimental, turn-based pipeline: browser microphone recording or text → local speech transcription → an Ollama language model → Windows speech synthesis → MuseTalk 1.5 avatar rendering → video playback. It is a prototype, not a real-time conversational avatar. Lip-sync quality, streaming, interruption, and several assignment requirements remain incomplete; see `docs/TRACK_A_ASSIGNMENT.md`.

## Run on the existing Windows setup

From PowerShell in the project root, with the existing virtual environment, MuseTalk files, model weights, cached avatar, FFmpeg and Ollama already available:

```powershell
.\run_local.ps1
```

Open http://127.0.0.1:8000/ui/index.html. Type a message or record speech, review the transcript, and send it. Rendering happens after the text answer and can take minutes. The browser may request microphone access.

On the existing personal setup, `.\run_personal_demo.ps1` selects the separately cached personal photo avatar and experimental direct-video path. One prerecorded-audio-to-avatar HTTP test completed in 205.69 seconds including transcription; physical microphone and browser behavior were not validated in that test. Lip sync remains unapproved. A separate experimental frame-display page is documented in `docs/STREAM_DEMO.md`; it uses prerecorded audio, does not play sound, and is not live conversation.

The launcher selects Ollama model `qwen3:1.7b` and CPU inference for the LLM, and enables a persistent avatar worker. Ollama must already be running with that model available. The default local LLM endpoint is `http://127.0.0.1:11434/api/chat`. The server listens on localhost.

## Existing dependencies and configuration

The tested machine is Windows with an NVIDIA RTX 5060 Laptop GPU (8 GB), CUDA-enabled PyTorch, the project's `.venv`, and MuseTalk under `external/MuseTalk`. The model checkpoints, Whisper and VAE assets, face-processing assets and a preprocessed `nexus_avatar` cache must already be present. See `docs/ARCHITECTURE.md` and `docs/KNOWN_ISSUES.md`. This repository has not yet been validated as a clean installation on another machine.

`NEXUS_FFMPEG` can point to an existing `ffmpeg.exe` if the machine-specific default path is unavailable. `NEXUS_DIRECT_VIDEO=1` enables an experimental direct-video path. The normal launcher controls the local Ollama and persistent-worker settings; see `backend/app.py` for other environment variables and their defaults. Do not expose the local endpoint publicly without adding appropriate access controls.

## Privacy and output

Conversation history and generated audio/video are saved locally under the project. Identity photos and recordings are personal data; review and exclude them, model weights, caches, virtual environments, generated outputs, and credentials before sharing a repository. This curated source package excludes personal media and model weights. It has not been independently security-audited or verified on a clean machine.

## Validation status

One measured end-to-end example took about 91 seconds; timing varies significantly. A separate experimental two-window chunked-audio test emitted 50 ordered frames, with the first at 16.06 seconds and completion at 68.78 seconds after stream start. Input blocked while a window was rendered. It is not integrated with the browser and does not demonstrate sustained real-time streaming. Playback at 25 FPS does not mean generation at 25 FPS.

The submitted-person photo and speech were confirmed by the user, but the user rejected the current lip-sync quality. A small output-bias fit and provisional SyncNet and identity measurements are documented, but visual improvement is unproven. Standard tracked-face evaluation, natural idle, real-time streaming, and a satisfactory lip-synced 30-second output remain outstanding. See `docs/TRACK_A_WRITEUP_DRAFT.md` for the current draft and known gaps.

## Attribution

This prototype uses MuseTalk 1.5 and its bundled third-party components, Whisper, Ollama with Qwen 3, PyTorch, FFmpeg, Windows speech synthesis, and AI coding assistance. Consult `external/MuseTalk/NOTICE` and each component's applicable license before distributing code, model weights, or outputs. The precise dependency and model attribution list still needs a release review.
