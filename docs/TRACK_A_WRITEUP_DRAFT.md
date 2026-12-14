# Track A — working draft (not ready for submission)

## Prototype and design

NexusAI currently runs a turn-based local conversation: browser recording, local Whisper speech recognition, Qwen 3 1.7B through Ollama, Windows speech synthesis, and MuseTalk 1.5 to animate a cached reference. A persistent worker retains MuseTalk models between turns. The application saves the resulting video and serves it for playback. This is an offline, turn-based prototype; it does not yet support live frame streaming, simultaneous listening and speaking, or interruption.

The avatar model is loaded on the CPU, converted to FP16, and transferred to the GPU. This experimental approach reduced peak GPU reservation in a short benchmark relative to the original model-loading path. The paths produced identical final frames for two tested three-second clips with the same cached avatar. The test does not establish equivalence for every identity or subjective quality.

The machine has an RTX 5060 Laptop GPU with 8 GB VRAM. A completed example turn measured 9.61 s for the LLM, 2.12 s for TTS and 79.29 s for rendering, or 91.03 s total. This is one run under its particular conditions, not a latency guarantee. Generated video is played at 25 FPS; that playback rate must not be confused with generation throughput.

## Validation and limitations

The user confirmed that the source and speech are theirs. A new photo-avatar draft has 750 frames at 842×1264 and audio/video streams lasting 30.0 seconds, starting together; timestamps do not verify perceptual lip sync. The user judged prior photo-based lip sync poor and has not approved this draft. The source photo contains a watermark. One recorded-user-audio HTTP test completed transcription, LLM response, synthesis and photo-avatar delivery in 205.69 seconds, including 24.41 seconds of transcription; it did not exercise a physical microphone or browser.

Sustained real-time streaming and natural idle are not yet established. A tiny isolated four-parameter output-bias fit on eight frames decreased latent reconstruction MSE on five later frames from 0.2228 to 0.1960; it used 0.0257 hours of GPU-allocation wall time. This is not full fine-tuning or evidence of visual or lip-sync improvement. An adjusted before/after video comparison was interrupted by system slowdown; the original checkpoint is unchanged and the adjustment is not deployed.

Original SyncNet v2 was validated on its official example and applied to a manually selected fixed 224×224 face crop of the 30-second draft: minimum distance (LSE-D) 8.581 and confidence (LSE-C) 2.882, with an offset of -2 frames. Crop selection, static imagery and preprocessing limit benchmark comparability. OpenCV YuNet/SFace measured mean cosine 0.808 against a separate reference photo across ten frames; this is not a percentage or proof of identity. The mean against the generation source was 0.977 and is inflated by unchanged regions. Neither metric establishes perceptual quality. A local WebSocket test with the user's prerecorded audio and avatar emitted 50 ordered frames: first at 11.125 seconds and completion at 55.141 seconds, excluding model startup. The display has not been verified in a browser; it does not play audio and is not real-time.

The Tavus and Nuance Labs product pages were reviewed, but interactive demonstrations have not been personally tested. First-hand impressions should be added only after actually using them.

## Production direction

For a three-month, eight-GPU effort, first establish a streaming audio-to-feature pipeline with context-aware chunking, timestamped frame output, backpressure and interruption. Benchmark each component and quality on held-out identities and audio. Investigate batching, model distillation and deployment-specific GPU acceleration with numerical and visual regression checks. Reserve time for concurrency, session isolation, speech quality, privacy, monitoring and failure recovery. Sub-600 ms end-to-end latency remains a target, not a measured result.

## Submission items still to complete

Record a 3–5 minute end-to-end demo, produce a reproducible README, prepare the requested outputs and metrics, disclose third-party models/code and AI assistance, and share a repository only after checking privacy and model licenses. This document is a draft and intentionally does not invent missing results.
