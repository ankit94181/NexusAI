# Lip-sync crop comparison ? 2026-12-15

Three pre-existing, separately rendered three-second clips used the same personal photo, audio, weights and inference settings. They differ in the face-box landmark shift: 0, +10 and -10. A locally generated side-by-side video is `outputs/lipsync_comparison_20261215/three_way_comparison.mp4`; it contains private personal media and is not included in the public repository.

To compare consistently, each generated frame was cropped using the same baseline box (x=345, y=490, width=198, height=262), resized to 224?224, and scored on CPU with the same original SyncNet v2 checkpoint. Lower distance and higher confidence are preferable for this evaluator.

| Crop shift | Distance | Confidence | Offset (frames) |
|---|---:|---:|---:|
| 0 | 7.940 | 0.951 | 13 |
| +10 | 8.309 | 0.854 | 13 |
| -10 | 8.264 | 0.820 | -2 |

These three-second fixed-crop measurements are unstable and extremely limited: the 13-frame estimates approach the 15-frame search boundary. They do not prove which variant looks or synchronizes better, and are not directly comparable to full-video tracked-face benchmarks. The baseline scores slightly better by distance/confidence on this sample, but no quality improvement has been established. No variant was deployed and human visual review remains necessary.

The unmodified models, earlier clips, existing avatar cache and production scripts remain unchanged. A comparison video and scoring inputs were created separately. No GPU inference was run for this comparison.

## Owner review

The owner reviewed the three-way comparison and preferred the baseline (zero shift). The baseline remains selected; this preference does not imply that its lip-sync issue is resolved.
