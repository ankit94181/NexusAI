# Isolated four-parameter fitting experiment

An experimental closed-form least-squares fit adjusted four additive UNet output-channel bias values. The original checkpoint was frozen and not overwritten. This is a small output calibration, not full model fine-tuning.

The source was one 30-second personal recording. Eight frames at 2–9 seconds were used to fit the values; five frames at 15–19 seconds were held out by time. A fixed face crop, the original cached reference, and audio features from that recording were used. This is a very small, correlated dataset, not an independent-subject evaluation. GPU-allocation wall time for loading and the experiment was 0.02568 hours; it is not a measure of active GPU compute time.

| Latent reconstruction MSE | Before | After |
| --- | ---: | ---: |
| Fit frames | 0.2040 | 0.1832 |
| Time-held-out frames | 0.2228 | 0.1960 |

The held-out latent loss decreased by approximately 12%. This does **not** show improved video appearance, identity, or lip synchronization. A longer adjusted render was interrupted during system slowdown; subsequently, identical-audio two-second held-out before/after clips completed. Mean fixed-crop pixel error was 0.1415 before and 0.1363 after; lower-face error was 0.1543 and 0.1441. On this very short sample, SyncNet LSE-style distance was 10.726 before and 10.747 after, confidence 1.858 and 1.909, with offset -14 frames for both. These mixed, noisy results do not establish better lip sync or visual quality. Human review and more representative evaluation remain necessary. No adjusted output was deployed.

`nexus_bias_fit_experiment.py` documents the exact method and creates a separate delta and metrics; reproduction needs the original checkpoint and the user's private recording and cache, none of which are included. The evaluation worker is an experimental copy and does not replace the standard inference path.
