# Known issues

- Standalone `import torch` previously exceeded 40 seconds in Windows DLL loading; a subsequent import succeeded in 6.92 seconds. The intermittent delay's cause is unconfirmed.
- The benchmark lock is cooperative. Direct execution of older profiling scripts bypasses it; GitHub Copilot previously launched an overlapping run.
- CPU-loaded FP16 output equivalence and completed peak memory remain unverified.
- The profiler's stage synchronization affects throughput; report synchronized and low-overhead measurements separately.
- FFmpeg is installed in the WinGet Gyan.FFmpeg package but its bin directory is not currently on PATH. Use its absolute path or a per-process PATH override; do not reinstall or change system PATH merely for this reason.
