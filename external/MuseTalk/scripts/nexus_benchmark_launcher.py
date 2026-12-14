"""Run cooperating NexusAI benchmarks under the shared Windows lock.

Usage: python -m scripts.nexus_benchmark_launcher {original,phase4} [arguments]
Direct execution of older scripts bypasses this cooperative lock.
"""
import msvcrt
import os
import runpy
import sys

if len(sys.argv) < 2 or sys.argv[1] not in ('original', 'phase4', 'self-test'):
    raise SystemExit('Usage: python -m scripts.nexus_benchmark_launcher {original,phase4} [arguments]')

selection = sys.argv[1]
module = 'scripts.realtime_profile' if selection == 'original' else 'scripts.nexus_phase4_pipeline'
sys.argv = [module] + sys.argv[2:]

if selection == 'phase4':
    # The experimental module owns and releases the same lock itself.
    runpy.run_module(module, run_name='__main__', alter_sys=True)
else:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nexus_benchmark.lock')
    with open(path, 'a+b') as lock_file:
        try:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('Another cooperating NexusAI benchmark holds the lock.')
        try:
            if selection == 'self-test':
                print('Launcher self-test: shared lock acquired; no models loaded.', flush=True)
            else:
                runpy.run_module(module, run_name='__main__', alter_sys=True)
        finally:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
