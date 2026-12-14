"""Bounded PCM input queue for future incremental avatar inference.

Input is mono, signed PCM16 at 16 kHz. Chunk arrival alone is not streaming
avatar inference; consumers must preserve context and audiovisual timestamps.
"""
from dataclasses import dataclass
import asyncio

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
MAX_SAMPLES = SAMPLE_RATE // 2

@dataclass(frozen=True)
class AudioChunk:
    sequence: int
    start_sample: int
    pcm: bytes

    @property
    def duration_seconds(self):
        return len(self.pcm) / (SAMPLE_RATE * BYTES_PER_SAMPLE)

class AudioChunkQueue:
    def __init__(self, max_chunks=8):
        if max_chunks < 1:
            raise ValueError('max_chunks must be positive')
        self.queue = asyncio.Queue(maxsize=max_chunks)
        self._put_lock = asyncio.Lock()
        self.next_sequence = 0
        self.next_sample = 0

    async def put(self, sequence: int, pcm: bytes):
        if not pcm or len(pcm) % BYTES_PER_SAMPLE or len(pcm) > MAX_SAMPLES * BYTES_PER_SAMPLE:
            raise ValueError('Audio must be non-empty PCM16 and no longer than 500 ms')
        async with self._put_lock:
            if sequence != self.next_sequence:
                raise ValueError('Audio chunks must arrive in order')
            chunk = AudioChunk(sequence, self.next_sample, bytes(pcm))
            await self.queue.put(chunk)
            self.next_sequence += 1
            self.next_sample += len(pcm) // BYTES_PER_SAMPLE

    async def get(self):
        return await self.queue.get()
