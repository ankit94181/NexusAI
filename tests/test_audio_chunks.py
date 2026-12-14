import asyncio
import unittest
from backend.audio_chunks import AudioChunkQueue

class AudioChunkTests(unittest.IsolatedAsyncioTestCase):
    async def test_timestamps_follow_actual_samples(self):
        q = AudioChunkQueue()
        await q.put(0, bytes(16000))
        await q.put(1, bytes(3200))
        a, b = await q.get(), await q.get()
        self.assertEqual((a.start_sample, a.duration_seconds), (0, 0.5))
        self.assertEqual((b.start_sample, b.duration_seconds), (8000, 0.1))

    async def test_rejects_gaps_odd_and_oversized_payloads(self):
        q = AudioChunkQueue()
        for seq, data in [(1, bytes(2)), (0, b'x'), (0, bytes(16002))]:
            with self.assertRaises(ValueError):
                await q.put(seq, data)
        self.assertEqual(q.next_sequence, 0)

    async def test_backpressure_does_not_drop_or_advance_cancelled_chunk(self):
        q = AudioChunkQueue(max_chunks=1)
        await q.put(0, bytes(2))
        task = asyncio.create_task(q.put(1, bytes(2)))
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(q.next_sequence, 1)
        await q.get()
        await q.put(1, bytes(2))
        self.assertEqual((await q.get()).start_sample, 1)
