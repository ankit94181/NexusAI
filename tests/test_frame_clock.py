import unittest
from backend.frame_clock import FrameClock

class FrameClockTests(unittest.TestCase):
    def test_half_second_chunks_do_not_drop_half_frames(self):
        clock = FrameClock()
        ranges = [clock.advance(8000) for _ in range(60)]
        self.assertEqual([r.count for r in ranges[:4]], [12, 13, 12, 13])
        self.assertEqual(sum(r.count for r in ranges), 750)
        self.assertEqual(ranges[-1].end, 750)

    def test_variable_chunk_boundaries_have_same_frame_count(self):
        clock = FrameClock()
        for samples in [1, 3199, 4800, 6400, 1600]:
            clock.advance(samples)
        self.assertEqual(clock.frames, 25)

    def test_invalid_samples_rejected(self):
        with self.assertRaises(ValueError):
            FrameClock().advance(0)
