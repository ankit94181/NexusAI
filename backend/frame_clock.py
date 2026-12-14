"""Sample-based 25 FPS timeline for incremental PCM audio and video.

This maps chunk boundaries without rounding each half-second independently.
It does not run MuseTalk or imply that generated frames are synchronized.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class FrameRange:
    first: int
    end: int

    @property
    def count(self):
        return self.end - self.first

class FrameClock:
    def __init__(self, sample_rate=16000, fps=25):
        if sample_rate <= 0 or fps <= 0:
            raise ValueError('sample_rate and fps must be positive')
        self.sample_rate = sample_rate
        self.fps = fps
        self.samples = 0
        self.frames = 0

    def advance(self, samples: int):
        if samples <= 0:
            raise ValueError('samples must be positive')
        self.samples += samples
        end = self.samples * self.fps // self.sample_rate
        result = FrameRange(self.frames, end)
        self.frames = end
        return result
