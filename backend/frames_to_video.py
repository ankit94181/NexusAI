import sys
import cv2
import numpy as np

with np.load(sys.argv[1]) as archive:
    frames = archive['frames']
height, width = frames.shape[1:3]
writer = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*'mp4v'), 25, (width, height))
if not writer.isOpened():
    raise RuntimeError('Unable to open video writer')
try:
    for frame in frames:
        writer.write(frame)
finally:
    writer.release()
