"""Replay a Blender DAT clip through OpenEB without opening the camera."""
import subprocess
import struct
import io
import numpy as np
from detector import ROOT, camera_python, live_frames, predict, load
from dataset import DATA, read_blender

if __name__ == '__main__':
    clip = next((DATA/'blender').rglob('train/intact/*.dat'))
    data = io.BytesIO(subprocess.check_output(
        [camera_python(), str(ROOT/'camera_bridge.py'), str(clip)], timeout=120))
    slices = []
    for i in range(7):
        n, = struct.unpack('<I', data.read(4))
        slices.append(np.frombuffer(data.read(6*n), dtype='<u2').reshape(n, 3))
    frames = live_frames(slices[1:])
    expected = read_blender(clip.with_suffix('.h5'))
    print('Events DAT / H5:', int(frames.sum()), int(expected.sum()))
    assert frames.equal(expected), 'Inconsistent event encoding'
    load(0)
    print('Checkpoint score:', predict(frames)['score'])
