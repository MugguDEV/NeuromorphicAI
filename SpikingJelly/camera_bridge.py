"""Run under the Python version matching OpenEB. Send 2 ms event slices to detector.py."""
import sys
import struct
import numpy as np
from metavision_core.event_io import EventsIterator

if __name__ == '__main__':
    # A recording allows a hardware-free check of the binary protocol.
    path = sys.argv[1] if len(sys.argv) > 1 else ''
    stream = EventsIterator(input_path=path, mode='delta_t', delta_t=2000, relative_timestamps=True)
    if tuple(stream.get_size()) != (720,1280):
        raise ValueError('Expected 1280 × 720')
    for events in stream:
        packed = np.empty((len(events),3),dtype='<u2')
        for i,k in enumerate(('x','y','p')):
            packed[:,i] = events[k]
        sys.stdout.buffer.write(struct.pack('<I', len(events)) + packed.tobytes())
        sys.stdout.buffer.flush()
