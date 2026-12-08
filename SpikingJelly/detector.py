"""Local GlAIder inspection app. Camera access starts only on explicit request."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64, io, json, threading, time, webbrowser
from collections import deque
import numpy as np
import h5py
import torch
from PIL import Image
from net import GlAIder, functional
from dataset import DATA, WINDOW_US, STEP_US, STEPS, read_recorded, events_to_frames

ROOT = Path(__file__).resolve().parent
models = sorted((ROOT/'runs').glob('*/best.pt'), reverse=True)
files = sorted((DATA/'recorded').rglob('*.hdf5'))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
lock = threading.Lock()
model = current = camera = latest = None
stop = threading.Event()


def load(index):
    global model, current
    if current != index:
        ck = torch.load(models[index], map_location='cpu', weights_only=True)
        net = GlAIder()
        net.load_state_dict(ck['model'])
        model = net.to(device).eval()
        current = index
        model.stats = dict(epoch=ck['epoch'], f1=ck['val']['f1'], recall=ck['val']['recall'])
    return model.stats


@torch.no_grad()
def predict(frames):
    t = time.perf_counter()
    functional.reset_net(model)
    logits = model(frames.unsqueeze(1).to(device))
    score = logits.softmax(1)[0,1].item()
    if not np.isfinite(score):
        raise ValueError('Invalid model output')
    elapsed = (time.perf_counter()-t)*1000
    counts = frames.sum(0).numpy()
    code = (counts[0]>0).astype(np.uint8) + 2*(counts[1]>0)
    palette = np.array([[10,21,32],[255,145,78],[46,220,196],[237,248,255]],np.uint8)
    buf = io.BytesIO()
    Image.fromarray(palette[code]).save(buf, format='PNG')
    return dict(score=score if counts.sum() else None, events=int(counts.sum()), ms=elapsed,
                image=base64.b64encode(buf.getvalue()).decode())


def camera_python():
    import os
    return os.getenv("GLAIDER_CAMERA_PYTHON", str(
        ROOT / "SpikingNeuralNetwork/.camera310/Scripts/python.exe"))


def live_frames(chunks):
    events = np.concatenate([np.column_stack((np.full(len(c), i*STEP_US), c))
                             for i, c in enumerate(chunks)])
    return events_to_frames(events, 0)


def capture():
    global latest, process
    import os, subprocess, struct, tempfile
    python = camera_python()
    ring = deque(maxlen=STEPS)
    try:
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen([python, str(ROOT/"camera_bridge.py")], stdout=subprocess.PIPE,
                                  stderr=errors) as proc:
                process = proc
                try:
                    seq = 0
                    while not stop.is_set():
                        header = proc.stdout.read(4)
                        if not header:
                            errors.seek(0)
                            raise RuntimeError(errors.read().decode(errors="replace")[-350:] or "Camera stopped")
                        n = struct.unpack("<I", header)[0]
                        if n > 2000000:
                            raise ValueError("Invalid camera packet")
                        xyz = np.frombuffer(proc.stdout.read(6*n), dtype="<u2").reshape(n,3)
                        ring.append(xyz)
                        seq += 1
                        if len(ring)==STEPS:
                            latest = (seq, tuple(ring), time.monotonic())
                finally:
                    proc.kill()
    except Exception as exc:
        latest = str(exc)


process = None


def stop_camera():
    stop.set()
    if process and process.poll() is None:
        process.kill()


def request(q):
    global camera, latest
    action = q['action']
    if action=='list':
        return dict(models=[p.parent.name for p in models], files=[p.relative_to(DATA/'recorded').as_posix() for p in files], device=device)
    if action=='stop':
        stop_camera()
        return {}
    if action=='start':
        if camera and camera.is_alive():
            raise ValueError('Camera busy. Stop and retry.')
        stop.clear()
        latest = None
        camera = threading.Thread(target=capture, daemon=True)
        camera.start()
        return {}
    stats = load(q['model'])
    if action=='live':
        item = latest
        if isinstance(item,str):
            raise ValueError(item)
        if item is None:
            return dict(wait=True)
        seq, chunks, stamp = item
        if time.monotonic()-stamp > 2:
            raise ValueError('Camera stream stalled')
        if seq == q.get('last'):
            return dict(wait=True)
        frames = live_frames(chunks)
        return dict(predict(frames), t=(seq-STEPS)*STEP_US, seq=seq)
    path = files[q['file']]
    if action=='info':
        with h5py.File(path) as f:
            d=f['CD/events']
            duration=int(d[-1]['t'])-int(d[0]['t'])+1
        if duration < WINDOW_US:
            raise ValueError('Clip shorter than 12 ms')
        return dict(stats, duration=duration)
    if action=='frame':
        return dict(predict(read_recorded(path,q['t'])),t=q['t'])
    raise ValueError('Unknown action')


class Handler(BaseHTTPRequestHandler):
    def respond(self,status,data,mime):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!='/':
            return self.send_error(404)
        self.respond(200,(ROOT/'detector.html').read_bytes(),'text/html; charset=utf-8')

    def do_POST(self):
        if self.headers.get('Origin')!='http://127.0.0.1:8766' or self.path!='/api':
            return self.send_error(403)
        try:
            q=json.loads(self.rfile.read(min(4096,int(self.headers['Content-Length']))))
            with lock:
                result=request(q)
            self.respond(200,json.dumps(result).encode(),'application/json')
        except Exception as exc:
            self.respond(400,json.dumps(dict(error=str(exc))).encode(),'application/json')


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',8766),Handler) as server:
        print('http://127.0.0.1:8766/   |   Ctrl+C to exit')
        webbrowser.open('http://127.0.0.1:8766/')
        try:
            server.serve_forever()
        finally:
            stop_camera()
