"""Full-loop benchmark on the Pi: decode video -> resize -> Coral -> joint angles, timed per stage.

Usage:  python full_loop.py traj01.mp4 observer_int8_edgetpu.tflite --out preds_mp4.npz
"""
import argparse, time
import numpy as np
import cv2
from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("model")
p.add_argument("--out", default="preds.npz")
args = p.parse_args()

interp = make_interpreter(args.model)
interp.allocate_tensors()
w, h = common.input_size(interp)
s_out, z_out = interp.get_output_details()[0]["quantization"]

common.set_input(interp, np.zeros((h, w, 3), np.uint8))   # warm-up: load the model onto the Coral
interp.invoke()

cap = cv2.VideoCapture(args.video)
assert cap.isOpened(), f"can't open {args.video}"
stages = ["decode", "resize", "coral", "post", "total"]
times = {k: [] for k in stages}
preds = []

t_start = time.perf_counter()
while True:
    t0 = time.perf_counter()
    ok, frame = cap.read()                                  # 1. decode (BGR, 640x480)
    if not ok:
        break
    t1 = time.perf_counter()
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)            # 2. resize + colour order used in training
    t2 = time.perf_counter()
    common.set_input(interp, rgb)
    interp.invoke()                                         # 3. Coral inference
    t3 = time.perf_counter()
    o = (common.output_tensor(interp, 0).astype(np.float32).flatten() - z_out) * s_out
    preds.append(np.arctan2(o[:5], o[5:]))                  # 4. sin/cos -> angles
    t4 = time.perf_counter()
    for k, a, b in (("decode", t0, t1), ("resize", t1, t2), ("coral", t2, t3), ("post", t3, t4), ("total", t0, t4)):
        times[k].append((b - a) * 1000)
wall = time.perf_counter() - t_start

n = len(preds)
print(f"\n{args.video}: {n} frames  ({w}x{h} model input)")
print(f"  {'stage':8s} {'median ms':>10s} {'p95 ms':>8s}")
for k in stages:
    print(f"  {k:8s} {np.median(times[k]):10.2f} {np.percentile(times[k], 95):8.2f}")
print(f"\n  end-to-end: {n / wall:.1f} fps   (target: >= 30 fps, i.e. <= 33.3 ms per frame)")
np.savez(args.out, angles=np.array(preds, np.float32), **{f"ms_{k}": np.array(v) for k, v in times.items()})
print(f"  predictions saved to {args.out}")