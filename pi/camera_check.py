"""Camera-motion check: track a patch of the robot's fixed base to tell 'camera moved' apart from 'joint fault'.

The base never moves, so if its image position shifts, the camera moved. Template-match a patch of the base
from a reference frame (healthy video, first frame) in every frame of each video.

Usage (on the Pi, coral-venv):
  python camera_check.py --save_ref                       # writes base_ref.png with the patch outlined
  python camera_check.py demo_eval.mp4 demo_eval_j*.mp4 demo_eval_fa_*.mp4
"""
import argparse, time
import numpy as np
import cv2

p = argparse.ArgumentParser()
p.add_argument("videos", nargs="*")
p.add_argument("--ref", default="demo_eval.mp4", help="video whose first frame is the reference (healthy, camera in place)")
p.add_argument("--box", default="120,365,105,45", help="base patch x,y,w,h in pixels (640x480 frame)")
p.add_argument("--search", type=int, default=25, help="search radius (px)")
p.add_argument("--min_score", type=float, default=0.6, help="ignore frames where the patch matches worse (e.g. arm in front)")
p.add_argument("--threshold_px", type=float, default=1.5, help="'camera moved' if the 1-s median shift exceeds this")
p.add_argument("--sustain", type=float, default=2.0, help="... for this many more seconds")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--save_ref", action="store_true", help="save base_ref.png with the patch outlined, then exit")
args = p.parse_args()
x, y, w, h = (int(v) for v in args.box.split(","))
R = args.search

cap = cv2.VideoCapture(args.ref)
ok, ref = cap.read()
assert ok, f"can't read {args.ref}"
cap.release()
if args.save_ref:
    img = ref.copy()
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.imwrite("base_ref.png", img)
    print(f"saved base_ref.png (patch {args.box}); the red box should cover only the robot's fixed base")
    raise SystemExit
tmpl = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
H, W = ref.shape[:2]
x0, y0 = max(0, x - R), max(0, y - R)
x1, y1 = min(W, x + w + R), min(H, y + h + R)


def subpix(res, lx, ly):
    def off(a, c, b):
        d = a - 2 * c + b
        return 0.5 * (a - b) / d if d != 0 else 0.0
    ox = off(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0.0
    oy = off(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0.0
    return ox, oy


print(f"reference: first frame of {args.ref}; patch {args.box}; 'camera moved' if the 1-s median shift > "
      f"{args.threshold_px} px for {args.sustain:g} more s\n")
print(f"  {'video':34s} {'median px':>9s} {'max px':>7s} {'low-score':>9s} {'moved %':>8s} {'ms/frame':>8s}")
for v in args.videos:
    cap = cv2.VideoCapture(v)
    shifts, ms = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
        res = cv2.matchTemplate(g, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (lx, ly) = cv2.minMaxLoc(res)
        ox, oy = subpix(res, lx, ly)
        dx, dy = lx + ox - (x - x0), ly + oy - (y - y0)
        ms.append((time.perf_counter() - t0) * 1000)
        shifts.append(np.hypot(dx, dy) if score >= args.min_score else np.nan)
    cap.release()
    s = np.array(shifts)
    n = args.fps
    med = np.full(len(s), np.nan)
    for i in range(len(s)):
        win = s[max(0, i - n + 1):i + 1]
        if np.any(~np.isnan(win)):
            med[i] = np.nanmedian(win)
    need, run, flag = int(args.sustain * args.fps) + 1, 0, np.zeros(len(s), bool)
    for i in range(len(s)):
        run = run + 1 if med[i] > args.threshold_px else 0
        flag[i] = run >= need
    valid = s[~np.isnan(s)]
    print(f"  {v:34s} {np.median(valid) if len(valid) else float('nan'):9.2f} "
          f"{valid.max() if len(valid) else float('nan'):7.2f} {100 * np.isnan(s).mean():8.1f}% "
          f"{100 * flag.mean():7.1f}% {np.median(ms):8.2f}")
