"""RQ2 step 1: does the observer see a hidden offset?
Paired comparison: the same episodes replayed healthy vs with a known link offset delta.

Usage:  python analysis/rq2_sensitivity.py
"""
import argparse, glob, re
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

p = argparse.ArgumentParser()
p.add_argument("--healthy", default="data/traj/preds_v3_demo_eval.npz")
p.add_argument("--faulted", default="data/traj/preds_v3_demo_eval_j*.npz")
p.add_argument("--window", type=int, default=30, help="averaging window in frames (30 = 1 s)")
args = p.parse_args()
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def wrap(a):
    return np.rad2deg(np.angle(np.exp(1j * a)))


Ph = np.load(args.healthy)["angles"].astype(float)
print(f"paired healthy vs faulted replays, {len(Ph)} frames, {args.window}-frame windows\n")
print(f"  {'faulted joint':14s} {'delta':>6s} | {'seen shift':>10s} {'gain':>5s} {'frame std':>9s} "
      f"{'window std':>10s} {'windows > delta/2':>17s} {'crosstalk':>9s}")
for f in sorted(glob.glob(args.faulted)):
    m = re.search(r"_j(\d)_([-\d.]+)\.npz$", f)
    j, delta = int(m.group(1)), float(m.group(2))
    d = wrap(np.load(f)["angles"].astype(float) - Ph)       # how much the observer's reading moved, per frame
    w = sliding_window_view(d[:, j], args.window).mean(1)   # 1-second averages
    other = [k for k in range(5) if k != j]
    print(f"  {J[j]:14s} {delta:+6.1f} | {d[:, j].mean():+10.2f} {d[:, j].mean() / delta:5.2f} {d[:, j].std():9.2f} "
          f"{w.std():10.2f} {100 * (np.abs(w) > abs(delta) / 2).mean():16.1f}% "
          f"{np.abs(d[:, other].mean(0)).max():9.2f}")
print("\nseen shift ~ delta and gain ~ 1.0 = the observer sees the true link angle;"
      "\nwindows > delta/2 = how often a 1-s average would cross a delta/2 alarm threshold;"
      "\ncrosstalk = largest mean shift on the OTHER joints (should be ~0)")