"""RQ2 false alarms: does a change that is NOT a joint fault move the observer's reading?
Each variant is a healthy replay of episodes 7-9 with one nuisance change, compared frame by frame
with the normal healthy replay. A false alarm = a 1-s average shift larger than the alarm threshold
(1 deg = half of the 2-deg fault the observer should catch).

Usage:  python analysis/rq2_false_alarms.py
"""
import argparse, glob, re
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

p = argparse.ArgumentParser()
p.add_argument("--healthy", default="data/traj/preds_v3b_demo_eval.npz")
p.add_argument("--variants", default="data/traj/preds_v3b_demo_eval_fa_*.npz")
p.add_argument("--window", type=int, default=30, help="averaging window in frames (30 = 1 s)")
p.add_argument("--threshold", type=float, default=1.0, help="alarm threshold (deg)")
args = p.parse_args()
J = ["pan", "lift", "elbow", "wflex"]          # wrist_roll left out (not used for detection)


def wrap(a):
    return np.rad2deg(np.angle(np.exp(1j * a)))


Ph = np.load(args.healthy)["angles"].astype(float)
print(f"false-alarm test: {args.window}-frame averages, alarm if |shift| > {args.threshold} deg\n")
print(f"  {'variant':16s} |" + "|".join(f"{j:>7s} shift  FA% " for j in J) + "| any-joint FA%")
for f in sorted(glob.glob(args.variants)):
    name = re.search(r"_fa_(.+)\.npz$", f).group(1)
    d = wrap(np.load(f)["angles"].astype(float) - Ph)[:, :4]
    w = np.stack([sliding_window_view(d[:, k], args.window).mean(1) for k in range(4)], 1)
    fa = np.abs(w) > args.threshold
    print(f"  {name:16s} |" + "|".join(f"   {d[:, k].mean():+6.2f} {100 * fa[:, k].mean():5.1f} " for k in range(4))
          + f"|   {100 * fa.any(1).mean():5.1f}")
print("\nshift = mean change in the observer's reading (deg); FA% = share of 1-s windows that would raise an alarm")
