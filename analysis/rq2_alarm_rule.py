"""RQ2 alarm rule + detection delay.
Rule: alarm on a joint when its 1-s average shift (observer reading vs the healthy-arm reference for the
same motion) stays beyond +/-threshold for `sustain` more seconds. A real fault is persistent; nuisance
jitter is not. Reports, for each sustain time: detection and delay on the faulted replays, and the share
of time an alarm is on for healthy replays with a nuisance change (false alarms).

Usage:  python analysis/rq2_alarm_rule.py
"""
import argparse, glob, re
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--healthy", default="data/traj/preds_v3b_demo_eval.npz")
p.add_argument("--faulted", default="data/traj/preds_v3b_demo_eval_j*.npz")
p.add_argument("--nuisance", default="data/traj/preds_v3b_demo_eval_fa_*.npz")
p.add_argument("--angles", default="data/traj/demo_eval_angles.npz", help="for episode boundaries and fps")
p.add_argument("--threshold", type=float, default=1.0, help="alarm threshold (deg)")
p.add_argument("--window", type=int, default=30, help="averaging window (frames)")
p.add_argument("--sustain", default="0,1,2,3", help="extra seconds the average must stay beyond the threshold")
args = p.parse_args()
JOINTS = {1: "lift", 2: "elbow"}

meta = np.load(args.angles)
ep, fps = meta["episode"], int(meta["fps"])
Ph = np.load(args.healthy)["angles"].astype(float)
W, T = args.window, args.threshold


def shift(path):
    return np.rad2deg(np.angle(np.exp(1j * (np.load(path)["angles"].astype(float) - Ph))))


def alarm(d, sustain_s):
    """Per-frame alarm for one joint, computed causally within each episode."""
    need = int(round(sustain_s * fps)) + 1
    out = np.zeros(len(d), bool)
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        c = np.concatenate([[0.0], np.cumsum(d[idx])])
        m = np.full(len(idx), np.nan)
        m[W - 1:] = (c[W:] - c[:-W]) / W          # 1-s average ending at each frame
        for flag in (m > T, m < -T):
            run = 0
            for k in range(len(idx)):
                run = run + 1 if flag[k] else 0
                if run >= need:
                    out[idx[k]] = True
    return out


faulted = sorted(glob.glob(args.faulted))
nuisance = sorted(glob.glob(args.nuisance))
for s in [float(x) for x in args.sustain.split(",")]:
    print(f"\n=== alarm if the 1-s average stays beyond +/-{T} deg for {s:g} more s ===")
    print("  DETECTION (fault present from the start of each episode)")
    print(f"    {'joint':6s} {'delta':>6s} | detected | delay per episode (s)")
    for f in faulted:
        m_ = re.search(r"_j(\d)_([-\d.]+)\.npz$", f)
        j, delta = int(m_.group(1)), float(m_.group(2))
        a = alarm(shift(f)[:, j], s)
        delays = []
        for e in np.unique(ep):
            hit = np.where(a[ep == e])[0]
            delays.append(f"{(hit[0] + 1) / fps:4.1f}" if len(hit) else "miss")
        n = sum(x != "miss" for x in delays)
        print(f"    {JOINTS.get(j, j):6s} {delta:+6.1f} |  {n} / {len(delays)}   | " + "  ".join(delays))
    print("  FALSE ALARMS (healthy arm, nuisance change): % of time an alarm is on")
    print(f"    {'variant':16s} | {'lift':>6s} {'elbow':>6s} {'either':>7s}")
    for f in nuisance:
        name = re.search(r"_fa_(.+)\.npz$", f).group(1)
        d = shift(f)
        al = {j: alarm(d[:, j], s) for j in JOINTS}
        either = al[1] | al[2]
        print(f"    {name:16s} | {100 * al[1].mean():6.1f} {100 * al[2].mean():6.1f} {100 * either.mean():7.1f}")
