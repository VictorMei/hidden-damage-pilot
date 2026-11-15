"""Diagnose where the observer's errors on task motion come from.

Usage:  python analysis/diagnose_errors.py
Outputs: printed tables + results/diag_demo_v2/*.png (error-vs-time plots, worst frames)
"""
import argparse, glob, os, subprocess
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--traj", nargs="+", default=["data/traj/demo_cal", "data/traj/demo_eval"])
p.add_argument("--preds", nargs="+", default=["data/traj/preds_demo_cal.npz", "data/traj/preds_demo_eval.npz"])
p.add_argument("--train", default="data/frames_v2")
p.add_argument("--out", default="results/diag_demo_v2")
p.add_argument("--n_worst", type=int, default=8)
args = p.parse_args()
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
os.makedirs(args.out, exist_ok=True)


def wrap(a):
    return np.rad2deg(np.angle(np.exp(1j * a)))


# range of joint angles the model was trained on
Ytr = np.concatenate([np.load(f)["angles"] for f in sorted(glob.glob(f"{args.train}/train*/shard_*.npz"))])
lo, hi = np.rad2deg(Ytr.min(0)), np.rad2deg(Ytr.max(0))
print("training range (deg):")
for j, n in enumerate(J):
    print(f"  {n:14s} {lo[j]:7.1f} .. {hi[j]:7.1f}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for prefix, pp in zip(args.traj, args.preds):
    d = np.load(prefix + "_angles.npz")
    Y, ep = d["angles"].astype(float), d["episode"]
    E = wrap(np.load(pp)["angles"].astype(float) - Y)
    Ydeg, name = np.rad2deg(Y), os.path.basename(prefix)

    print(f"\n=== {name}: {len(E)} frames ===")
    print(f"  {'joint':14s} {'MAE':>6s} {'median':>7s} {'RMS':>6s} {'p95':>6s} {'max':>7s}")
    for j, n in enumerate(J):
        a = np.abs(E[:, j])
        print(f"  {n:14s} {a.mean():6.2f} {np.median(a):7.2f} {np.sqrt((E[:, j] ** 2).mean()):6.2f} "
              f"{np.percentile(a, 95):6.2f} {a.max():7.2f}")

    outside = ((Ydeg < lo - 1) | (Ydeg > hi + 1))
    print(f"  frames with a joint outside the training range: {outside.any(1).sum()} "
          f"({100 * outside.any(1).mean():.1f}%)  per joint: {outside.sum(0).tolist()}")

    print("  per-episode MAE (deg):  ep    pan   lift  elbow  wflex  wroll")
    for e in np.unique(ep):
        m = ep == e
        print(f"                         {e:2d}  " + "  ".join(f"{v:5.2f}" for v in np.abs(E[m]).mean(0)))

    score = np.abs(E[:, 1]) + np.abs(E[:, 2])
    print("  worst frames (shoulder_lift + elbow_flex error):")
    for i in np.argsort(score)[::-1][:args.n_worst]:
        print(f"    frame {i:5d} ep {ep[i]}  err lift {E[i, 1]:+6.1f} elbow {E[i, 2]:+6.1f} "
              f"wflex {E[i, 3]:+6.1f}   true (deg) {np.round(Ydeg[i], 1).tolist()}")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", prefix + ".mp4",
                        "-vf", f"select=eq(n\\,{i})", "-vframes", "1",
                        f"{args.out}/{name}_frame{i:05d}.png"])

    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, j in zip(axs, [1, 2, 3]):
        ax.plot(E[:, j], lw=0.7)
        ax.axhline(0, color="gray", lw=0.5)
        for b in np.where(np.diff(ep) != 0)[0]:
            ax.axvline(b + 0.5, color="k", lw=0.5, ls=":")
        ax.set_ylabel(f"{J[j]}\nerror (deg)")
    axs[-1].set_xlabel("frame (dotted lines = episode boundaries)")
    fig.suptitle(f"Observer error over time: {name}")
    fig.tight_layout()
    fig.savefig(f"{args.out}/{name}_error_vs_time.png", dpi=120)
    plt.close(fig)

print(f"\nsaved plots and worst-frame images to {args.out}/")