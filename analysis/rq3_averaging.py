"""RQ3: observer precision vs averaging window, on a smooth trajectory run through the Pi + Coral.

Usage:  python analysis/rq3_averaging.py --traj data/traj/traj01 --preds data/traj/preds_mp4.npz data/traj/preds_mjpeg.npz
"""
import argparse, json, os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

p = argparse.ArgumentParser()
p.add_argument("--traj", default="data/traj/traj01", help="prefix of the rendered trajectory (has _angles.npz)")
p.add_argument("--preds", nargs="+", default=["data/traj/preds_mp4.npz"])
p.add_argument("--windows", default="1,5,10,15,30,60", help="averaging windows in frames")
p.add_argument("--out", default="results/rq3_traj01")
args = p.parse_args()

truth = np.load(args.traj + "_angles.npz")
Y, fps = truth["angles"], int(truth["fps"])
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
KEY = ["shoulder_lift", "elbow_flex"]          # the joints named in the go/no-go criterion
windows = [int(w) for w in args.windows.split(",")]


def wrap_deg(a):
    return np.rad2deg(np.angle(np.exp(1j * a)))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


all_results = {}
for path in args.preds:
    P = np.load(path)["angles"]
    assert P.shape == Y.shape, f"{path}: {P.shape} vs truth {Y.shape}"
    err = wrap_deg(P - Y)          # observer - truth (= observer - encoder on a healthy arm), degrees
    bias = err.mean(0)
    resid = err - bias             # remove the constant per-joint offset

    name = os.path.basename(path)
    print(f"\n=== {name}: {len(err)} frames at {fps} fps ===")
    print(f"  {'joint':14s} {'MAE':>5s} {'bias':>6s} |  noise RMS (deg) after averaging over N frames: mean / median")
    print("  " + " " * 27 + "|" + "".join(f"{f'{w} fr ({w / fps:.2f}s)':>17s}" for w in windows))
    res = {}
    for j, jn in enumerate(JOINTS):
        row = {}
        for w in windows:
            if w == 1:
                m = md = resid[:, j]
            else:
                win = sliding_window_view(resid[:, j], w)
                m, md = win.mean(1), np.median(win, axis=1)
            row[w] = (rms(m), rms(md))
        res[jn] = dict(mae=float(np.abs(err[:, j]).mean()), bias=float(bias[j]),
                       noise={str(w): v for w, v in row.items()})
        print(f"  {jn:14s} {res[jn]['mae']:5.2f} {bias[j]:+6.2f} |"
              + "".join(f"{f'{a:.2f} / {b:.2f}':>17s}" for a, b in row.values()))

    w1s = fps  # 1 second
    if w1s in windows:
        print(f"\n  Target: <= 0.50 deg noise after ~1 s ({w1s} frames) on {', '.join(KEY)}")
        for jn in KEY:
            a, b = res[jn]["noise"][str(w1s)]
            best = min(a, b)
            print(f"    {jn:14s} mean {a:.2f}, median {b:.2f}  ->  {'PASS' if best <= 0.5 else 'not yet'}"
                  f"   (a 2 deg offset would be {2 / best:.1f}x the noise)")
    all_results[name] = res

os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(all_results, open(args.out + ".json", "w"), indent=2)
print(f"\nsaved {args.out}.json")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = list(all_results.values())[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    secs = [w / fps for w in windows]
    for jn in JOINTS:
        ax.plot(secs, [first[jn]["noise"][str(w)][0] for w in windows], marker="o", label=f"{jn} (mean)")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="0.5 deg target")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("averaging window (s)"); ax.set_ylabel("noise RMS after bias removal (deg)")
    ax.set_title(f"Observer noise vs averaging ({list(all_results)[0]})")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"saved {args.out}.png")
except ImportError:
    print("(matplotlib not installed: skipping the plot; `pip install matplotlib` to get it)")