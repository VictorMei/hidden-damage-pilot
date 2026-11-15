"""RQ3 v2: learn the observer's pose-dependent bias on a healthy calibration run,
then re-measure noise vs averaging on a separate trajectory.

Usage:  python analysis/rq3_biasmap.py --cal data/traj/traj_cal --cal_preds data/traj/preds_cal.npz \
            --traj data/traj/traj01 --preds data/traj/preds_mp4.npz
"""
import argparse, json, os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

p = argparse.ArgumentParser()
p.add_argument("--cal_max_pan_deg", type=float, default=None, help="drop calibration frames with |pan| above this")
p.add_argument("--cal", default="data/traj/traj_cal")
p.add_argument("--cal_preds", default="data/traj/preds_cal.npz")
p.add_argument("--traj", default="data/traj/traj01")
p.add_argument("--preds", default="data/traj/preds_mp4.npz")
p.add_argument("--k", type=int, default=10, help="neighbours for the nearest-neighbour bias map")
p.add_argument("--windows", default="1,5,10,15,30,60")
p.add_argument("--out", default="results/rq3_biasmap_traj01")
args = p.parse_args()

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
KEY = ["shoulder_lift", "elbow_flex"]
windows = [int(w) for w in args.windows.split(",")]


def wrap_deg(a):
    return np.rad2deg(np.angle(np.exp(1j * a)))


def load(prefix, preds):
    d = np.load(prefix + "_angles.npz")
    Y, P = d["angles"].astype(np.float64), np.load(preds)["angles"].astype(np.float64)
    assert Y.shape == P.shape, f"{preds}: {P.shape} vs {Y.shape}"
    return Y, wrap_deg(P - Y), int(d["fps"])   # encoder (= true) angles, observer error in degrees


Yc, Ec, fps = load(args.cal, args.cal_preds)   # calibration run: used ONLY to learn the bias
Yt, Et, _ = load(args.traj, args.preds)        # evaluation run: never seen by the bias map
if args.cal_max_pan_deg is not None:
    keep = np.abs(np.rad2deg(Yc[:, 0])) <= args.cal_max_pan_deg
    Yc, Ec = Yc[keep], Ec[keep]
    print(f"calibration: kept {keep.sum()} frames with |pan| <= {args.cal_max_pan_deg} deg, dropped {(~keep).sum()}")
print(f"calibration: {len(Yc)} frames, evaluation: {len(Yt)} frames")


# --- three bias models, all fitted on the calibration run only ---
def fit_constant():
    b = Ec.mean(0)
    return lambda Y: np.tile(b, (len(Y), 1))


def poly_features(Y):
    cols = [np.ones(len(Y))] + [Y[:, i] for i in range(5)]
    cols += [Y[:, i] * Y[:, j] for i in range(5) for j in range(i, 5)]
    return np.stack(cols, axis=1)


def fit_quadratic():
    coef = np.linalg.lstsq(poly_features(Yc), Ec, rcond=None)[0]
    return lambda Y: poly_features(Y) @ coef


def fit_knn(k):
    ref = Yc[:, :4]                      # distance in (pan, lift, elbow, wrist_flex), radians
    def predict(Y):
        out = np.empty((len(Y), 5))
        for s in range(0, len(Y), 500):
            d = ((Y[s:s + 500, None, :4] - ref[None]) ** 2).sum(-1)
            idx = np.argpartition(d, k, axis=1)[:, :k]
            out[s:s + 500] = Ec[idx].mean(1)
        return out
    return predict


models = {"constant": fit_constant(), "quadratic": fit_quadratic(), f"nearest-{args.k}": fit_knn(args.k)}


def noise_table(resid):
    table = {}
    for j, jn in enumerate(JOINTS):
        row = []
        for w in windows:
            x = resid[:, j] if w == 1 else sliding_window_view(resid[:, j], w).mean(1)
            row.append(float(np.sqrt(np.mean(x ** 2))))
        table[jn] = row
    return table


results = {}
w1s = windows.index(fps) if fps in windows else None
for name, model in models.items():
    resid = Et - model(Yt)               # observer error left after removing the learned bias
    results[name] = noise_table(resid)

print(f"\nnoise RMS (deg) after bias removal and averaging, evaluated on {os.path.basename(args.traj)}")
print(f"  {'model':12s} {'joint':14s}" + "".join(f"{f'{w} fr':>9s}" for w in windows))
for name, table in results.items():
    for jn in JOINTS:
        print(f"  {name:12s} {jn:14s}" + "".join(f"{v:9.2f}" for v in table[jn]))
    print()

if w1s is not None:
    print(f"Target: <= 0.50 deg after ~1 s ({fps} frames) on {', '.join(KEY)}")
    for name, table in results.items():
        cells = []
        for jn in KEY:
            v = table[jn][w1s]
            cells.append(f"{jn} {v:.2f} ({'PASS' if v <= 0.5 else 'not yet'}, 2 deg = {2 / v:.1f}x noise)")
        print(f"  {name:12s} " + "   ".join(cells))

os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(dict(windows=windows, fps=fps, results=results), open(args.out + ".json", "w"), indent=2)
print(f"\nsaved {args.out}.json")