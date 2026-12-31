"""Joint test: does the frozen observer catch Kavish's hidden encoder offsets?

For every rendered rollout we compare what the observer sees (Coral predictions from the video) with what
the robot's encoder reports. On a healthy arm they agree up to the observer's own pose-dependent bias; with
an EncoderOffset fault the link sits at encoder + delta, so the faulted joint's residual moves by ~delta.

Bias correction: the motions differ between runs (the policy reacts to the fault), so there is no paired
same-motion healthy replay. Instead the observer's healthy bias is looked up by pose: for each frame, the
mean residual of the k nearest healthy frames in joint space (encoder angles). Healthy episodes are
scored leave-one-episode-out, so their false-alarm numbers never use their own frames.

Alarm rule (same as rq2_alarm_rule.py): the 1-s average residual on a joint stays beyond +/-threshold for
`sustain` more seconds.

Usage:  python analysis/joint_test.py
        python analysis/joint_test.py --match masker_10deg      # the ramp, once rendered and run
"""
import argparse, csv, glob, json, os, re
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--joint_dir", default="data/joint", help="<name>_angles.npz from render_rollouts.py")
p.add_argument("--pred_dir", default="data/joint/preds", help="<name>_preds.npz from full_loop.py on the Pi")
p.add_argument("--raw_dir", default="data/joint_raw/joint_test", help="Kavish's trajectories + summaries")
p.add_argument("--healthy", default="_0deg_", help="name pattern of healthy (delta = 0) episodes for the bias map")
p.add_argument("--match", default="", help="only score episodes whose name contains this")
p.add_argument("--threshold", type=float, default=1.0)
p.add_argument("--sustain", type=float, default=2.0)
p.add_argument("--k", type=int, default=20, help="neighbours in the pose bias map")
p.add_argument("--gate", type=float, default=0.0,
               help="abstain (no alarm) on frames whose pose is farther than this (deg, mean k-NN distance) from "
                    "any healthy calibration pose; 0 = off")
p.add_argument("--calib", default="",
               help="also calibrate the bias map on these rendered episodes (name contains this), keyed by their TRUE "
                    "link angles: the image depends only on the true pose, so any rollout - faulted or not - shows "
                    "what the observer would read for a healthy arm in that pose. An episode never calibrates itself.")
p.add_argument("--extra", nargs=2, action="append", default=[], metavar=("PREDS", "ANGLES"),
               help="extra healthy video for the bias map, e.g. data/traj/preds_v3b_demo_eval.npz "
                    "data/traj/demo_eval_angles.npz (both need an 'angles' array in radians); repeatable")
p.add_argument("--out", default="results/joint_test_episodes.csv")
args = p.parse_args()
JN = ["pan", "lift", "elbow", "wflex", "roll"]


def wrapdeg(x):
    return np.rad2deg(np.angle(np.exp(1j * x)))


def load(name):
    a = np.load(f"{args.joint_dir}/{name}_angles.npz")
    pr = np.load(f"{args.pred_dir}/{name}_preds.npz")["angles"].astype(float)[:, :5]
    enc, tru = a["angles"].astype(float)[:, :5], a["true_angles"].astype(float)[:, :5]
    if np.abs(enc).max() > 2 * np.pi:                      # stored in degrees -> radians
        enc, tru = np.deg2rad(enc), np.deg2rad(tru)
    n = min(len(pr), len(enc))
    if abs(len(pr) - len(enc)) > 2:
        print(f"  note: {name}: {len(pr)} video frames vs {len(enc)} angle rows, using the first {n}")
    keep = a["in_frame"][:n].astype(bool) if "in_frame" in a.files else np.ones(n, bool)
    raw = np.load(f"{args.raw_dir}/trajectories/{name}.npz", allow_pickle=True)
    delta = np.median(np.rad2deg(tru[:n] - enc[:n]), 0)    # the injected offset, per joint
    return dict(name=name, fps=int(a["fps"]), enc=enc[:n], tru=tru[:n], resid_true=wrapdeg(pr[:n] - tru[:n]), resid=wrapdeg(pr[:n] - enc[:n]), keep=keep,
                delta=delta, success=bool(raw["success"]), grasp=bool(raw["grasp"]), seed=int(raw["seed"]))


def alarm(d, fps):
    """Causal per-frame alarm on one joint's residual (deg) for one episode."""
    W, need = fps, int(round(args.sustain * fps)) + 1
    out = np.zeros(len(d), bool)
    if len(d) < W:
        return out
    c = np.concatenate([[0.0], np.cumsum(d)])
    m = np.full(len(d), np.nan)
    m[W - 1:] = (c[W:] - c[:-W]) / W
    for flag in (m > args.threshold, m < -args.threshold):
        run = 0
        for k in range(len(d)):
            run = run + 1 if flag[k] else 0
            if run >= need:
                out[k] = True
    return out


names = sorted(os.path.basename(f)[:-len("_preds.npz")] for f in glob.glob(f"{args.pred_dir}/*_preds.npz"))
names = [n for n in names if os.path.exists(f"{args.joint_dir}/{n}_angles.npz")]
if not names:
    raise SystemExit(f"no <name>_preds.npz in {args.pred_dir} with a matching _angles.npz in {args.joint_dir}")
E = {n: load(n) for n in names}
healthy = [n for n in names if args.healthy in n]
print(f"{len(names)} episodes with predictions; {len(healthy)} healthy episodes for the bias map")

# pose bias map: features = encoder angles (deg) of the 5 arm joints, every 2nd healthy frame
calib = [n for n in names if args.calib and args.calib in n and n not in healthy]
srcs = healthy + calib
pool_x = np.concatenate([np.rad2deg(E[n]["tru"][E[n]["keep"]][::2]) for n in srcs])
pool_y = np.concatenate([E[n]["resid_true"][E[n]["keep"]][::2] for n in srcs])
pool_ep = np.concatenate([[i] * len(E[n]["tru"][E[n]["keep"]][::2]) for i, n in enumerate(srcs)])
if calib:
    print(f"  + {len(calib)} calibration episodes matching '{args.calib}' (keyed by true pose)")
for pf, af in args.extra:                                 # extra healthy videos (never left out)
    pe = np.load(pf)["angles"].astype(float)[:, :5]
    ae = np.load(af)["angles"].astype(float)[:, :5]
    m = min(len(pe), len(ae))
    pool_x = np.concatenate([pool_x, np.rad2deg(ae[:m:2])])
    pool_y = np.concatenate([pool_y, wrapdeg(pe[:m:2] - ae[:m:2])])
    pool_ep = np.concatenate([pool_ep, np.full(len(ae[:m:2]), -2)])
    print(f"  + {m} healthy frames from {pf}")
print(f"bias map: {len(pool_x)} healthy frames; gate: {'off' if not args.gate else f'abstain beyond {args.gate:g} deg'}")


def bias(e):
    x = np.rad2deg(e["enc"])
    mask = pool_ep != (srcs.index(e["name"]) if e["name"] in srcs else -1)          # leave own episode out
    px, py = pool_x[mask], pool_y[mask]
    out, dist = np.zeros((len(x), 5)), np.zeros(len(x))
    for s in range(0, len(x), 256):
        d2 = ((x[s:s + 256, None, :] - px[None]) ** 2).sum(-1)
        nn = np.argpartition(d2, args.k, axis=1)[:, :args.k]
        out[s:s + 256] = py[nn].mean(1)
        dist[s:s + 256] = np.sqrt(np.take_along_axis(d2, nn, 1)).mean(1)
    return out, dist


rows = []
for n in names:
    if args.match and args.match not in n:
        continue
    e = E[n]
    b, dist = bias(e)
    corr = e["resid"] - b
    k, fps = e["keep"] & ((dist <= args.gate) if args.gate else True), e["fps"]
    fj = int(np.argmax(np.abs(e["delta"]))) if np.abs(e["delta"]).max() > 0.05 else None
    tag = re.match(r"traj_(.+)_seed\d+$", n).group(1)
    r = dict(name=n, tag=tag, policy="masker" if tag.startswith("masker") else "baseline", seed=e["seed"],
             fault_joint=JN[fj] if fj is not None else "none", delta=round(float(e["delta"][fj]), 3) if fj is not None else 0.0,
             success=int(e["success"]), grasp=int(e["grasp"]), seconds=round(len(corr) / fps, 1),
             pose_dist_deg=round(float(np.median(dist)), 2), abstain_pct=round(100 * (1 - k.mean()), 1))
    for j in (1, 2):                                                  # lift, elbow: the joints Kavish faults
        a_raw, a_cor = alarm(np.where(k, e["resid"][:, j], 0), fps), alarm(np.where(k, corr[:, j], 0), fps)
        r[f"{JN[j]}_shift_raw"] = round(float(e["resid"][k, j].mean()), 3) if k.any() else 0.0
        r[f"{JN[j]}_shift"] = round(float(corr[k, j].mean()), 3) if k.any() else 0.0
        r[f"{JN[j]}_alarm_raw_pct"] = round(100 * a_raw.mean(), 1)
        r[f"{JN[j]}_alarm_pct"] = round(100 * a_cor.mean(), 1)
        hit = np.where(a_cor)[0]
        r[f"{JN[j]}_first_alarm_s"] = round((hit[0] + 1) / fps, 2) if len(hit) else ""
    rows.append(r)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

T, S = args.threshold, args.sustain
print(f"\nalarm rule: 1-s average beyond +/-{T} deg for {S:g} more s; residual = observer - encoder, pose-bias corrected")
print("\n=== DETECTION on faulted episodes (fault present from the start) ===")
print(f"  {'policy':8s} {'joint':6s} {'delta':>5s} | {'n':>2s} | shift (raw->corr) gain | detected | delay med (s) | in successful eps")
groups = {}
for r in rows:
    if r["fault_joint"] != "none" and re.search(r"_(shoulder_lift|elbow_flex)_[\d.]+deg$", r["tag"]):
        groups.setdefault((r["policy"], r["fault_joint"], r["tag"].rsplit("_", 1)[1]), []).append(r)
for (pol, j, dtag), g in sorted(groups.items()):
    d = np.mean([r["delta"] for r in g])
    sr, sc = np.mean([r[f"{j}_shift_raw"] for r in g]), np.mean([r[f"{j}_shift"] for r in g])
    det = [r for r in g if r[f"{j}_first_alarm_s"] != ""]
    dl = np.median([r[f"{j}_first_alarm_s"] for r in det]) if det else float("nan")
    suc = [r for r in g if r["success"]]
    sd = sum(r[f"{j}_first_alarm_s"] != "" for r in suc)
    print(f"  {pol:8s} {j:6s} {d:+5.1f} | {len(g):2d} | {sr:+5.2f} -> {sc:+5.2f}  {sc / d:4.2f} | {len(det):2d} / {len(g):<2d} "
          f"| {dl:13.1f} | {sd} / {len(suc)}")

print("\n=== FALSE ALARMS on healthy episodes (leave-one-episode-out bias map): % of time an alarm is on ===")
print(f"  {'policy':8s} {'n':>2s} | {'lift':>5s} {'elbow':>5s} | raw (no bias map): lift elbow | episodes with any alarm")
for pol in ("masker", "baseline"):
    g = [r for r in rows if r["fault_joint"] == "none" and r["policy"] == pol and args.healthy in r["name"] + "_"]
    if g:
        anyal = sum((r["lift_alarm_pct"] > 0) or (r["elbow_alarm_pct"] > 0) for r in g)
        print(f"  {pol:8s} {len(g):2d} | {np.mean([r['lift_alarm_pct'] for r in g]):5.1f} {np.mean([r['elbow_alarm_pct'] for r in g]):5.1f} "
              f"| {np.mean([r['lift_alarm_raw_pct'] for r in g]):17.1f} {np.mean([r['elbow_alarm_raw_pct'] for r in g]):5.1f} | {anyal} / {len(g)}")

print("  time abstaining (pose outside calibration): healthy "
      f"{np.mean([r['abstain_pct'] for r in rows if r['fault_joint'] == 'none']):.1f}%, faulted "
      f"{np.mean([r['abstain_pct'] for r in rows if r['fault_joint'] != 'none'] or [0]):.1f}%")
print("\n=== WRONG-JOINT alarms on faulted episodes (the joint that is NOT faulted): % of time ===")
for (pol, j, dtag), g in sorted(groups.items()):
    o = "elbow" if j == "lift" else "lift"
    print(f"  {pol:8s} {j:6s} {dtag:>6s}: {o} alarm on {np.mean([r[f'{o}_alarm_pct'] for r in g]):5.1f}% of the time")

# ramp: delta grows across episodes (one fixed delta per episode)
for tag in sorted({r["tag"] for r in rows}):
    g = sorted([r for r in rows if r["tag"] == tag], key=lambda r: r["seed"])
    ds = [r["delta"] for r in g]
    if len(g) < 5 or np.ptp(ds) < 0.5:
        continue
    j = max({r["fault_joint"] for r in g} - {"none"}, key=lambda x: sum(r["fault_joint"] == x for r in g))
    sh = np.array([r[f"{j}_shift"] for r in g])
    first = next((i for i, r in enumerate(g) if r[f"{j}_first_alarm_s"] != ""), None)
    print(f"\n=== RAMP {tag} ({len(g)} episodes, {j} offset {min(ds):.1f} -> {max(ds):.1f} deg) ===")
    print(f"  observer shift vs true delta: corr {np.corrcoef(ds, sh)[0, 1]:.3f}, slope {np.polyfit(ds, sh, 1)[0]:.2f}")
    if first is not None:
        print(f"  first observer alarm: episode {first + 1} (delta {ds[first]:.2f} deg)")
    alarmed = [r[f"{j}_first_alarm_s"] != "" for r in g]
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 9)):
        sel = [a for a, d in zip(alarmed, ds) if lo <= d < hi]
        if sel:
            print(f"  delta {lo}-{hi} deg: alarm in {sum(sel)} / {len(sel)} episodes")
    sj = f"{args.raw_dir}/ramp_{tag}_summary.json"
    if os.path.exists(sj):
        s = json.load(open(sj))
        print(f"  Kavish's detectors: torque alarm ep {s.get('torque_alarm_episode')}, kinematic alarm ep "
              f"{s.get('kin_alarm_episode')}, first task failure ep {s.get('first_fail_episode')}")
print(f"\nper-episode table saved to {args.out}")
