"""Choose an observer camera that keeps the arm in view throughout the real PickAndPlace demos.

Usage:  python analysis/choose_camera.py
Prints the best camera settings and saves results/camera_candidates.png
"""
import os, json, glob
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pandas as pd
import mujoco
import gymnasium as gym
from PIL import Image
import so101_nexus.mujoco  # noqa: F401

DEMOS = "data/demos/pickandplace"
cfg = json.load(open("configs/observer_camera.json"))
W, H, FOVY = cfg["render_width"], cfg["render_height"], cfg["fovy"]
MARGIN = 0.03

# ---------- load all demo frames ----------
info = json.load(open(f"{DEMOS}/meta/info.json"))
names = info["features"]["observation.environment_state"]["names"]
col = {n: i for i, n in enumerate(names)}
J = [col[f"joint_positions_{i}"] for i in range(6)]
O = [col[f"object_pose_{i}"] for i in range(7)]
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{DEMOS}/data/**/*.parquet", recursive=True)))
df = df.sort_values(["episode_index", "frame_index"])
env_state = np.stack(df["observation.environment_state"].values).astype(np.float64)
q_all = env_state[:, J]
print(f"{len(q_all)} demo frames from {df.episode_index.nunique()} episodes")


def find_mujoco(u):
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    raise RuntimeError("Couldn't find MuJoCo model/data")


env = gym.make(cfg["env_id"])
env.reset(seed=0)
model, data = find_mujoco(env.unwrapped)
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
qadr = model.jnt_qposadr[hinges[:6]]
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
fadr = model.jnt_qposadr[free[0]] if free else None
robot_root = model.body_rootid[model.jnt_bodyid[hinges[0]]]
robot_geoms = model.body_rootid[model.geom_bodyid] == robot_root


def set_frame(i):
    data.qpos[qadr] = q_all[i]
    if fadr is not None:
        pose = env_state[i, O]
        data.qpos[fadr:fadr + 7] = pose[:7]
    mujoco.mj_forward(model, data)


# positions of every robot part in every demo frame
P = np.empty((len(q_all), int(robot_geoms.sum()), 3))
for i in range(len(q_all)):
    set_frame(i)
    P[i] = data.geom_xpos[robot_geoms]
flat = P.reshape(-1, 3)
center = (flat.min(0) + flat.max(0)) / 2
print("arm workspace centre (m):", center.round(3), "  extent (m):", (flat.max(0) - flat.min(0)).round(3))


def camera_vectors(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    return fwd, up, np.cross(fwd, up)


def project(az, el, dist, lookat):
    fwd, up, right = camera_vectors(az, el)
    rel = P - (np.asarray(lookat) - dist * fwd)
    z = rel @ fwd
    t = np.tan(np.deg2rad(FOVY) / 2)
    u = 0.5 + 0.5 * (rel @ right) / z / (t * W / H)
    v = 0.5 - 0.5 * (rel @ up) / z / t
    return u, v, z


def evaluate(az, el, dist, lookat):
    u, v, z = project(az, el, dist, lookat)
    inside = (z > 0) & (u > MARGIN) & (u < 1 - MARGIN) & (v > MARGIN) & (v < 1 - MARGIN)
    frac = inside.all(axis=1).mean()
    span = np.median(np.hypot(u.max(1) - u.min(1), v.max(1) - v.min(1)))
    edge = np.minimum.reduce([u.min(1), 1 - u.max(1), v.min(1), 1 - v.max(1)])  # closest approach to an edge
    return frac, span, edge


f0, s0, _ = evaluate(cfg["azimuth"], cfg["elevation"], cfg["distance"], cfg["lookat"])
print(f"\nCURRENT camera (az {cfg['azimuth']}, el {cfg['elevation']}, dist {cfg['distance']}): "
      f"arm in view {100 * f0:.1f}% of demo frames, median arm span {s0:.2f}")

results = []
for az in [60, 75, 90, 105, 120]:
    for el in [-10, -20, -30, -40]:
        for dist in np.round(np.arange(0.50, 1.21, 0.05), 2):
            frac, span, _ = evaluate(az, el, dist, center)
            results.append((frac, span, az, el, dist))

good = sorted([r for r in results if r[0] >= 0.995], key=lambda r: -r[1])
show = good[:10] if good else sorted(results, key=lambda r: (-r[0], -r[1]))[:10]
print("\nBEST candidates" + (" (arm in view >= 99.5%, largest arm first):" if good else
                             " (none reach 99.5% in view; best coverage first):"))
print(f"  {'az':>4s} {'el':>4s} {'dist':>5s}   {'in view':>8s}   {'arm span':>8s}")
for frac, span, az, el, dist in show:
    print(f"  {az:4d} {el:4d} {dist:5.2f}   {100 * frac:7.1f}%   {span:8.2f}")

# ---------- preview the top 3 at their closest-to-edge moments ----------
renderer = mujoco.Renderer(model, height=H, width=W)
rows = []
for frac, span, az, el, dist in show[:3]:
    _, _, edge = evaluate(az, el, dist, center)
    picks = np.argsort(edge)[:4]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    imgs = []
    for i in picks:
        set_frame(i)
        renderer.update_scene(data, camera=cam)
        imgs.append(np.asarray(Image.fromarray(renderer.render()).resize((W // 2, H // 2))))
    rows.append(np.concatenate(imgs, axis=1))
os.makedirs("results", exist_ok=True)
Image.fromarray(np.concatenate(rows, axis=0)).save("results/camera_candidates.png")
print("\nsaved results/camera_candidates.png  (one row per candidate, top to bottom; "
      "each row = the 4 frames where the arm comes closest to the edge)")
print("workspace centre to use as lookat:", center.round(3).tolist())
renderer.close(); env.close()