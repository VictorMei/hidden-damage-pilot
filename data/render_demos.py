"""Replay published PickAndPlace demos in the simulator and render them from the fixed observer camera.

Ground truth = the simulator's own joint positions stored in observation.environment_state.
Options add a hidden joint fault (RQ2 detection) or a nuisance change that should NOT raise an alarm
(RQ2 false alarms: lighting, a distractor object, a bumped camera).

Usage:  python -u data/render_demos.py --episodes 7-9 --out data/traj/demo_eval
Outputs: <out>.mp4 (H.264) and <out>_angles.npz (encoder angles, true link angles, fps, episode, in_frame)
"""
import os, json, glob, argparse, subprocess, time
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pandas as pd
import mujoco
import gymnasium as gym
import so101_nexus.mujoco  # noqa: F401


def floats(s):
    return np.array([float(x) for x in s.split(",")])


p = argparse.ArgumentParser()
p.add_argument("--demos", default="data/demos/pickandplace")
p.add_argument("--episodes", default="0-6", help="e.g. 0-6 or 7-9")
p.add_argument("--out", default="data/traj/demo_cal")
p.add_argument("--no_objects", action="store_true", help="don't move the cube to its recorded pose")
p.add_argument("--quat", default="wxyz", choices=["wxyz", "xyzw"], help="quaternion order in object_pose")
# hidden joint fault (RQ2 detection)
p.add_argument("--offset_joint", type=int, default=None, help="faulted arm joint: 1=shoulder_lift, 2=elbow_flex, 3=wrist_flex")
p.add_argument("--offset_deg", type=float, default=0.0, help="hidden offset: the link moves, the encoder reading does not")
# nuisance changes (RQ2 false alarms)
p.add_argument("--light_scale", type=float, default=1.0, help="multiply scene light brightness")
p.add_argument("--light_tint", default=None, help="r,g,b multipliers for the light colour, e.g. 1.0,0.8,0.6")
p.add_argument("--distractor", action="store_true", help="add a green box on the table near the cube (visual only)")
p.add_argument("--distractor_fwd", type=float, default=0.12, help="box distance beyond the workspace centre, away from the camera (m)")
p.add_argument("--distractor_side", type=float, default=0.0, help="box sideways offset from the workspace centre (m, + = image right)")
p.add_argument("--distractor_size", type=float, default=0.02, help="box half-size (m)")
p.add_argument("--cam_daz", type=float, default=0.0, help="bumped camera: rotate in place, azimuth change (deg)")
p.add_argument("--cam_del", type=float, default=0.0, help="bumped camera: rotate in place, elevation change (deg)")
p.add_argument("--cam_shift", default="0,0,0", help="bumped camera: move by dx,dy,dz (m)")
args = p.parse_args()
a, b = (int(x) for x in args.episodes.split("-")) if "-" in args.episodes else (int(args.episodes),) * 2
episodes = list(range(a, b + 1))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
cfg = json.load(open("configs/observer_camera.json"))

# ---------- load the demos ----------
info = json.load(open(f"{args.demos}/meta/info.json"))
fps = int(info["fps"])
names = info["features"]["observation.environment_state"]["names"]
col = {n: i for i, n in enumerate(names)}
J = [col[f"joint_positions_{i}"] for i in range(6)]
O = [col[f"object_pose_{i}"] for i in range(7)]
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{args.demos}/data/**/*.parquet", recursive=True)))
df = df[df.episode_index.isin(episodes)].sort_values(["episode_index", "frame_index"])
env_state = np.stack(df["observation.environment_state"].values).astype(np.float64)
ep_idx = df["episode_index"].values
q_all = env_state[:, J]                     # encoder readings (= true angles on a healthy arm)
q_true = q_all.copy()                       # where the links really are
if args.offset_joint is not None:
    q_true[:, args.offset_joint] += np.deg2rad(args.offset_deg)
    print(f"FAULT: joint {args.offset_joint} link offset {args.offset_deg:+.1f} deg (encoder reading unchanged)")
print(f"episodes {episodes}: {len(df)} frames at {fps} fps")


# ---------- simulator ----------
def find_mujoco(u):
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    raise RuntimeError("Couldn't find MuJoCo model/data on the environment")


env = gym.make(cfg["env_id"])
env.reset(seed=0)
model, data = find_mujoco(env.unwrapped)
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
arm_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinges[:5]]
assert arm_names == cfg["joint_order"], f"joint order mismatch: {arm_names}"
qadr = model.jnt_qposadr[hinges[:6]]
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
fadr = model.jnt_qposadr[free[0]] if free and not args.no_objects else None
robot_root = model.body_rootid[model.jnt_bodyid[hinges[0]]]
robot_geoms = model.body_rootid[model.geom_bodyid] == robot_root

if args.light_scale != 1.0 or args.light_tint:
    tint = floats(args.light_tint) if args.light_tint else np.ones(3)
    model.light_diffuse[:] = np.clip(model.light_diffuse * args.light_scale * tint, 0, 1)
    model.light_ambient[:] = np.clip(model.light_ambient * args.light_scale * tint, 0, 1)
    print(f"LIGHTING: scale {args.light_scale}, tint {tint.tolist()} ({model.nlight} lights)")


# ---------- observer camera (optionally bumped) ----------
def cam_axes(az_deg, el_deg):
    a_, e_ = np.deg2rad(az_deg), np.deg2rad(el_deg)
    fwd = np.array([np.cos(e_) * np.cos(a_), np.cos(e_) * np.sin(a_), np.sin(e_)])
    up = np.array([-np.sin(e_) * np.cos(a_), -np.sin(e_) * np.sin(a_), np.cos(e_)])
    return fwd, up, np.cross(fwd, up)


fwd0, _, _ = cam_axes(cfg["azimuth"], cfg["elevation"])
shift = floats(args.cam_shift)
cam_pos = np.array(cfg["lookat"]) - cfg["distance"] * fwd0 + shift      # camera position (moved if shifted)
az, el = cfg["azimuth"] + args.cam_daz, cfg["elevation"] + args.cam_del  # rotated in place if bumped
cam_fwd, cam_up, cam_right = cam_axes(az, el)
lookat = cam_pos + cfg["distance"] * cam_fwd
if args.cam_daz or args.cam_del or np.any(shift):
    print(f"CAMERA BUMP: rotate az {args.cam_daz:+.2f} el {args.cam_del:+.2f} deg, shift {shift.tolist()} m")
tan_half = np.tan(np.deg2rad(cfg["fovy"]) / 2)
W, H = cfg["render_width"], cfg["render_height"]


def in_frame(margin=0.03):
    pts = data.geom_xpos[robot_geoms] - cam_pos
    z = pts @ cam_fwd
    if np.any(z <= 0):
        return False
    u = 0.5 + 0.5 * (pts @ cam_right) / z / (tan_half * W / H)
    v = 0.5 - 0.5 * (pts @ cam_up) / z / tan_half
    return bool(np.all((u > margin) & (u < 1 - margin) & (v > margin) & (v < 1 - margin)))


# ---------- distractor (a visual-only box added to the rendered scene) ----------
table_z = env_state[0, O[2]] - 0.0125           # table surface: the 25 mm cube starts resting on it
g_fwd = np.array([fwd0[0], fwd0[1], 0.0]); g_fwd /= np.linalg.norm(g_fwd)   # camera direction along the ground
g_right = np.array([g_fwd[1], -g_fwd[0], 0.0])                              # image-right along the ground
dpos = np.array([cfg["lookat"][0], cfg["lookat"][1], 0.0]) + args.distractor_fwd * g_fwd + args.distractor_side * g_right
dpos[2] = table_z + args.distractor_size

if args.distractor:
    rel = dpos - cam_pos
    zc = rel @ cam_fwd
    u = 0.5 + 0.5 * (rel @ cam_right) / zc / (tan_half * W / H)
    v = 0.5 - 0.5 * (rel @ cam_up) / zc / tan_half
    print(f"DISTRACTOR: box at {np.round(dpos, 3).tolist()} m, image position u={u:.2f} v={v:.2f} (0..1 = inside the image)")


def add_distractor(scene):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                        np.full(3, args.distractor_size), dpos, np.eye(3).flatten(),
                        np.array([0.1, 0.8, 0.2, 1.0], dtype=np.float32))
    scene.ngeom += 1

cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = lookat
cam.azimuth, cam.elevation, cam.distance = az, el, cfg["distance"]
renderer = mujoco.Renderer(model, height=H, width=W)
enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "18", "-pix_fmt", "yuv420p", args.out + ".mp4"], stdin=subprocess.PIPE)

# ---------- replay ----------
visible, t0 = [], time.time()
for i in range(len(q_all)):
    data.qpos[qadr] = q_true[i]
    if fadr is not None:
        pose = env_state[i, O]
        quat = pose[3:7] if args.quat == "wxyz" else pose[[6, 3, 4, 5]]
        data.qpos[fadr:fadr + 7] = np.concatenate([pose[:3], quat])
    mujoco.mj_forward(model, data)
    visible.append(in_frame())
    renderer.update_scene(data, camera=cam)
    if args.distractor:
        add_distractor(renderer.scene)
    enc.stdin.write(np.ascontiguousarray(renderer.render()).tobytes())
    if (i + 1) % 200 == 0:
        print(f"{i + 1}/{len(q_all)} frames, {(i + 1) / (time.time() - t0):.1f} frames/s")

enc.stdin.close(); enc.wait()
visible = np.array(visible)
np.savez(args.out + "_angles.npz", angles=q_all[:, :5].astype(np.float32),
         true_angles=q_true[:, :5].astype(np.float32), fps=fps, episode=ep_idx,
         in_frame=visible, joint_order=np.array(arm_names))
print(f"done: {len(q_all)} frames -> {args.out}.mp4 ; arm fully in view in {100 * visible.mean():.1f}% of frames")
renderer.close(); env.close()