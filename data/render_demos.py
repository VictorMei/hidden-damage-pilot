"""Replay published PickAndPlace demos in the simulator and render them from the fixed observer camera.

Ground truth = the simulator's own joint positions stored in observation.environment_state.
Usage:  python -u data/render_demos.py --episodes 0-6 --out data/traj/demo_cal
Outputs: <out>.mp4 (H.264) and <out>_angles.npz (angles, fps, episode, in_frame)
"""
import os, json, glob, argparse, subprocess, time
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pandas as pd
import mujoco
import gymnasium as gym
import so101_nexus.mujoco  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--offset_joint", type=int, default=None, help="faulted arm joint: 1=shoulder_lift, 2=elbow_flex, 3=wrist_flex")
p.add_argument("--offset_deg", type=float, default=0.0, help="hidden offset: the link moves by this much, the encoder reading does not")
p.add_argument("--demos", default="data/demos/pickandplace")
p.add_argument("--episodes", default="0-6", help="e.g. 0-6 or 7-9")
p.add_argument("--out", default="data/traj/demo_cal")
p.add_argument("--no_objects", action="store_true", help="don't move the cube to its recorded pose")
p.add_argument("--quat", default="wxyz", choices=["wxyz", "xyzw"], help="quaternion order in object_pose")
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
state = np.stack(df["observation.state"].values).astype(np.float64)
ep_idx = df["episode_index"].values
q_all = env_state[:, J]                     # simulator joint positions (arm + gripper)
q_true = q_all.copy()
if args.offset_joint is not None:
    q_true[:, args.offset_joint] += np.deg2rad(args.offset_deg)
    print(f"FAULT: joint {args.offset_joint} link offset {args.offset_deg:+.1f} deg (encoder reading unchanged)")
print(f"episodes {episodes}: {len(df)} frames at {fps} fps")

# ---------- cross-check the units ----------
np.set_printoptions(precision=2, suppress=True)
print("frame 0  dataset state (robot units):   ", state[0])
print("frame 0  sim joint_positions (as deg):  ", np.rad2deg(q_all[0]))
try:
    from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos
    conv = np.asarray(dataset_row_to_sim_qpos(state[0]), dtype=np.float64)
    print("frame 0  dataset_row_to_sim_qpos (deg): ", np.rad2deg(conv))
    print("  max |difference| arm joints (deg):     ", np.abs(np.rad2deg(conv[:5] - q_all[0, :5])).max().round(4))
except Exception as e:
    print("  (couldn't call dataset_row_to_sim_qpos:", e, ")")


# ---------- simulator + fixed observer camera ----------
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
az, el = np.deg2rad(cfg["azimuth"]), np.deg2rad(cfg["elevation"])
cam_fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
cam_up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
cam_right = np.cross(cam_fwd, cam_up)
cam_pos = np.array(cfg["lookat"]) - cfg["distance"] * cam_fwd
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


cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = cfg["lookat"]
cam.azimuth, cam.elevation, cam.distance = cfg["azimuth"], cfg["elevation"], cfg["distance"]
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
    enc.stdin.write(np.ascontiguousarray(renderer.render()).tobytes())
    if (i + 1) % 200 == 0:
        print(f"{i + 1}/{len(q_all)} frames, {(i + 1) / (time.time() - t0):.1f} frames/s")

enc.stdin.close(); enc.wait()
visible = np.array(visible)
np.savez(args.out + "_angles.npz", angles=q_all[:, :5].astype(np.float32), true_angles=q_true[:, :5].astype(np.float32),
         fps=fps, episode=ep_idx, in_frame=visible, joint_order=np.array(arm_names))
print(f"done: {len(q_all)} frames -> {args.out}.mp4 ; arm fully in view in {100 * visible.mean():.1f}% of frames")
renderer.close(); env.close()