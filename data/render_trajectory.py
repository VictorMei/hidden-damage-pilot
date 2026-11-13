"""Render a smooth arm motion from the fixed observer camera as video + ground-truth angles.

Used for the Pi full-loop benchmark and the RQ3 averaging analysis.
Usage:   python -u data/render_trajectory.py --seconds 40 --out data/traj/traj01
Outputs: <out>.mp4 (H.264), <out>_mjpeg.avi (MJPEG), <out>_angles.npz (true angles per frame)
"""
import os, json, argparse, subprocess, time
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import gymnasium as gym
import so101_nexus.mujoco  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=40)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--seed", type=int, default=100)
p.add_argument("--pan_limit_deg", type=float, default=60.0)
p.add_argument("--out", default="data/traj/traj01")
args = p.parse_args()
rng = np.random.default_rng(args.seed)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
cfg = json.load(open("configs/observer_camera.json"))


def find_mujoco(u):
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    raise RuntimeError("Couldn't find MuJoCo model/data on the environment")


env = gym.make(cfg["env_id"])
env.reset(seed=args.seed)
model, data = find_mujoco(env.unwrapped)

hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
arm, moving = hinges[:5], hinges[:6]
names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm]
assert names == cfg["joint_order"], f"joint order mismatch: {names}"
ranges = model.jnt_range[moving].copy()
lim = np.deg2rad(args.pan_limit_deg)
ranges[0] = [max(ranges[0, 0], -lim), min(ranges[0, 1], lim)]
qadr = model.jnt_qposadr[moving]

robot_root = model.body_rootid[model.jnt_bodyid[arm[0]]]
robot_geoms = model.body_rootid[model.geom_bodyid] == robot_root

# fixed observer camera (same maths as the data generator)
az, el = np.deg2rad(cfg["azimuth"]), np.deg2rad(cfg["elevation"])
cam_fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
cam_up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
cam_right = np.cross(cam_fwd, cam_up)
cam_pos = np.array(cfg["lookat"]) - cfg["distance"] * cam_fwd
tan_half = np.tan(np.deg2rad(cfg["fovy"]) / 2)
W, H = cfg["render_width"], cfg["render_height"]
aspect = W / H


def pose_ok(q):
    """Set the pose; True if the arm is fully in frame and not pushed into anything."""
    data.qpos[qadr] = q
    mujoco.mj_forward(model, data)
    for i in range(data.ncon):
        c = data.contact[i]
        if (robot_geoms[c.geom1] or robot_geoms[c.geom2]) and c.dist < -0.002:
            return False
    pts = data.geom_xpos[robot_geoms] - cam_pos
    z = pts @ cam_fwd
    if np.any(z <= 0):
        return False
    u = 0.5 + 0.5 * (pts @ cam_right) / z / (tan_half * aspect)
    v = 0.5 - 0.5 * (pts @ cam_up) / z / tan_half
    m = 0.06
    return bool(np.all((u > m) & (u < 1 - m) & (v > m) & (v < 1 - m)))


def ease(t):  # smooth start and stop between waypoints
    return 0.5 - 0.5 * np.cos(np.pi * t)


def random_waypoint():
    for _ in range(1000):
        q = rng.uniform(ranges[:, 0], ranges[:, 1])
        if pose_ok(q):
            return q
    raise RuntimeError("couldn't find a valid pose")


def next_waypoint(q_from, n):
    """A new waypoint whose whole path from q_from stays valid."""
    for _ in range(200):
        q_to = random_waypoint()
        if all(pose_ok(q_from + (q_to - q_from) * ease(k / n)) for k in range(0, n + 1, 5)):
            return q_to
    raise RuntimeError("couldn't find a valid path")


cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = cfg["lookat"]
cam.azimuth, cam.elevation, cam.distance = cfg["azimuth"], cfg["elevation"], cfg["distance"]
renderer = mujoco.Renderer(model, height=H, width=W)


def ffmpeg(out_args):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-"] + out_args,
                            stdin=subprocess.PIPE)


h264 = ffmpeg(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", args.out + ".mp4"])
mjpg = ffmpeg(["-c:v", "mjpeg", "-q:v", "3", args.out + "_mjpeg.avi"])

total = int(args.seconds * args.fps)
angles, t0 = [], time.time()
q = random_waypoint()
while len(angles) < total:
    n = int(rng.uniform(1.5, 3.0) * args.fps)          # each move takes 1.5-3 s
    q_to = next_waypoint(q, n)
    for k in range(1, n + 1):
        qk = q + (q_to - q) * ease(k / n)
        pose_ok(qk)                                      # sets the pose
        renderer.update_scene(data, camera=cam)
        frame = np.ascontiguousarray(renderer.render())
        h264.stdin.write(frame.tobytes())
        mjpg.stdin.write(frame.tobytes())
        angles.append(qk[:5].astype(np.float32))
        if len(angles) % 100 == 0:
            print(f"{len(angles)}/{total} frames, {len(angles) / (time.time() - t0):.1f} frames/s")
        if len(angles) >= total:
            break
    q = q_to

for proc in (h264, mjpg):
    proc.stdin.close()
    proc.wait()
np.savez(args.out + "_angles.npz", angles=np.stack(angles), fps=args.fps, joint_order=np.array(names))
print(f"done: {len(angles)} frames -> {args.out}.mp4, {args.out}_mjpeg.avi, {args.out}_angles.npz")
renderer.close()
env.close()