"""Re-render WING-Lab policy rollouts (TrajRecorder .npz) from the fixed observer camera, for the joint test.

Each input has true_qpos (T,6), reported_qpos (T,6), object_pose (T,7), env_dt and episode metadata.
Output per episode: <out_dir>/<name>.mp4 (observer camera, 30 fps, H.264) and <out_dir>/<name>_angles.npz
(angles = encoder readings, true_angles = real link angles, both resampled to 30 fps, plus meta_* fields).

Usage:  python -u data/render_rollouts.py "data/joint_raw/**/traj_*.npz" --dry_run
        python -u data/render_rollouts.py "data/joint_raw/**/traj_*.npz" --out_dir data/joint
"""
import os, json, glob, argparse, subprocess, time
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import gymnasium as gym
import so101_nexus.mujoco  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("pattern", help='glob for the .npz files, in quotes, e.g. "data/joint_raw/**/traj_*.npz"')
p.add_argument("--out_dir", default="data/joint")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--match", default="", help="only files whose name contains this text, e.g. masker")
p.add_argument("--limit", type=int, default=0, help="render at most this many files (0 = all)")
p.add_argument("--quat", default="wxyz", choices=["wxyz", "xyzw"], help="quaternion order in object_pose")
p.add_argument("--dry_run", action="store_true", help="only count the episodes and estimate render time")
args = p.parse_args()

files = [f for f in sorted(glob.glob(args.pattern, recursive=True)) if args.match in os.path.basename(f)]
if args.limit:
    files = files[:args.limit]
if not files:
    raise SystemExit(f"no files match {args.pattern}")
os.makedirs(args.out_dir, exist_ok=True)
cfg = json.load(open("configs/observer_camera.json"))


def load(f):
    d = np.load(f, allow_pickle=True)
    dt = float(d["env_dt"]) if "env_dt" in d.files and float(d["env_dt"]) > 0 else 0.02
    meta = {k: d[k] for k in d.files if k not in ("true_qpos", "reported_qpos", "object_pose")}
    return d["true_qpos"], d["reported_qpos"], d["object_pose"], dt, meta


total = sum(len(load(f)[0]) * load(f)[3] for f in files)
print(f"{len(files)} episodes, {total / 60:.1f} min of motion -> {int(total * args.fps)} frames at {args.fps} fps "
      f"(roughly {total * args.fps / 4 / 3600:.1f} h at 4 frames/s)")
if args.dry_run:
    raise SystemExit


def find_mujoco(u):
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    raise RuntimeError("Couldn't find MuJoCo model/data on the environment")


env = gym.make(cfg["env_id"])
env.reset(seed=0)
model, data = find_mujoco(env.unwrapped)
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
qadr = model.jnt_qposadr[hinges[:6]]
ranges = np.rad2deg(model.jnt_range[hinges[:6]])
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
fadr = model.jnt_qposadr[free[0]] if free else None
robot_root = model.body_rootid[model.jnt_bodyid[hinges[0]]]
robot_geoms = model.body_rootid[model.geom_bodyid] == robot_root

a_, e_ = np.deg2rad(cfg["azimuth"]), np.deg2rad(cfg["elevation"])
cam_fwd = np.array([np.cos(e_) * np.cos(a_), np.cos(e_) * np.sin(a_), np.sin(e_)])
cam_up = np.array([-np.sin(e_) * np.cos(a_), -np.sin(e_) * np.sin(a_), np.cos(e_)])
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

t_start = time.time()
for n, f in enumerate(files, 1):
    name = os.path.splitext(os.path.basename(f))[0]
    out = os.path.join(args.out_dir, name)
    if os.path.exists(out + "_angles.npz"):
        print(f"[{n}/{len(files)}] {name}: already rendered, skipping")
        continue
    tq, rq, op, dt, meta = load(f)
    tq_deg = np.rad2deg(tq)
    outside = ((tq_deg < ranges[:, 0] - 1) | (tq_deg > ranges[:, 1] + 1)).any(1).mean()
    if outside > 0:
        print(f"  WARNING: {100 * outside:.1f}% of steps have a joint outside this model's limits (joint order/units?)")

    t_src = np.arange(len(tq)) * dt
    t_out = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / args.fps)
    q_true = np.stack([np.interp(t_out, t_src, tq[:, j]) for j in range(tq.shape[1])], 1)
    q_rep = np.stack([np.interp(t_out, t_src, rq[:, j]) for j in range(rq.shape[1])], 1)
    obj = op[np.clip(np.round(t_out / dt).astype(int), 0, len(op) - 1)]

    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out + ".mp4"],
                           stdin=subprocess.PIPE)
    vis = []
    for i in range(len(t_out)):
        data.qpos[qadr] = q_true[i, :6]
        if fadr is not None:
            pose = obj[i]
            quat = pose[3:7] if args.quat == "wxyz" else pose[[6, 3, 4, 5]]
            data.qpos[fadr:fadr + 7] = np.concatenate([pose[:3], quat])
        mujoco.mj_forward(model, data)
        vis.append(in_frame())
        renderer.update_scene(data, camera=cam)
        enc.stdin.write(np.ascontiguousarray(renderer.render()).tobytes())
    enc.stdin.close()
    enc.wait()
    np.savez(out + "_angles.npz", angles=q_rep[:, :5].astype(np.float32), true_angles=q_true[:, :5].astype(np.float32),
             fps=args.fps, episode=np.zeros(len(t_out), dtype=int), in_frame=np.array(vis),
             **{f"meta_{k}": v for k, v in meta.items()})
    off = np.rad2deg(q_true[:, :5] - q_rep[:, :5]).mean(0)
    print(f"[{n}/{len(files)}] {name}: {len(t_out)} frames, in view {100 * np.mean(vis):.1f}%, "
          f"true-encoder offset (deg) {np.round(off, 2).tolist()}, elapsed {(time.time() - t_start) / 60:.1f} min")

renderer.close()
env.close()
print("done")
