"""Generate observer training data: random arm poses rendered from the fixed observer camera.

Each sample = one image (uint8, model input size) + the 5 true arm joint angles (radians).
Usage:  python data/generate_frames.py --split train --n 2000
"""
import os, json, argparse, time
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import gymnasium as gym
from PIL import Image
import so101_nexus.mujoco  # noqa: F401  (registers the environments)

p = argparse.ArgumentParser()

p.add_argument("--demo_frac", type=float, default=0.5, help="fraction of poses sampled around real demo frames")
p.add_argument("--demo_episodes", default="0-6", help="demo episodes to sample from (7-9 kept unseen for evaluation)")
p.add_argument("--demo_noise_deg", type=float, default=8.0, help="random variation added to each demo pose")
p.add_argument("--split", default="train", help="train / val / test (each gets its own seed)")
p.add_argument("--n", type=int, default=2000, help="number of images to generate")
p.add_argument("--shard", type=int, default=500, help="images per saved file")
p.add_argument("--seed", type=int, default=None)
p.add_argument("--out", default="data/frames")
p.add_argument("--size", default="256x192", help="saved image size WxH (= model input)")
p.add_argument("--pan_limit_deg", type=float, default=60.0,
               help="limit shoulder_pan to +/- this many degrees (the task stays in front of the robot)")
p.add_argument("--reset_every", type=int, default=50, help="re-randomize cube/target position this often")
args = p.parse_args()

SPLIT_SEEDS = {"train": 0, "val": 1_000_000, "test": 2_000_000}
seed = args.seed if args.seed is not None else SPLIT_SEEDS.get(args.split, 3_000_000)
rng = np.random.default_rng(seed)
OUT_W, OUT_H = map(int, args.size.lower().split("x"))
cfg = json.load(open("configs/observer_camera.json"))


def find_mujoco(u):
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    raise RuntimeError("Couldn't find MuJoCo model/data on the environment")


env = gym.make(cfg["env_id"])
env.reset(seed=seed)
model, data = find_mujoco(env.unwrapped)

# --- joints -------------------------------------------------------------------
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
arm = hinges[:5]                 # labelled joints
moving = hinges[:6]              # arm + gripper (gripper is randomized but not labelled)
names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm]
assert names == cfg["joint_order"], f"joint order mismatch: {names} vs {cfg['joint_order']}"
ranges = model.jnt_range[moving].copy()
pan_lim = np.deg2rad(args.pan_limit_deg)
ranges[0] = [max(ranges[0, 0], -pan_lim), min(ranges[0, 1], pan_lim)]
qadr = model.jnt_qposadr[moving]

# --- which geoms belong to what -------------------------------------------------
robot_root = model.body_rootid[model.jnt_bodyid[arm[0]]]
geom_root = model.body_rootid[model.geom_bodyid]
robot_geoms = geom_root == robot_root
world_geoms = geom_root == 0                      # floor / table / static scenery
other_geoms = ~robot_geoms & ~world_geoms         # cube and other loose objects

base_light_diffuse = model.light_diffuse.copy()
base_light_ambient = model.light_ambient.copy()
base_geom_rgba = model.geom_rgba.copy()
base_mat_rgba = model.mat_rgba.copy()


def randomize_scene():
    """Vary lighting, floor tint and cube colour (the robot itself keeps its real colours)."""
    model.light_diffuse[:] = np.clip(base_light_diffuse * rng.uniform(0.5, 1.4), 0, 1)
    model.light_ambient[:] = np.clip(base_light_ambient * rng.uniform(0.5, 1.5), 0, 1)
    for g in np.where(world_geoms)[0]:
        tint = rng.uniform(0.6, 1.2, 3)
        m = model.geom_matid[g]
        if m >= 0:
            model.mat_rgba[m, :3] = np.clip(base_mat_rgba[m, :3] * tint, 0, 1)
        else:
            model.geom_rgba[g, :3] = np.clip(base_geom_rgba[g, :3] * tint, 0, 1)
    for g in np.where(other_geoms)[0]:
        model.geom_rgba[g, :3] = rng.uniform(0, 1, 3)


def robot_penetrates():
    """True if any robot part is pushed into the table, the cube, or itself."""
    for i in range(data.ncon):
        c = data.contact[i]
        if (robot_geoms[c.geom1] or robot_geoms[c.geom2]) and c.dist < -0.002:
            return True
    return False


demo_q = None
if args.demo_frac > 0:
    import glob, pandas as pd
    info_d = json.load(open("data/demos/pickandplace/meta/info.json"))
    cols = info_d["features"]["observation.environment_state"]["names"]
    Jd = [cols.index(f"joint_positions_{i}") for i in range(6)]
    a_, b_ = (int(x) for x in args.demo_episodes.split("-"))
    dfd = pd.concat(pd.read_parquet(f) for f in glob.glob("data/demos/pickandplace/data/**/*.parquet", recursive=True))
    dfd = dfd[dfd.episode_index.between(a_, b_)]
    demo_q = np.stack(dfd["observation.environment_state"].values)[:, Jd]
    print(f"task-like poses: sampling around {len(demo_q)} demo frames (episodes {args.demo_episodes})")


def sample_pose(max_tries=300):
    for _ in range(max_tries):
        if demo_q is not None and rng.random() < args.demo_frac:
            q = demo_q[rng.integers(len(demo_q))] + np.deg2rad(rng.normal(0, args.demo_noise_deg, 6))
            q = np.clip(q, ranges[:, 0], ranges[:, 1])
        else:
            q = rng.uniform(ranges[:, 0], ranges[:, 1])
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)      # update positions and contacts, no physics
        if not robot_penetrates() and in_frame():
            return data.qpos[qadr[:5]].copy()
    return None


# --- fixed observer camera ----------------------------------------------------------
assert abs(model.vis.global_.fovy - cfg["fovy"]) < 1e-6, "field of view differs from config"
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = cfg["lookat"]
cam.azimuth, cam.elevation, cam.distance = cfg["azimuth"], cfg["elevation"], cfg["distance"]
renderer = mujoco.Renderer(model, height=cfg["render_height"], width=cfg["render_width"])


# Project robot parts into the image to check they're all visible.
# MuJoCo free camera: look-at point, distance, azimuth and elevation (degrees).
az, el = np.deg2rad(cfg["azimuth"]), np.deg2rad(cfg["elevation"])
cam_fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
cam_up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
cam_right = np.cross(cam_fwd, cam_up)
cam_pos = np.array(cfg["lookat"]) - cfg["distance"] * cam_fwd
tan_half = np.tan(np.deg2rad(cfg["fovy"]) / 2)
aspect = cfg["render_width"] / cfg["render_height"]


def in_frame(margin=0.06):
    """True if every robot part's centre lands inside the image (with a small margin)."""
    pts = data.geom_xpos[robot_geoms] - cam_pos
    z = pts @ cam_fwd
    if np.any(z <= 0):
        return False
    u = 0.5 + 0.5 * (pts @ cam_right) / z / (tan_half * aspect)   # 0 = left edge, 1 = right
    v = 0.5 - 0.5 * (pts @ cam_up) / z / tan_half                 # 0 = top edge, 1 = bottom
    return bool(np.all((u > margin) & (u < 1 - margin) & (v > margin) & (v < 1 - margin)))


# --- generate -------------------------------------------------------------------
outdir = os.path.join(args.out, args.split)
os.makedirs(outdir, exist_ok=True)
imgs, angs, preview = [], [], []
shard_i, saved, rejected, t0 = 0, 0, 0, time.time()


def flush():
    global imgs, angs, shard_i, saved
    if not imgs:
        return
    path = os.path.join(outdir, f"shard_{shard_i:03d}.npz")
    np.savez_compressed(path, images=np.stack(imgs), angles=np.stack(angs))
    saved += len(imgs)
    print(f"  saved {path} ({len(imgs)} images)")
    imgs, angs, shard_i = [], [], shard_i + 1


for i in range(args.n):
    if i % args.reset_every == 0:
        env.reset(seed=int(rng.integers(2**31)))   # new cube / target placement
    randomize_scene()
    q = sample_pose()
    if q is None:
        rejected += 1
        continue
    renderer.update_scene(data, camera=cam)
    frame = Image.fromarray(renderer.render()).resize((OUT_W, OUT_H), Image.BOX)  # area-style downscale
    arr = np.asarray(frame)
    imgs.append(arr)
    angs.append(q.astype(np.float32))
    if len(preview) < 16:
        preview.append(arr)
    if len(imgs) == args.shard:
        flush()
    if (i + 1) % 100 == 0:
        print(f"{i + 1}/{args.n} images, {(i + 1) / (time.time() - t0):.1f} img/s")

flush()

# 4x4 preview grid to eyeball the data
grid = np.concatenate([np.concatenate(preview[r * 4:(r + 1) * 4], axis=1)
                       for r in range(len(preview) // 4)], axis=0)
Image.fromarray(grid).save(os.path.join(args.out, f"{args.split}_preview.png"))

meta = dict(split=args.split, seed=seed, count=saved, rejected=rejected, image_size=[OUT_W, OUT_H],
            joint_order=names, units="radians", pan_limit_deg=args.pan_limit_deg,
            camera_config="configs/observer_camera.json")
json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=2)
print(f"done: {saved} images saved, {rejected} poses rejected, {time.time() - t0:.0f} s")
renderer.close()
env.close()