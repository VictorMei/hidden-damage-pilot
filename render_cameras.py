"""Render the SO-101 scene from candidate observer-camera angles.

Usage:  python render_cameras.py
Output: renders/az<angle>_<pose>.png  (one image per camera angle x arm pose)
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import gymnasium as gym
from PIL import Image
import so101_nexus.mujoco  # noqa: F401  (registers the environments)

ENV_ID = "MuJoCoPickAndPlace-v1"
WIDTH, HEIGHT = 640, 480       # MuJoCo's default off-screen size limit

# Camera settings to try. Edit these and re-run to explore.
AZIMUTHS = [90]
ELEVATION = -20
DISTANCE = 0.55

POSES = {
    "rest": {},
    "reach_center": {1: 0.6, 2: -0.6, 3: 0.3},
    "reach_left":   {0: 0.6, 1: 0.6, 2: -0.6, 3: 0.3},
    "reach_right":  {0: -0.6, 1: 0.6, 2: -0.6, 3: 0.3},
}


def find_mujoco(u):
    """Find the MuJoCo model and data objects inside the environment."""
    for m, d in (("model", "data"), ("_model", "_data"), ("mj_model", "mj_data")):
        if hasattr(u, m) and hasattr(u, d) and isinstance(getattr(u, m), mujoco.MjModel):
            return getattr(u, m), getattr(u, d)
    hints = [a for a in dir(u) if "model" in a.lower() or "data" in a.lower()]
    raise RuntimeError(f"Couldn't find MuJoCo model/data. Possible attributes: {hints}")


env = gym.make(ENV_ID)
env.reset(seed=0)
model, data = find_mujoco(env.unwrapped)

# The arm's hinge joints, in order (the gripper is left out)
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
arm = hinges[:5]
print("arm joints:", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm])

# Fixed look-at point: the middle of the arm in its rest pose.
# It stays the same for every pose, like a camera bolted in place.
qpos0 = data.qpos.copy()
mujoco.mj_forward(model, data)
lookat = np.mean([data.xpos[model.jnt_bodyid[j]] for j in arm[:4]], axis=0)
print("camera look-at point (m):", np.round(lookat, 3))
print("field of view (deg):", model.vis.global_.fovy)

renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
os.makedirs("renders", exist_ok=True)

for pose_name, nudges in POSES.items():
    data.qpos[:] = qpos0
    for k, dq in nudges.items():
        data.qpos[model.jnt_qposadr[arm[k]]] += dq
    mujoco.mj_forward(model, data)  # update positions without running physics

    for az in AZIMUTHS:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.azimuth, cam.elevation, cam.distance = az, ELEVATION, DISTANCE
        renderer.update_scene(data, camera=cam)
        path = f"renders/az{az:03d}_{pose_name}.png"
        Image.fromarray(renderer.render()).save(path)
        print("saved", path)

renderer.close()
env.close()