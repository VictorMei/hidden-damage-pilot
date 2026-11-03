"""Verify the encoder-link offset wrapper on so101-nexus (CPU, no policy).

The wrapper is the whole fault model:
  reported joint = true joint - delta      (what the policy sees)
  physical target = commanded target + delta  (where the joint really goes)
which is exactly what a coupling slipped by delta between encoder and link does.
"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import gymnasium as gym
import so101_nexus.mujoco  # noqa: F401


class EncoderOffset(gym.Wrapper):
    """delta: radians per arm joint (gripper untouched)."""

    def __init__(self, env, delta):
        super().__init__(env)
        self.delta = np.asarray(delta, dtype=np.float64)
        self.n = len(self.delta)

    def action(self, a):
        a = np.array(a, dtype=np.float64)
        a[: self.n] += self.delta
        lo, hi = self.env.action_space.low, self.env.action_space.high
        return np.clip(a, lo, hi).astype(np.float32)

    def reported_qpos(self):
        q = np.array(self.env.unwrapped._get_current_qpos(), dtype=np.float64)
        q[: self.n] -= self.delta
        return q

    def step(self, a):
        return self.env.step(self.action(a))


def settle(env, target, steps=60):
    for _ in range(steps):
        env.step(target)


env_id = sys.argv[1] if len(sys.argv) > 1 else "MuJoCoPickAndPlace-v1"
base = gym.make(env_id)
base.reset(seed=0)
u = base.unwrapped
q0 = np.array(u._get_current_qpos(), dtype=np.float64)
print("init qpos (rad):", np.round(q0, 4), "len", len(q0))

target = np.array(q0[:6], dtype=np.float32)
target[1] += 0.3  # move shoulder_lift a bit so gravity loads the joint
target[2] -= 0.3

# 1) healthy: where does the arm settle for this command?
settle(base, target)
q_healthy = np.array(u._get_current_qpos(), dtype=np.float64)[:5]

# 2) faulted: same command through a 3 deg offset on joints 1 and 2
deg = np.deg2rad(3.0)
delta = np.array([0.0, deg, -deg, 0.0, 0.0])
base.reset(seed=0)
f = EncoderOffset(base, delta)
settle(f, target)
q_true = np.array(u._get_current_qpos(), dtype=np.float64)[:5]
q_rep = f.reported_qpos()[:5]

np.set_printoptions(precision=3, suppress=True)
print("commanded       (deg):", np.rad2deg(target[:5]))
print("healthy settle  (deg):", np.rad2deg(q_healthy))
print("faulted TRUE    (deg):", np.rad2deg(q_true))
print("faulted REPORTED(deg):", np.rad2deg(q_rep))
print("true - healthy  (deg):", np.rad2deg(q_true - q_healthy), " <- should equal delta:", np.rad2deg(delta))
print("reported - healthy (deg):", np.rad2deg(q_rep - q_healthy), " <- should be ~0 (fault invisible in proprioception)")
ok = np.allclose(q_true - q_healthy, delta, atol=np.deg2rad(0.2)) and np.allclose(q_rep, q_healthy, atol=np.deg2rad(0.2))
print("PASS" if ok else "CHECK")