"""Sanity checks for the Go2 velocity-tracking env. Run: python scripts/check_env.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gymnasium.utils.env_checker import check_env  # noqa: E402

from go2_vel import Go2VelocityEnv  # noqa: E402

env = Go2VelocityEnv()
check_env(env, skip_render_check=True)
print("gymnasium check_env: OK")

m = env.model
print(f"total mass {m.body_mass.sum():.2f} kg, nq={m.nq}, nv={m.nv}, nu={m.nu}")
assert 14.5 < m.body_mass.sum() < 16.5

# standing in place with zero action must not fall over
env.reset(seed=0)
env.set_command(0, 0, 0)
for _ in range(250):
    _, _, term, _, _ = env.step(np.zeros(12))
    assert not term, "robot fell while standing"
print(f"stands: height={env.data.qpos[2]:.3f} m, all feet in contact={env.last_contacts.all()}")

# frame conventions: pushing the base forward in the world must show up as +x body velocity at yaw=0
env.reset(seed=0)
env.data.qpos[3:7] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # yaw 90 deg
env.data.qvel[0:3] = [0, 1.0, 0]  # world +y == body +x
import mujoco  # noqa: E402

mujoco.mj_forward(env.model, env.data)
v = env._lin_vel_body()
assert np.allclose(v, [1, 0, 0], atol=1e-6), v
print("body-frame velocity conversion: OK")
print("all checks passed")
