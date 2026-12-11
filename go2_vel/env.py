"""MuJoCo velocity-command tracking environment for the Unitree Go2.

The robot is loaded from ``urdf/go2.urdf``; a free base joint, a ground plane and
torque actuators are added programmatically. Control is joint-position targets
(``q_des = q_default + action_scale * action``) tracked by an explicit PD loop.

Observation (47): base ang vel (body) 3, projected gravity 3, command [vx, vy, wz] 3,
                  q - q_default 12, dq 12, previous action 12, gait clock sin/cos 2.
Action (12):      normalized joint-position offsets, order FL, FR, RL, RR x (hip, thigh, calf).
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ROOT = Path(__file__).resolve().parent.parent
URDF_PATH = ROOT / "urdf" / "go2.urdf"
# Official Unitree Go2 (MuJoCo Menagerie): meshes, checkered floor, sky. Pass URDF_PATH for the simplified model.
MODEL_PATH = ROOT / "models" / "unitree_go2" / "scene.xml"
LEGS = ["FL", "FR", "RL", "RR"]
JOINT_TYPES = ["hip", "thigh", "calf"]
JOINT_NAMES = [f"{leg}_{j}_joint" for leg in LEGS for j in JOINT_TYPES]

DEFAULT_Q = np.array(
    [0.0, 0.8, -1.5,   # FL
     0.0, 0.8, -1.5,   # FR
     0.0, 0.8, -1.5,   # RL
     0.0, 0.8, -1.5],  # RR
    dtype=np.float64,
)


class Go2VelocityEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        sim_dt: float = 0.005,
        decimation: int = 4,
        episode_seconds: float = 20.0,
        resample_seconds: float = 5.0,
        kp: float = 60.0,
        kd: float = 1.2,
        action_scale: float = 0.35,
        gait_freq: float = 2.5,
        duty: float = 0.6,
        cmd_range: dict | None = None,
        standing_prob: float = 0.05,
        air_time_target: float = 0.15,
        reward_scales: dict | None = None,
        tracking_sigma: float = 0.1,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.sim_dt, self.decimation = sim_dt, decimation
        self.dt = sim_dt * decimation
        self.max_steps = int(episode_seconds / self.dt)
        self.resample_steps = int(resample_seconds / self.dt)
        self.kp, self.kd, self.action_scale = kp, kd, action_scale
        self.cmd_range = cmd_range or {"vx": (-1.0, 1.5), "vy": (-0.6, 0.6), "wz": (-1.2, 1.2)}
        self.standing_prob = standing_prob
        self.air_time_target = air_time_target
        self.gait_freq, self.duty = gait_freq, duty
        self.phase = 0.0
        self.sigma = tracking_sigma
        self.scales = {
            "track_lin_vel": 2.0,
            "track_ang_vel": 1.0,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "orientation": -0.5,
            "torques": -1e-5,
            "action_rate": -0.01,
            "feet_air_time": 0.5,
            "gait_contact": 0.5,
            "stand_still": -0.1,
        }
        if reward_scales:
            self.scales.update(reward_scales)

        self._build_model(model_path)

        n = 12
        self.observation_space = spaces.Box(-np.inf, np.inf, (47,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (n,), dtype=np.float32)
        self._renderer = None
        self.rng = np.random.default_rng()
        self.command = np.zeros(3)
        self.last_action = np.zeros(n)
        self.step_count = 0

    # ------------------------------------------------------------------ model
    def _build_model(self, model_path):
        if str(model_path).endswith(".xml"):
            self._build_mjcf(model_path)
        else:
            self._build_urdf(model_path)

    def _finish_model(self):
        """Index lookups shared by both model sources."""
        m = self.model
        self.data = mujoco.MjData(m)
        self.joint_qpos_adr = np.array([m.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.joint_dof_adr = np.array([m.joint(n).dofadr[0] for n in JOINT_NAMES])
        self.joint_lower = np.array([m.joint(n).range[0] for n in JOINT_NAMES])
        self.joint_upper = np.array([m.joint(n).range[1] for n in JOINT_NAMES])
        # actuator index driving each joint, and its torque limit
        self.act_ids = np.array([int(np.where(m.actuator_trnid[:, 0] == m.joint(n).id)[0][0]) for n in JOINT_NAMES])
        self.torque_limit = m.actuator_ctrlrange[self.act_ids, 1].copy()
        self.base_id = m.body("base").id
        self.floor_gid = m.geom("floor").id
        self.base_gids = set(np.where(m.geom_bodyid == self.base_id)[0])

    def _build_mjcf(self, model_path):
        spec = mujoco.MjSpec.from_file(str(model_path))
        spec.option.timestep = self.sim_dt
        self.model = spec.compile()
        self._finish_model()
        # feet are the sphere geoms named after their leg
        self.foot_gids = np.array([self.model.geom(n).id for n in LEGS])

    def _build_urdf(self, urdf_path):
        spec = mujoco.MjSpec.from_file(str(urdf_path))
        spec.option.timestep = self.sim_dt
        spec.body("base").add_freejoint()

        # ground plane: collides with robot geoms only (robot self-collision disabled)
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
            friction=[1.0, 0.005, 0.0001], contype=0, conaffinity=1, rgba=[0.5, 0.55, 0.6, 1],
        )
        for g in spec.geoms:
            if g.name != "floor":
                g.contype, g.conaffinity = 1, 0
                g.friction = [1.0, 0.005, 0.0001]
        spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
        self._add_look(spec)

        # torque limits from the URDF effort values (Go2: 23.7 Nm hip/thigh, 45.43 Nm calf)
        known = {"hip": 23.7, "thigh": 23.7, "calf": 45.43}
        for name in JOINT_NAMES:
            lim = known[name.split("_")[1]]
            spec.add_actuator(name=name.replace("_joint", "_motor"), target=name,
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[1, 0, 0, 0, 0, 0],
                              ctrllimited=True, ctrlrange=[-lim, lim])

        self.model = spec.compile()
        self._finish_model()
        # MuJoCo fuses fixed URDF joints, so the foot link is merged into the calf body;
        # the feet are the sphere geoms (ordered FL, FR, RL, RR like the URDF)
        self.foot_gids = np.array(
            [g for g in range(self.model.ngeom) if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        )
        assert len(self.foot_gids) == 4, "expected 4 foot geoms"

    @staticmethod
    def _add_look(spec):
        """Colors + a visual-only head so the viewer looks like a Go2. Does not affect physics
        (no collisions, negligible mass)."""
        colors = {"base": [0.92, 0.92, 0.94, 1], "hip": [0.15, 0.15, 0.17, 1],
                  "thigh": [0.2, 0.2, 0.22, 1], "calf": [0.75, 0.76, 0.8, 1]}
        for g in spec.geoms:
            if g.name == "floor":
                continue
            body = g.parent.name
            if body == "base":
                g.rgba = colors["base"]
            elif g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
                g.rgba = [0.05, 0.05, 0.05, 1]  # foot
            else:
                for k in ("hip", "thigh", "calf"):
                    if k in body:
                        g.rgba = colors[k]
        base = spec.body("base")
        for pos, size, rgba in [([0.23, 0, 0.01], [0.05, 0.045, 0.045], [0.12, 0.12, 0.14, 1]),
                                ([0.0, 0, 0.062], [0.12, 0.04, 0.008], [0.12, 0.12, 0.14, 1])]:
            base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                          contype=0, conaffinity=0, density=1e-6)

    # ---------------------------------------------------------------- helpers
    def _base_quat(self):
        return self.data.qpos[3:7]

    def _rot_inv(self, v):
        """Rotate world-frame vector into the base frame."""
        out, qi = np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(qi, self._base_quat())
        mujoco.mju_rotVecQuat(out, v, qi)
        return out

    def _lin_vel_body(self):
        return self._rot_inv(self.data.qvel[0:3])

    def _ang_vel_body(self):
        return self.data.qvel[3:6].copy()  # free-joint angular velocity is already in the body frame

    def _projected_gravity(self):
        return self._rot_inv(np.array([0.0, 0.0, -1.0]))

    def _foot_contacts(self):
        contact = np.zeros(4, dtype=bool)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = (c.geom1, c.geom2)
            if self.floor_gid in pair:
                other = pair[0] if pair[1] == self.floor_gid else pair[1]
                hits = np.where(self.foot_gids == other)[0]
                if hits.size:
                    contact[hits[0]] = True
        return contact

    def _base_in_contact(self):
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.floor_gid in (c.geom1, c.geom2):
                other = c.geom1 if c.geom2 == self.floor_gid else c.geom2
                if other in self.base_gids:
                    return True
        return False

    def _sample_command(self):
        if self.rng.random() < self.standing_prob:
            self.command[:] = 0.0
            return
        r = self.cmd_range
        self.command[:] = [self.rng.uniform(*r["vx"]), self.rng.uniform(*r["vy"]), self.rng.uniform(*r["wz"])]
        if np.linalg.norm(self.command[:2]) < 0.1:
            self.command[:2] = 0.0

    def _gait_match(self, contacts, moving):
        """Fraction of feet whose contact state matches a trot schedule (diagonal pairs FL+RR / FR+RL).
        At zero command every foot should be on the ground."""
        if not moving:
            return float(np.mean(contacts))
        offsets = np.array([0.0, 0.5, 0.5, 0.0])  # FL, FR, RL, RR
        stance = ((self.phase + offsets) % 1.0) < self.duty
        return float(np.mean(contacts == stance))

    def set_cmd_range(self, vx, vy, wz):
        """Update sampling ranges (used by the training curriculum). Each arg is (lo, hi)."""
        self.cmd_range = {"vx": tuple(vx), "vy": tuple(vy), "wz": tuple(wz)}

    def set_command(self, vx: float, vy: float, wz: float):
        """Override the velocity command (e.g. for evaluation/teleop)."""
        self.command[:] = [vx, vy, wz]

    def _obs(self):
        q = self.data.qpos[self.joint_qpos_adr]
        dq = self.data.qvel[self.joint_dof_adr]
        obs = np.concatenate([
            self._ang_vel_body() * 0.25,
            self._projected_gravity(),
            self.command * np.array([2.0, 2.0, 0.25]),
            (q - DEFAULT_Q),
            dq * 0.05,
            self.last_action,
            [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)],
        ])
        return obs.astype(np.float32)

    # -------------------------------------------------------------------- API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        yaw = self.rng.uniform(-np.pi, np.pi)
        self.data.qpos[0:2] = 0.0
        self.data.qpos[2] = 0.36
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[self.joint_qpos_adr] = DEFAULT_Q + self.rng.uniform(-0.05, 0.05, 12)
        mujoco.mj_forward(self.model, self.data)

        self.last_action = np.zeros(12)
        self.feet_air_time = np.zeros(4)
        self.last_contacts = np.zeros(4, dtype=bool)
        self.step_count = 0
        self.phase = 0.0
        self._sample_command()
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = DEFAULT_Q + self.action_scale * action
        torque = np.zeros(12)
        for _ in range(self.decimation):
            q = self.data.qpos[self.joint_qpos_adr]
            dq = self.data.qvel[self.joint_dof_adr]
            torque = np.clip(self.kp * (target - q) - self.kd * dq, -self.torque_limit, self.torque_limit)
            self.data.ctrl[self.act_ids] = torque
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self.phase = (self.phase + self.gait_freq * self.dt) % 1.0
        if self.step_count % self.resample_steps == 0:
            self._sample_command()

        lin_b, ang_b, grav = self._lin_vel_body(), self._ang_vel_body(), self._projected_gravity()
        q = self.data.qpos[self.joint_qpos_adr]

        contacts = self._foot_contacts()
        first_contact = (self.feet_air_time > 0.0) & contacts
        self.feet_air_time += self.dt
        air = np.sum((self.feet_air_time - self.air_time_target) * first_contact)
        self.feet_air_time *= ~contacts
        self.last_contacts = contacts

        lin_err = np.sum((self.command[:2] - lin_b[:2]) ** 2)
        ang_err = (self.command[2] - ang_b[2]) ** 2
        moving = np.linalg.norm(self.command) > 0.1
        terms = {
            "track_lin_vel": np.exp(-lin_err / self.sigma),
            "track_ang_vel": np.exp(-ang_err / self.sigma),
            "lin_vel_z": lin_b[2] ** 2,
            "ang_vel_xy": np.sum(ang_b[:2] ** 2),
            "orientation": np.sum(grav[:2] ** 2),
            "torques": np.sum(torque ** 2),
            "action_rate": np.sum((action - self.last_action) ** 2),
            "feet_air_time": air * float(moving),
            "gait_contact": self._gait_match(contacts, moving),
            "stand_still": np.sum(np.abs(q - DEFAULT_Q)) * float(not moving),
        }
        reward = sum(self.scales[k] * v for k, v in terms.items()) * self.dt
        self.last_action = action

        height = self.data.qpos[2]
        terminated = bool(self._base_in_contact() or grav[2] > -0.5 or height < 0.12)
        truncated = self.step_count >= self.max_steps
        info = {
            "lin_vel_error": float(np.sqrt(lin_err)),
            "ang_vel_error": float(np.sqrt(ang_err)),
            "base_lin_vel": lin_b.copy(),
            "base_ang_vel": ang_b.copy(),
            "command": self.command.copy(),
            **{f"rew/{k}": float(self.scales[k] * v * self.dt) for k, v in terms.items()},
        }
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.base_id
        cam.distance, cam.elevation, cam.azimuth = 1.8, -20, 135
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
