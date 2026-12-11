"""Evaluate velocity tracking over a fixed command schedule.

    python scripts/evaluate.py                      # zero-action baseline (holds default pose)
    python scripts/evaluate.py --model runs/go2_ppo # trained SB3 policy
    python scripts/evaluate.py --video out.mp4      # needs imageio + MUJOCO_GL=egl|osmesa

Writes tracking_log.csv with command vs measured body-frame velocities per step and
prints RMS tracking errors per command segment.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from go2_vel import Go2VelocityEnv  # noqa: E402

# (vx, vy, wz, seconds)
SCHEDULE = [
    (0.0, 0.0, 0.0, 2.0),
    (0.5, 0.0, 0.0, 4.0),
    (1.0, 0.0, 0.0, 4.0),
    (0.0, 0.4, 0.0, 4.0),
    (0.0, 0.0, 0.8, 4.0),
    (0.6, 0.0, 0.6, 4.0),
    (0.0, 0.0, 0.0, 2.0),
]


def load_policy(path):
    if path is None:
        return lambda obs: np.zeros(12)
    import pickle

    from stable_baselines3 import PPO

    model = PPO.load(Path(path) / "model")
    with open(Path(path) / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)

    def act(obs):
        o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        return model.predict(o.astype(np.float32), deterministic=True)[0]

    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--csv", default="tracking_log.csv")
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    env = Go2VelocityEnv(episode_seconds=1e6, resample_seconds=1e6, standing_prob=0.0)
    policy = load_policy(args.model)
    obs, _ = env.reset(seed=0)
    frames, rows = [], []
    t = 0
    for vx, vy, wz, secs in SCHEDULE:
        env.set_command(vx, vy, wz)
        errs, fell = [], False
        for _ in range(int(secs / env.dt)):
            obs, r, term, trunc, info = env.step(policy(obs))
            b = info["base_lin_vel"]
            rows.append([t * env.dt, vx, vy, wz, b[0], b[1], info["base_ang_vel"][2]])
            errs.append([info["lin_vel_error"], info["ang_vel_error"]])
            if args.video and t % 2 == 0:
                frames.append(env.render())
            t += 1
            if term:
                fell = True
                break
        e = np.sqrt(np.mean(np.square(errs), axis=0))
        print(f"cmd=({vx:+.1f},{vy:+.1f},{wz:+.1f}) lin_rms={e[0]:.3f} m/s ang_rms={e[1]:.3f} rad/s"
              + ("  FELL" if fell else ""))
        if fell:
            obs, _ = env.reset()
            env.set_command(vx, vy, wz)

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz"])
        w.writerows(rows)
    print(f"wrote {args.csv}")
    if args.video:
        import imageio

        imageio.mimsave(args.video, frames, fps=25)
        print(f"wrote {args.video}")


if __name__ == "__main__":
    main()
