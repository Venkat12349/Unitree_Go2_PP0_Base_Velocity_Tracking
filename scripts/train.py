"""Train a velocity-tracking walking policy with PPO (Stable-Baselines3).

    pip install stable-baselines3 torch
    python scripts/train.py --timesteps 20_000_000 --envs 16 --out runs/go2_ppo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from go2_vel import Go2VelocityEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--out", default="runs/go2_ppo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from --out/model.zip if it exists")
    ap.add_argument("--save-every", type=int, default=500_000, help="checkpoint interval in env steps")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    class CommandCurriculum(BaseCallback):
        """Widen command ranges from easy (slow forward) to full over the first 40% of training."""

        START = dict(vx=(0.0, 0.6), vy=(-0.2, 0.2), wz=(-0.4, 0.4))
        END = dict(vx=(-1.0, 1.5), vy=(-0.6, 0.6), wz=(-1.2, 1.2))

        def __init__(self, total, ramp=0.4):
            super().__init__()
            self.total, self.ramp = total, ramp

        def _on_step(self):
            if self.n_calls % 2048:
                return True
            f = min(1.0, self.num_timesteps / (self.ramp * self.total))
            r = {k: tuple(a + f * (b - a) for a, b in zip(self.START[k], self.END[k])) for k in self.START}
            self.training_env.env_method("set_cmd_range", r["vx"], r["vy"], r["wz"])
            self.logger.record("curriculum/frac", f)
            return True

    class Checkpoint(BaseCallback):
        """Save model + normalization stats so a dropped session (e.g. Colab) can resume."""

        def __init__(self, out, every):
            super().__init__()
            self.out, self.every, self.last = Path(out), every, 0

        def _on_step(self):
            if self.num_timesteps - self.last >= self.every:
                self.last = self.num_timesteps
                self.out.mkdir(parents=True, exist_ok=True)
                self.model.save(self.out / "model")
                self.training_env.save(str(self.out / "vecnormalize.pkl"))
            return True

    out = Path(args.out)
    resume = args.resume and (out / "model.zip").exists()
    venv = make_vec_env(Go2VelocityEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv)
    if resume:
        venv = VecNormalize.load(str(out / "vecnormalize.pkl"), venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    venv.env_method("set_cmd_range", *CommandCurriculum.START.values())

    n_steps = 512
    model = PPO(
        "MlpPolicy", venv, device="cpu", seed=args.seed, verbose=1,
        n_steps=n_steps, batch_size=args.envs * n_steps // 4, n_epochs=5,
        learning_rate=lambda progress: 3e-4 * max(progress, 0.1),  # linear decay to 10%
        target_kl=0.03,        # stop an update early if the policy moves too far (was KL ~0.1)
        ent_coef=0.005,        # keep exploring; std had collapsed to 0.18
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]), log_std_init=-0.3),
        tensorboard_log=str(Path(args.out) / "tb"),
    )
    if resume:
        model = PPO.load(out / "model", env=venv, device="cpu")
        print(f"resuming from {model.num_timesteps} steps")
    remaining = max(args.timesteps - model.num_timesteps, 0)
    model.learn(remaining, callback=[CommandCurriculum(args.timesteps), Checkpoint(args.out, args.save_every)],
                reset_num_timesteps=not resume, progress_bar=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save(Path(args.out) / "model")
    venv.save(str(Path(args.out) / "vecnormalize.pkl"))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
