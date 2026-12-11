"""Drive the Go2 with the keyboard in the MuJoCo viewer.

    macOS:         mjpython scripts/teleop.py --model runs/go2_ppo
    Linux/Windows: python  scripts/teleop.py --model runs/go2_ppo

The viewer opens with the robot standing in its default pose (no policy running yet).
Keep the TERMINAL focused and press keys there (no Enter needed):

    P            deploy the policy            O   stop the policy (robot holds default pose)
    W / S        forward / backward  (hold to keep moving, release to stop)
    A / D        strafe left / right
    Q / E        turn left / right
    SPACE        stop immediately            R   reset robot (after a fall)
    X or Ctrl-C  quit

Hold-to-move: a terminal only reports key *presses* (and OS auto-repeat while held), never releases.
So a key counts as "held" while presses keep arriving. Right after the first press there is a short
grace period that bridges the OS "delay until repeat" (~0.4-0.5 s on macOS); once auto-repeat starts,
the robot stops ~0.15 s after you let go. To make release feel snappier, shorten
System Settings > Keyboard > "Delay until repeat". Use --pynput for exact press/release events
(needs pip install pynput and, on macOS, Input Monitoring permission for your terminal).
"""
import argparse
import atexit
import os
import select
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from evaluate import load_policy  # noqa: E402
from go2_vel import Go2VelocityEnv  # noqa: E402

DRIVE_KEYS = "wasdqe"
LIMITS = ((-1.0, 1.5), (-0.6, 0.6), (-1.2, 1.2))


class KeyState:
    """Turns key-press events (with auto-repeat) into 'is this key held' booleans."""

    FIRST_GRACE = 0.6   # after the first press: wait this long for auto-repeat to start
    REPEAT_GRACE = 0.15  # once repeating: stop this long after the last press
    REPEAT_GAP = 0.25    # two presses closer than this mean auto-repeat is running

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.last = {}
        self.repeating = {}
        self.exact = set()  # keys with real press/release events (pynput mode)
        self.events = []    # one-shot commands (p, o, r, space, x)

    def press(self, ch):
        ch = ch.lower()
        now = self.clock()
        if ch in DRIVE_KEYS:
            prev = self.last.get(ch)
            self.repeating[ch] = prev is not None and (now - prev) < self.REPEAT_GAP
            self.last[ch] = now
        else:
            self.events.append(ch)

    def pynput_press(self, ch):
        ch = ch.lower()
        if ch in DRIVE_KEYS:
            self.exact.add(ch)
            self.last[ch] = None
        else:
            self.events.append(ch)

    def pynput_release(self, ch):
        self.exact.discard(ch.lower())

    def held(self, ch):
        if ch in self.exact:
            return True
        t = self.last.get(ch)
        if t is None:
            return False
        grace = self.REPEAT_GRACE if self.repeating.get(ch) else self.FIRST_GRACE
        return (self.clock() - t) < grace

    def pop_events(self):
        ev, self.events = self.events, []
        return ev

    def clear(self):
        self.last.clear()
        self.repeating.clear()
        self.exact.clear()


class CommandGenerator:
    """Held keys -> target velocity -> smoothly ramped command."""

    def __init__(self, speed=0.6, side=0.3, turn=0.6, back=0.4, accel_lin=1.5, accel_ang=3.0):
        self.speed, self.side, self.turn, self.back = speed, side, turn, back
        self.accel = np.array([accel_lin, accel_lin, accel_ang])
        self.cmd = np.zeros(3)

    def target(self, keys: KeyState):
        h = keys.held
        vx = self.speed * h("w") - self.back * h("s")
        vy = self.side * (h("a") - h("d"))
        wz = self.turn * (h("q") - h("e"))
        t = np.array([vx, vy, wz], dtype=float)
        for i, (lo, hi) in enumerate(LIMITS):
            t[i] = np.clip(t[i], lo, hi)
        return t

    def update(self, keys, dt):
        step = self.accel * dt
        self.cmd = self.cmd + np.clip(self.target(keys) - self.cmd, -step, step)
        return self.cmd

    def stop(self):
        self.cmd[:] = 0.0


class TerminalKeys:
    """Non-blocking single-key reads from the terminal (cbreak mode, no Enter needed)."""

    def __init__(self, keys: KeyState):
        self.keys = keys
        self.ok = sys.stdin.isatty()
        if self.ok:
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            atexit.register(self.restore)

    def restore(self):
        if self.ok:
            import termios

            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.ok = False

    def poll(self):
        if not self.ok:
            return
        while select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(self.fd, 64).decode(errors="ignore")
            for ch in data:
                if ch == "\x03":
                    self.keys.events.append("x")
                elif ch == "\x1b":
                    continue  # ignore escape sequences such as arrow keys
                elif ch == " ":
                    self.keys.events.append("space")
                elif ch.isprintable():
                    self.keys.press(ch)


def start_pynput(keys: KeyState):
    from pynput import keyboard

    def name(k):
        if k == keyboard.Key.space:
            return "space"
        return getattr(k, "char", None) or ""

    def on_press(k):
        n = name(k)
        if n:
            keys.pynput_press(n)

    def on_release(k):
        n = name(k)
        if n:
            keys.pynput_release(n)

    lst = keyboard.Listener(on_press=on_press, on_release=on_release)
    lst.start()
    return lst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="run dir with model.zip + vecnormalize.pkl")
    ap.add_argument("--speed", type=float, default=0.6, help="forward speed while W is held (m/s)")
    ap.add_argument("--side", type=float, default=0.3, help="strafe speed (m/s)")
    ap.add_argument("--turn", type=float, default=0.6, help="turn rate (rad/s)")
    ap.add_argument("--pynput", action="store_true", help="exact press/release via pynput (see top of file)")
    args = ap.parse_args()

    import mujoco
    import mujoco.viewer

    env = Go2VelocityEnv(episode_seconds=1e6, resample_seconds=1e6, standing_prob=0.0)
    policy = load_policy(args.model)
    keys = KeyState()
    gen = CommandGenerator(args.speed, args.side, args.turn)
    term = None if args.pynput else TerminalKeys(keys)
    if args.pynput:
        start_pynput(keys)
    elif not term.ok:
        print("stdin is not a terminal: run this from a real terminal window.")
        return

    obs, _ = env.reset(seed=0)
    env.set_command(0, 0, 0)
    deployed, fallen = False, False
    last_print = None

    print(__doc__)
    print(">> viewer open. Robot is standing. Press P in this terminal to deploy the policy.")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.base_id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.2, -20, 135
        quit_ = False
        while viewer.is_running() and not quit_:
            t0 = time.time()
            if term:
                term.poll()
            for ev in keys.pop_events():
                if ev == "p" and not deployed:
                    deployed = True
                    print(">> policy DEPLOYED. Hold W to walk forward.")
                elif ev == "o" and deployed:
                    deployed = False
                    gen.stop()
                    print(">> policy stopped (holding default pose).")
                elif ev == "space":
                    gen.stop()
                    keys.clear()
                elif ev == "r":
                    obs, _ = env.reset()
                    gen.stop()
                    keys.clear()
                    fallen = False
                    print(">> reset.")
                elif ev == "x":
                    quit_ = True

            if fallen:
                viewer.sync()
                time.sleep(0.05)
                continue

            cmd = gen.update(keys, env.dt) if deployed else np.zeros(3)
            env.set_command(*cmd)
            action = policy(obs) if deployed else np.zeros(12)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                fallen = True
                print(">> robot fell - press R to reset.")
            shown = tuple(np.round(cmd, 1))
            if shown != last_print:
                last_print = shown
                if deployed:
                    print(f"   command  vx={cmd[0]:+.1f}  vy={cmd[1]:+.1f}  wz={cmd[2]:+.1f}")
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))  # real time
    if term:
        term.restore()


if __name__ == "__main__":
    main()
