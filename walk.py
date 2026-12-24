from pathlib import Path
import os
import argparse

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "showcase" / "generated" if os.getenv("HUMANOID_NEW_VIDEOS") == "1" else ROOT / "showcase"
for key, subdir in {"TORCH_HOME": "torch-cache", "CUDA_CACHE_PATH": "cuda-cache",
                    "TORCHINDUCTOR_CACHE_DIR": "inductor", "TEMP": "tmp", "TMP": "tmp"}.items():
    path = ROOT / "venv" / subdir
    path.mkdir(exist_ok=True)
    os.environ[key] = str(path)
os.environ["MPLCONFIGDIR"] = str(ROOT / "venv" / "mpl")
os.environ["MPLBACKEND"] = "Agg"
import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

torch.set_num_threads(1)
ENV = "Humanoid-v5"


def train(folder, steps, seed, interval, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. GPU training cancelled.")
        print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    folder.mkdir(parents=True, exist_ok=False)
    with Monitor(gym.make(ENV), str(folder / "episodes.monitor.csv")) as env:
        model = SAC("MlpPolicy", env, device=device, seed=seed, verbose=1,
                    learning_starts=500, buffer_size=min(steps, 200_000))
        for network in (model.actor, model.critic, model.critic_target):
            if next(network.parameters()).device.type != device:
                raise RuntimeError("Unexpected network device")
        print("Actor and critics on", model.device, "target steps", steps, flush=True)
        model.save(folder / "policy_0_steps")
        callback = CheckpointCallback(interval, str(folder), name_prefix="policy", verbose=2)
        try:
            model.learn(steps, callback=callback, log_interval=20)
        except KeyboardInterrupt:
            print("Training interrupted. Saving current policy.")
        if model.num_timesteps:
            model.save(folder / f"policy_{model.num_timesteps}_steps")
    plot(folder)


def plot(folder):
    import csv
    import numpy as np
    import matplotlib.pyplot as plt
    with (folder / "episodes.monitor.csv").open() as f:
        next(f)
        rows = list(csv.DictReader(f))
    if not rows:
        print("No completed episodes yet.")
        return
    x = {"gpu500k": 100000, "gpu1m": 500000, "tuned": 600000}.get(folder.name, 0) + np.cumsum([int(r["l"]) for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    for ax, key, title in zip(axes, ["r", "l"], ["Episode reward", "Steps before reset"]):
        y = [float(r[key]) for r in rows]
        n = min(20, len(y))
        ax.plot(x, y, color="#99b6ca", linewidth=1)
        ax.plot(x[n-1:], np.convolve(y, np.ones(n)/n, "valid"), color="#00685f",
                linewidth=2, label=f"{n}-episode average")
        ax.set_ylabel(title)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    axes[0].set_title(f"Humanoid-v5   /   SAC   /   {len(rows)} episodes", loc="left")
    axes[1].set_xlabel("Training steps")
    fig.savefig(folder / "progress.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "plot"])
    p.add_argument("run")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--interval", type=int, default=25000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    folder = ROOT / "runs" / args.run
    if args.command == "train":
        if min(args.steps,args.interval) < 1:
            p.error("Steps and interval must be positive")
        train(folder, args.steps, args.seed, args.interval, args.device)
    else:
        plot(folder)
