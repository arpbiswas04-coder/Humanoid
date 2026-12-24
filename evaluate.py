"""Evaluate saved policies on the same unseen initial poses."""
from walk import ROOT, ENV, SAC, gym, argparse
import numpy as np
import csv


def evaluate(folder, steps):
    with gym.make(ENV) as env, (folder / "evaluation.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["steps", "seed", "duration_s", "forward_m", "reward"])
        for step in steps:
            model = SAC.load(folder / f"policy_{step}_steps.zip", device="cpu")
            trials = []
            for seed in range(100, 120):
                obs, _ = env.reset(seed=seed)
                distance = score = 0.
                for t in range(1, 1001):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, done, truncated, info = env.step(action)
                    distance += info["x_velocity"] * env.unwrapped.dt
                    score += reward
                    if done or truncated:
                        break
                trial = (t * env.unwrapped.dt, distance, score)
                trials.append(trial)
                writer.writerow([step, seed, *trial])
            print(f"{step:,} steps | mean seconds, forward metres, reward:", np.mean(trials, axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("steps", nargs="+", type=int)
    args = p.parse_args()
    evaluate(ROOT / "runs" / args.run, args.steps)
