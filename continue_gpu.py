"""Continue the original SAC policy, with a separate evaluation environment."""
import csv
from copy import deepcopy
from walk import ROOT, ENV, SAC, Monitor, gym, torch, plot
import numpy as np

run = ROOT / "runs" / "gpu500k"
source = ROOT / "runs" / "gpu100k" / "policy_100000_steps.zip"


def assess(model, env, run=run):
    # Evaluate a CPU copy so evaluation cannot change training mode or weights.
    policy = deepcopy(model.actor).cpu()
    policy.set_training_mode(False)
    rows = []
    for seed in range(100, 120):
        obs, _ = env.reset(seed=seed)
        distance = reward = 0.
        for t in range(1, 1001):
            action, _ = policy.predict(obs, deterministic=True)
            obs, r, done, truncated, info = env.step(action)
            distance += info["x_velocity"] * env.unwrapped.dt
            reward += r
            if done or truncated:
                break
        rows.append([model.num_timesteps, seed, t*env.unwrapped.dt, distance, reward])
    means = np.mean(rows, axis=0)[2:]
    for name, header, values in [
        ("trials", "steps,seed,duration_s,forward_m,reward", rows),
        ("summary", "steps,mean_seconds,mean_forward_m,mean_reward", [[model.num_timesteps, *means]])
    ]:
        with (run / (name + ".csv")).open("a", newline="") as f:
            if f.tell() == 0:
                f.write(header + "\n")
            csv.writer(f).writerows(values)
    print("Evaluation", model.num_timesteps, "seconds, metres, reward", means, flush=True)
    return float(means[2])


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run.mkdir(exist_ok=False)
    with Monitor(gym.make(ENV), str(run / "episodes.monitor.csv")) as env, gym.make(ENV) as test:
        model = SAC.load(source, env=env, device="cuda")
        assert model.num_timesteps == 100000
        assert all(next(net.parameters()).is_cuda for net in (model.actor, model.critic, model.critic_target))
        print(torch.cuda.get_device_name(0), "resuming", model.num_timesteps, "updates", model._n_updates)
        assess(model, test)
        # No replay data was stored in the original ZIP. Sample the existing
        # stochastic policy, keeping weights fixed until the buffer fills a bit.
        updates = model.gradient_steps
        model.gradient_steps = 0
        model.learn(2000, reset_num_timesteps=False, log_interval=20)
        model.gradient_steps = updates
        print("Replay warmup complete", model.replay_buffer.size(), "gradient steps", updates)
        for target in range(150000, 500001, 50000):
            model.learn(target-model.num_timesteps, reset_num_timesteps=False, log_interval=20)
            assert model.num_timesteps == target
            model.save(run / f"policy_{target}_steps")
            assess(model, test)
        model.save_replay_buffer(run / "replay.pkl")
    plot(run)


if __name__ == "__main__":
    main()
