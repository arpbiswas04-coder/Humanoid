"""Fine-tune the 600K SAC agent. Only the training environment changes."""
from walk import VIDEO_DIR, ROOT, ENV, SAC, Monitor, gym, torch, plot
from continue_gpu import assess
import subprocess, sys, shutil, traceback
import imageio_ffmpeg as ff

run = ROOT / "runs" / "tuned"
source = ROOT / "runs/gpu1m/policy_600000_steps.zip"
lr = 0.00005


class WalkingReward(gym.Wrapper):
    def step(self, action):
        obs, reward, done, cutoff, info = self.env.step(action)
        # Torso local up axis projected onto world up.
        up = self.unwrapped.data.body("torso").xmat[8]
        if done:
            reward -= 5.0
        else:
            reward += 0.5 * max(-1., min(1., info["x_velocity"]))
            reward -= 0.25 * abs(info["y_velocity"]) + 0.5 * (1 - up)
        return obs, reward, done, cutoff, info


def video(step):
    dest = VIDEO_DIR / f"tuned-{step//1000}k.mp4"
    tmp = dest.with_name("partial-" + dest.name)
    subprocess.run([sys.executable, str(ROOT / "showcase_video.py"), "117", tmp.name,
                    "600000", str(step), str(step), "--tuned"], check=True, timeout=300)
    count, length = ff.count_frames_and_secs(str(tmp))
    if count < 51 or length < 1:
        raise ValueError("Video incomplete")
    tmp.rename(dest)
    print("Verified", dest, count, "frames")


def promote(checkpoint, step, score):
    temp = run / "candidate.zip"
    shutil.copyfile(checkpoint, temp)
    temp.replace(run / "best.zip")
    (run / "best.txt").write_text(f"steps={step}\nmean_original_reward={score}\n")
    print("Best policy", step, score)
    return score


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run.mkdir(exist_ok=False)
    with Monitor(WalkingReward(gym.make(ENV)), str(run / "episodes.monitor.csv")) as env, gym.make(ENV) as test:
        model = SAC.load(source, env=env, device="cuda", learning_rate=lr)
        assert model.num_timesteps == 600000 and model.lr_schedule(1.) == lr
        assert all(next(n.parameters()).is_cuda for n in (model.actor, model.critic, model.critic_target))
        print(torch.cuda.get_device_name(0), model.num_timesteps, "updates", model._n_updates, "lr", lr)
        best = promote(source, 600000, assess(model, test, run))
        model.gradient_steps = 0
        model.learn(5000, reset_num_timesteps=False, log_interval=5)
        model.gradient_steps = 1
        print("Fresh transitions", model.replay_buffer.size())
        for step in range(650000, 1000001, 50000):
            model.learn(step-model.num_timesteps, reset_num_timesteps=False, log_interval=5)
            assert model.num_timesteps == step
            path = run / f"policy_{step}_steps.zip"
            model.save(path)
            score = assess(model, test, run)
            if score > best:
                best = promote(path, step, score)
            model.save_replay_buffer(run / "next.pkl")
            (run / "next.pkl").replace(run / "replay.pkl")
            (run / "replay_step.txt").write_text(str(step))
            try:
                video(step)
            except Exception:
                traceback.print_exc()
                print("Video failed at", step)
    plot(run)


if __name__ == "__main__":
    main()
