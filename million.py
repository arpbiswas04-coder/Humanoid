"""Train from the saved 500K SAC state and replay, recording each milestone."""
import subprocess
import sys
import traceback
import imageio_ffmpeg as ff
from continue_gpu import assess
from walk import VIDEO_DIR, ROOT, ENV, SAC, Monitor, gym, torch, plot

run = ROOT / "runs" / "gpu1m"
source = ROOT / "runs" / "gpu500k"


def render(step):
    previous = 350000 if step == 500000 else 500000
    name = f"{step//50000}-100k-{previous//1000}k-{step//1000}k.mp4"
    temp = VIDEO_DIR / ("partial-" + name)
    dest = temp.with_name(name)
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run([sys.executable, str(ROOT / "showcase_video.py"), "117",
                    temp.name, "100000", str(previous), str(step)],
                   check=True, timeout=300)
    frames, seconds = ff.count_frames_and_secs(str(temp))
    if frames < 51 or seconds < 1:
        raise ValueError("Incomplete video")
    temp.rename(dest)
    print("Verified showcase video", name, frames, "frames", flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run.mkdir(exist_ok=False)
    with Monitor(gym.make(ENV), str(run / "episodes.monitor.csv")) as env, gym.make(ENV) as test:
        model = SAC.load(source / "policy_500000_steps.zip", env=env, device="cuda")
        model.load_replay_buffer(source / "replay.pkl")
        replay = model.replay_buffer
        assert model.num_timesteps == 500000 and replay.size() == 100000
        assert replay.device.type == "cuda" and model.gradient_steps > 0
        assert all(next(n.parameters()).is_cuda for n in (model.actor, model.critic, model.critic_target))
        print(torch.cuda.get_device_name(0), "resuming", model.num_timesteps,
              "updates", model._n_updates, "replay transitions", replay.size(), flush=True)
        assess(model, test, run)
        for target in range(550000, 1000001, 50000):
            model.learn(target-model.num_timesteps, reset_num_timesteps=False, log_interval=5)
            assert model.num_timesteps == target
            model.save(run / f"policy_{target}_steps")
            model.save_replay_buffer(run / "next.pkl")
            (run / "next.pkl").replace(run / "replay.pkl")
            (run / "replay_step.txt").write_text(str(target))
            assess(model, test, run)
            try:
                render(target)
            except Exception:
                traceback.print_exc()
                print("Video failed for", target, "continuing training")
    plot(run)


if __name__ == "__main__":
    main()
