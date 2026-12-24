from walk import ROOT, ENV, SAC, gym, argparse
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


def compare(folder, steps):
    policies = [SAC.load(folder / f"policy_{s}_steps.zip", device="cpu") for s in steps]
    font = ImageFont.truetype("segoeuib.ttf", 18)
    with gym.make(ENV, render_mode="rgb_array", width=384, height=384,
                  terminate_when_unhealthy=False) as env:
        frames = []
        for step, model in zip(steps, policies):
            obs, _ = env.reset(seed=123)
            clip = []
            fall = None
            for i in range(100):
                if not env.unwrapped.is_healthy and fall is None:
                    fall = i * env.unwrapped.dt
                if i % 2 == 0:
                    panel = Image.new("RGB", (384,432), "#132439")
                    panel.paste(Image.fromarray(env.render()), (0,48))
                    draw = ImageDraw.Draw(panel)
                    draw.text((16,10), f"{step:,} steps", font=font, fill="white")
                    draw.text((365,10), "Upright" if fall is None else f"Fell at {fall:.2f}s",
                              font=font, anchor="rt", fill="#65ebcf" if fall is None else "#ffae89")
                    clip.append(np.asarray(panel))
                action, _ = model.predict(obs, deterministic=True)
                obs, *_ = env.step(action)
            print(step, "first unhealthy time", fall)
            frames.append(clip)
    writer = imageio_ffmpeg.write_frames(str(folder / "comparison.mp4"),
              (384*len(steps),432), fps=12, codec="libx264", quality=8)
    writer.send(None)
    try:
        for panels in zip(*frames):
            writer.send(np.concatenate(panels, axis=1).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("steps", nargs="+", type=int)
    args = p.parse_args()
    compare(ROOT / "runs" / args.run, args.steps)
