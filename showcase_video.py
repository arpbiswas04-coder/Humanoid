"""Render synchronized checkpoint trials at simulation speed, holding each fall."""
from walk import VIDEO_DIR, ROOT, ENV, SAC, gym
from PIL import Image, ImageDraw, ImageFont
from contextlib import ExitStack
import imageio_ffmpeg as ff
import numpy as np
import sys

seed = int(sys.argv[1])
steps = [int(x) for x in sys.argv[3:] if x != "--tuned"]
tuned = "--tuned" in sys.argv
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
dest = VIDEO_DIR / sys.argv[2]
if dest.exists():
    raise FileExistsError(dest)
title = ImageFont.truetype("segoeuib.ttf", 24)
label = ImageFont.truetype("segoeui.ttf", 18)
width = 480 * len(steps)
with ExitStack() as stack:
    trials = []
    for s in steps:
        folder = "gpu100k" if s <= 100000 else ("gpu500k" if s <= 500000 else "gpu1m")
        if tuned and len(trials) == len(steps)-1: folder = "tuned"
        model = SAC.load(ROOT / "runs" / folder / f"policy_{s}_steps.zip", device="cpu")
        env = stack.enter_context(gym.make(ENV, render_mode="rgb_array", width=480, height=480))
        obs, _ = env.reset(seed=seed)
        trials.append(dict(model=model, env=env, obs=obs, distance=0., n=0, status="Upright"))
    dt = env.unwrapped.dt
    video = ff.write_frames(str(dest), (width,640), fps=1/(2*dt), codec="libx264", quality=8)
    video.send(None)
    stack.callback(video.close)
    for frame in range(501):
        im = Image.new("RGB", (width,640), "#101d30")
        draw = ImageDraw.Draw(im)
        draw.text((20,12), "Humanoid   /   Learning to walk", font=title, fill="white")
        draw.text((width-20,18), f"SAC    /    Trial {seed}    /    {frame*2*dt:.2f} s", anchor="rt", font=label, fill="#9bc9ef")
        for index, (s, trial) in enumerate(zip(steps, trials)):
            x = index*480
            env = trial["env"]
            if trial["status"] == "Upright" or "image" not in trial:
                trial["image"] = Image.fromarray(env.render())
            im.paste(trial["image"], (x,100))
            draw.text((x+18,59), f"{s//1000}K " + (("Tuned" if index == len(steps)-1 else "Original") if tuned else "steps"), font=title, fill="white")
            draw.text((x+460,66),trial["status"],anchor="rt",font=label,
                      fill="#ffb496" if trial["status"]=="Fell" else "#64ebcc")
            draw.text((x+18,596), f"Balance   {trial['n']*dt:.2f} s", font=label, fill="white")
            draw.text((x+460,601), f"Forward   {trial['distance']:+.2f} m", anchor="rt",font=label,fill="#a6daf9")
            for _ in range(2):
                if trial["status"] != "Upright":
                    break
                action, _ = trial["model"].predict(trial["obs"], deterministic=True)
                trial["obs"], _, done, cutoff, info = env.step(action)
                trial["n"] += 1
                trial["distance"] += info["x_velocity"] * dt
                if done or cutoff:
                    trial["status"] = "Fell" if done else "Completed"
                    trial["image"] = Image.fromarray(env.render())
        video.send(im.tobytes())
        if all(t["status"] != "Upright" for t in trials) and all(t["n"] <= frame*2 for t in trials):
            break
    for _ in range(50):
        video.send(im.tobytes())
    for s,t in zip(steps,trials):
        print(s, t["n"]*dt, t["distance"], t["status"])
