# Teaching a humanoid to walk

How far can a simulated humanoid get with a reward signal and no demonstration of how to step? I trained a 17-motor robot in MuJoCo using Soft Actor-Critic (SAC), saved policies along the way, and replayed them from identical starting poses.

**The best balance came at 600,000 steps.** That policy stayed upright for the full 15 seconds in 14 of 20 trials. A second run with revised rewards produced the longest average forward displacement at 800,000 steps. Both policies outperformed their respective million-step endpoints on average return.

[Watch the 600K vs 1M comparison](showcase/21-final-600k-vs-1m.mp4) · [Watch the tuned 800K comparison](showcase/tuned-800k.mp4) · [All 31 videos](#video-gallery) · [Run locally](#run-locally)

![Mean upright time, forward displacement and return by checkpoint for the original and tuned policies](results/evaluation.png)

## Results

Each row averages 20 deterministic rollouts on the same initial-state seeds, 100 through 119. Each rollout lasts up to 1,000 simulator control steps, or 15 simulated seconds. A full episode means the torso stayed within the environment's healthy height range until timeout. It does not guarantee a natural gait.

| Policy | Time upright | Forward displacement | Mean return | Full episodes |
| --- | ---: | ---: | ---: | ---: |
| Untrained | 0.26 s | 0.004 m | 80 | 0/20 |
| Original 100K | 1.56 s | 0.35 m | 513 | 0/20 |
| Original 500K | 8.34 s | 3.62 m | 2,902 | 4/20 |
| **Original 600K** | **12.20 s** | 3.99 m | **4,155** | **14/20** |
| Original 750K | 9.85 s | 4.65 m | 3,454 | 8/20 |
| **Tuned 800K** | 11.34 s | **5.17 m** | 3,945 | 10/20 |
| Original 1M | 5.14 s | 1.74 m | 1,736 | 5/20 |
| Tuned 1M | 6.53 s | 2.35 m | 2,215 | 2/20 |

[All checkpoint means](results/summary.csv) · [Per-trial measurements](results/trials.csv) · [Chart generation](report.py)

Forward displacement sums signed center-of-mass velocity along the x-axis times the simulation timestep. Moving backward reduces it. A forward fall can add distance, which is why the table also reports upright time. Return is the sum of the original environment rewards over one episode.

**What changed after retraining?** At 800K the tuned policy covered about 30% more ground than the 600K baseline, but finished four fewer trials. The training runs changed both learning rate and rewards together, so these results cannot isolate the effect of either change. The same seeds were used for checkpoint selection and reporting. A stronger follow-up would test the chosen models on unseen seeds across several independent training runs.

## Training history

A step is one motor command vector followed by a physics update. An episode ends at a fall or the time limit. The episode counts below come from completed rows in the training monitors. Partial episodes at the end of each process are excluded, as are evaluation rollouts.

| Stage | New steps | Completed training episodes | What happened |
| --- | ---: | ---: | --- |
| CPU pilot | 3,000 | 130 | Tested learning, logging, evaluation and rendering |
| GPU start, 0–100K | 100,000 | 1,149 | Trained a fresh SAC agent and saved every 25K |
| 100K–500K | 400,000 | 1,384 | Restored the policy and collected 2,000 fresh transitions before updating |
| 500K–1M | 500,000 | 1,150 | Restored the policy and its 100K-transition replay buffer |
| Tuned branch, 600K–1M | 400,000 | 760 | Returned to the original 600K policy and collected 5,000 fresh transitions under revised rewards |
| **Total** | **1,403,000** | **4,573** | Includes the separate pilot and both branches |

The original path accounts for 3,683 completed episodes. The tuned branch shares its first 600K steps with the original path. Its 1M label includes that shared history. The original 100K and 600K checkpoints had no matching replay snapshot available when training resumed.

## Architecture

```mermaid
flowchart LR
    E["Humanoid-v5 · MuJoCo CPU"] -->|348 observations| A["SAC actor"]
    A -->|17 motor commands| E
    E -->|state, action, reward, next state, done| B["Replay buffer"]
    B -->|256 samples| Q["Twin Q critics"]
    T["Target critics"] --> Q
    Q -->|policy objective| A
    Q -->|soft updates| T
    A -->|saved policy| V["Separate evaluation environment"]
    V --> C["Trial CSVs and best model selection"]
    A -->|deterministic replay| M["Side-by-side MP4"]
```

- **Simulation** uses [Gymnasium Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) and MuJoCo. Observations include joint positions and velocities, body inertia, forces and contact information. There are no demonstration trajectories or scripted footstep sequences.
- **Policy** uses [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html). The actor has two 256-unit hidden layers and learns a distribution over continuous actions. Training samples actions for exploration. Evaluation uses deterministic actions.
- **Value estimation** uses two critics, each with two 256-unit hidden layers. SAC uses the smaller target estimate to limit overestimation and adjusts the entropy coefficient automatically.
- **Updates** use a batch size of 256, discount factor 0.99, target update coefficient 0.005 and one gradient update per environment step after warmup. The main run stores up to 100,000 transitions. Training used an NVIDIA RTX 4050 Laptop GPU for network updates and CPU simulation.
- **Selection** uses the highest mean original return over 20 trials. The tuned run starts with the 600K policy as the incumbent and replaces `runs/tuned/best.zip` only on improvement. The rolling replay snapshot belongs to the latest milestone, which can differ from the best policy.

### Reward design

The original task rewards healthy posture and forward velocity and subtracts motor effort and contact costs. Its learning rate was 0.0003. The tuned branch lowered the rate to 0.00005 and added the following terms during training.

| Condition | Change to original reward | Purpose |
| --- | --- | --- |
| Healthy | +0.5 × clip(forward velocity, −1, 1) | Encourage progress with a capped bonus |
| Healthy | −0.25 × absolute lateral velocity | Discourage sideways drift |
| Healthy | −0.5 × (1 − torso up-axis alignment) | Discourage leaning |
| Fall | −5 instead of the three extra terms above | Penalize early termination |

Both branches use the unmodified environment for evaluation. Compare the evaluation CSVs across branches because the training rewards use different scales.

## Video gallery

Each link opens a recorded MP4 in the repository. Use **View raw** or download the clip if GitHub shows a file page. Each comparison shares a starting pose across panels. Early clips use slow motion. Later clips show elapsed balance time and signed displacement, freezing a panel when its trial ends. A clip illustrates one trial and can differ considerably from the 20-trial average.

### From the first fall to 500K

1. [First 3,000 steps](showcase/01-first-3000-steps.mp4)
2. [Untrained vs 25K vs 50K vs 75K](showcase/02-untrained-to-75k.mp4)
3. [Untrained vs 75K vs 100K](showcase/03-untrained-75k-100k.mp4)
4. [Untrained vs 100K vs 150K](showcase/04-untrained-100k-150k.mp4)
5. [Longest 150K evaluation trial](showcase/05-150k-longest-trial.mp4)
6. [100K vs 150K vs 350K](showcase/06-100k-150k-350k.mp4)
7. [350K vs 400K vs 450K](showcase/07-350k-400k-450k.mp4)
8. [100K vs 400K vs 500K](showcase/08-100k-400k-500k.mp4)
9. [Untrained vs 100K vs 500K](showcase/09-untrained-100k-500k.mp4)
10. [100K vs 350K vs 500K](showcase/10-100k-350k-500k.mp4)

### Original run and retraining

The original clips show 100K, 500K and the milestone. The tuned clips show the original 600K policy, the original milestone and the tuned milestone. Both series use seed 117. Retraining begins at 600K.

| Milestone | Original | Tuned |
| --- | --- | --- |
| 550K | [Watch original](showcase/11-100k-500k-550k.mp4) | — |
| 600K | [Watch original](showcase/12-100k-500k-600k.mp4) | — |
| 650K | [Watch original](showcase/13-100k-500k-650k.mp4) | [Watch tuned](showcase/tuned-650k.mp4) |
| 700K | [Watch original](showcase/14-100k-500k-700k.mp4) | [Watch tuned](showcase/tuned-700k.mp4) |
| 750K | [Watch original](showcase/15-100k-500k-750k.mp4) | [Watch tuned](showcase/tuned-750k.mp4) |
| 800K | [Watch original](showcase/16-100k-500k-800k.mp4) | [Watch tuned](showcase/tuned-800k.mp4) |
| 850K | [Watch original](showcase/17-100k-500k-850k.mp4) | [Watch tuned](showcase/tuned-850k.mp4) |
| 900K | [Watch original](showcase/18-100k-500k-900k.mp4) | [Watch tuned](showcase/tuned-900k.mp4) |
| 950K | [Watch original](showcase/19-100k-500k-950k.mp4) | [Watch tuned](showcase/tuned-950k.mp4) |
| 1000K | [Watch original](showcase/20-100k-500k-1000k.mp4) | [Watch tuned](showcase/tuned-1000k.mp4) |

### Head-to-head comparisons

- [600K vs 750K vs 800K](showcase/compare-600k-750k-800k.mp4)
- [600K vs 900K vs 950K](showcase/compare-600k-900k-950k.mp4)
- [600K vs 1M final comparison](showcase/21-final-600k-vs-1m.mp4)

## Run locally

The recorded setup used Windows, PowerShell, Python 3.12 and CUDA-enabled PyTorch. Install [uv](https://docs.astral.sh/uv/) and Git first. The GPU stages require a compatible NVIDIA driver. Rendering uses OpenGL, Segoe UI fonts and the FFmpeg executable supplied by imageio-ffmpeg.

```powershell
git clone https://github.com/arpbiswas04-coder/Humanoid.git
cd Humanoid
.\setup.ps1
$py = ".\venv\Scripts\python.exe"
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The setup script keeps the Python runtime, packages and temporary installation files inside `venv`. The pinned requirements capture the training machine's CUDA 13.0 build. The pilot can run on CPU with the same environment.

### Try a short CPU experiment

```powershell
& $py walk.py train demo --steps 3000 --interval 1500
& $py evaluate.py demo 0 1500 3000
& $py compare.py demo 0 1500 3000
```

Open `runs/demo/progress.png`, `evaluation.csv` and `comparison.mp4` in the run folder. Use a fresh run name for each experiment. The pilot checks the pipeline and usually ends in a fall.

### Recreate the GPU stages

The repository includes the recorded results and videos. Model ZIPs and replay snapshots stay local. Run the following stages in order to create your own checkpoints. Use only trusted local model and replay files.

The renderers protect existing clips from overwrites. The environment variable below directs new milestone videos to `showcase/generated/` while leaving the published clips in place.

```powershell
$env:HUMANOID_NEW_VIDEOS = "1"

& $py -u walk.py train gpu100k --device cuda --steps 100000 --interval 25000
& $py evaluate.py gpu100k 0 25000 50000 75000 100000
& $py -u continue_gpu.py
& $py -u million.py
& $py -u tune.py
```

The continuation scripts use fixed run names and refuse to overwrite existing run directories. Check each stage completed before starting the next. The first continuation saves policies every 50K and a final replay buffer. The next two stages also render videos automatically. Hardware, random sampling and library versions can affect outcomes.

### Files and outputs

| File | Role |
| --- | --- |
| [walk.py](walk.py) | Initial training, CUDA checks, episode monitoring and progress plots |
| [continue_gpu.py](continue_gpu.py) | 100K to 500K continuation and shared evaluation logic |
| [million.py](million.py) | 500K to 1M training with replay restoration |
| [tune.py](tune.py) | Revised rewards, lower-rate training and best-model selection |
| [evaluate.py](evaluate.py) | Evaluate selected policies from one run |
| [compare.py](compare.py) | Short replay clips from a single run |
| [showcase_video.py](showcase_video.py) | Synchronized comparisons across training branches |
| [report.py](report.py) | Rebuild the published chart and summary from the trial CSV |

To regenerate the results chart without retraining, run `& $py report.py`. The script reads the published trial CSV, which keeps one row per branch, step and seed. New training runs write their own results under `runs/`. Each training monitor records episode reward, length and elapsed time. Check `replay_step.txt` before pairing a rolling buffer with a policy.

This project covers simulated locomotion only. It has not been tested on physical hardware.
