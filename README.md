# Teaching a humanoid to walk

How far can a simulated humanoid get with a reward signal and no demonstration of how to step? I trained a 17-motor robot in MuJoCo using Soft Actor-Critic (SAC), saved policies along the way, and replayed them from identical starting poses.

**The best balance came at 600,000 steps.** That policy stayed upright for the full 15 seconds in 14 of 20 trials. A second run with revised rewards produced the longest average forward displacement at 800,000 steps. Both policies outperformed their respective million-step endpoints on average return.

**Watch the robot learn** · Untrained, 100K and 500K steps, side by side

https://github.com/user-attachments/assets/dc7fff3b-b392-4147-b416-2e35d0bda753

[Video gallery](#video-gallery) · [Head-to-head comparisons](#head-to-head-comparisons) · [Run locally](#run-locally)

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

Expand a group and press play. Each panel starts from the same pose. Early clips run in slow motion. Later clips freeze a panel when its trial ends. These are individual trials, so the ranking in a video can differ from the 20-trial averages above.

[Watch the opening comparison](#teaching-a-humanoid-to-walk) · [Browse all 31 MP4 files](showcase/)

<details>
<summary>First attempts · 0 to 100K</summary>

**The first 3,000 steps**

https://github.com/user-attachments/assets/c951002d-6029-475e-839d-c9b85d260f61

**Untrained, 25K, 50K and 75K**

https://github.com/user-attachments/assets/3d674ab2-3700-4248-971e-9289a17aa6d8

**Untrained, 75K and 100K**

https://github.com/user-attachments/assets/980ad2ea-a1d9-4499-b6d3-1b41ea40f2e8

</details>

<details>
<summary>Learning to balance · 100K to 500K</summary>

**Untrained, 100K and 150K**

https://github.com/user-attachments/assets/aab13bb0-aaee-4583-8a86-3e28bbeb74e1

**Longest 150K evaluation trial**

https://github.com/user-attachments/assets/b1b310b1-fc0d-48de-b2b8-e261614e4d41

**100K, 150K and 350K**

https://github.com/user-attachments/assets/a62395f6-fe7f-44ef-9bfa-f5551b55e578

**350K, 400K and 450K**

https://github.com/user-attachments/assets/f3d57337-01af-4922-87db-b3386f22074f

**100K, 400K and 500K**

https://github.com/user-attachments/assets/9cadc909-4de8-4fd0-bdfb-bfa8dd5384c4

**100K, 350K and 500K**

https://github.com/user-attachments/assets/7895879c-5ca4-4681-afd1-89c30573c9bd

</details>

### Head-to-head comparisons

**How does the best checkpoint compare with the final one?** In this trial the 600K policy stays upright for all 15 seconds. The 1M policy falls after 1.49 seconds.

https://github.com/user-attachments/assets/4e6d27bd-75b1-4ee7-9fae-266908e03427

<details>
<summary>Compare the 600K policy with four later checkpoints</summary>

**600K, 750K and 800K**

https://github.com/user-attachments/assets/399b46d0-4a91-44c5-b7a3-0d7022479124

**600K, 900K and 950K**

https://github.com/user-attachments/assets/b143328a-16c9-4ed4-bdc2-0fd24579d683

</details>

### Original run and retraining

The original videos compare 100K, 500K and the selected milestone. The tuned videos compare the 600K baseline with both versions of that milestone. All use the same initial pose from seed 117.

<details>
<summary>550K · Original run</summary>

**Original training**

https://github.com/user-attachments/assets/b476dc30-baef-4e44-8d49-89a0df59422f

</details>

<details>
<summary>600K · Original run</summary>

**Original training**

https://github.com/user-attachments/assets/ff60c4a5-49c7-4add-a571-26f304989bc9

</details>

<details>
<summary>650K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/96a63294-b490-415a-8cfc-f8c39ce70937

**Retraining from 600K**

https://github.com/user-attachments/assets/af142a9f-7075-44a2-a775-9a9be013974d

</details>

<details>
<summary>700K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/8bd76943-339f-40fd-b3da-aa9fe80489b7

**Retraining from 600K**

https://github.com/user-attachments/assets/c91be6d4-b3e3-4946-9b60-e6b5165d1810

</details>

<details>
<summary>750K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/b303f40f-58ef-4626-bb4e-f7081d6cf5cf

**Retraining from 600K**

https://github.com/user-attachments/assets/a3d63782-3c9a-4313-b356-0042f160926c

</details>

<details>
<summary>800K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/5b1ba987-998e-441c-bb95-42e470ed269f

**Retraining from 600K**

https://github.com/user-attachments/assets/ca00317e-beb5-4174-88ce-33767e9c3fce

</details>

<details>
<summary>850K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/7973600f-2b3a-4474-b729-0b428b5c9c3c

**Retraining from 600K**

https://github.com/user-attachments/assets/c51883a4-74d5-4853-aae2-0f9b2962a4a6

</details>

<details>
<summary>900K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/c21441e9-57fc-4726-8117-f5508489becd

**Retraining from 600K**

https://github.com/user-attachments/assets/c89fb100-51df-4228-a21e-c87073c4e7e1

</details>

<details>
<summary>950K · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/de4ed694-0904-4204-aeef-d3269bbad562

**Retraining from 600K**

https://github.com/user-attachments/assets/35d427c0-92d6-4d29-a00e-04ef0cf48d20

</details>

<details>
<summary>1M · Original and tuned runs</summary>

**Original training**

https://github.com/user-attachments/assets/57a830d7-2ea1-49cf-ada7-09f32bc26311

**Retraining from 600K**

https://github.com/user-attachments/assets/2a4c76f1-0cb2-4d10-900f-b699c6369993

</details>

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
